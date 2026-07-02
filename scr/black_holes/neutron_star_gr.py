"""
===============================================================================
Rotating neutron star in FULL general relativity (beyond Oblate-Schwarzschild)
===============================================================================
The OS approximation of ``neutron_star.py`` propagates photons in the spherical
Schwarzschild metric and only deforms the *surface*. It neglects two genuine
GR effects of rotation on the *spacetime*:

    * frame dragging  (g_{t phi} != 0),
    * the mass quadrupole moment.

This module restores both by propagating photons in an actual rotating,
axisymmetric metric. The exterior used here is the EXACT Kerr metric with the
surface placed at r = R_star (EH = R_star). Kerr is a genuine full-GR rotating
vacuum solution: it carries frame dragging and a quadrupole Q = -J^2/M. It is
therefore an exact "full-GR" reference to contrast against the Oblate-
Schwarzschild approximation (which has neither). For a neutron star the true
quadrupole is Q = -kappa J^2/M with kappa ~ 2-8 (EOS dependent); Kerr is the
kappa = 1 case. Modelling the NS-specific kappa needs the Hartle-Thorne metric
-- see the note at the bottom.

Three backends:
  "kerr"     : the VALIDATED analytic Kerr geodesic kernels of kerr.py
               (fast, exact; quadrupole fixed at Q = -J^2/M). Production model.
  "kerr-num" : the same Kerr metric integrated with the generic NUMERICAL
               geodesic engine below. Reproduces the analytic RHS on the null
               shell to ~1e-6; used to validate the engine.
  "ht"       : the Hartle-Thorne O(J^2) exterior with an INDEPENDENT quadrupole
               Q = -q_factor J^2/M (the physical, EOS-dependent NS value; Kerr
               is q_factor = 1). Uses the numerical engine. Reduces to
               Schwarzschild to 1e-14 and conserves the Hamiltonian to ~1e-9 on
               surface-hitting rays.

The numerical engine builds the Hamiltonian geodesic RHS by 4th-order finite-
differencing of any njit axisymmetric metric, so new metrics need only their
covariant components -- no hand-derived Christoffel symbols.

Drop-in interface identical to neutron_star.NeutronStar (metric, inverse_metric,
geodesics, Omega, _rhs_nb, _metric_nb, _omega_nb, EH, a, ISCOco, ISCOcounter).
Units G = c = M = 1.
===============================================================================
"""
from math import pi

import numpy as np
from numba import njit

from scr.black_holes import kerr
from scr.black_holes.neutron_star import _make_omega_nb, _T_SUN


def _spin_from_frequency(spin_freq_Hz, mass_solar, R_eq, I_factor):
    """Return (Omega_spin [1/M], J, a=J/M^2) for a rigidly rotating star.

    J = I Omega with I = I_factor * M R_eq^2 (M = 1). For a NS I_factor ~ 0.3-0.4
    (0.4 = uniform sphere).
    """
    Omega = 2.0 * pi * spin_freq_Hz * mass_solar * _T_SUN
    J = I_factor * R_eq ** 2 * Omega          # M = 1
    return Omega, J, J                        # a = J / M^2 = J (M = 1)


@njit(cache=True)
def _cov_kerr(r, theta, a):
    """Kerr metric in Boyer-Lindquist coordinates (M = 1)."""
    st = np.sin(theta)
    s2 = st * st
    Sig = r * r + a * a * np.cos(theta) ** 2
    Del = r * r - 2.0 * r + a * a
    g_tt = -(1.0 - 2.0 * r / Sig)
    g_rr = Sig / Del
    g_thth = Sig
    g_phph = (r * r + a * a + 2.0 * r * a * a * s2 / Sig) * s2
    g_tph = -2.0 * r * a * s2 / Sig
    return g_tt, g_rr, g_thth, g_phph, g_tph


@njit(cache=True)
def _cov_ht(r, theta, J, Q):
    """Hartle-Thorne exterior metric (M = 1), signature (-,+,+,+).

    Boshkayev, Quevedo & Ruffini (2012), arXiv:1207.3043, Eqs. (7)-(8), with the
    associated Legendre functions of the second kind written out. J is the
    angular momentum and Q the mass quadrupole moment. Reduces to Schwarzschild
    for J = Q = 0, and to Kerr (to O(J^2)) for Q = -J^2/M.
    """
    ct = np.cos(theta)
    c2 = ct * ct
    s2 = np.sin(theta) ** 2
    P2 = 0.5 * (3.0 * c2 - 1.0)
    f = 1.0 - 2.0 / r
    J2 = J * J

    x = r - 1.0                              # R/M - 1  (M = 1)
    x2m1 = x * x - 1.0                        # = r (r - 2)
    L = np.log((x + 1.0) / (x - 1.0))         # = ln(r / (r - 2))
    Q21 = np.sqrt(x2m1) * (1.5 * x * L - (3.0 * x * x - 2.0) / x2m1)
    Q22 = x2m1 * (1.5 * L - (3.0 * x**3 - 5.0 * x) / (x2m1 * x2m1))

    dQ = Q - J2                              # Q - J^2/M   (M = 1)
    k1 = (J2 / r**3) * (1.0 + 1.0 / r) + 0.625 * dQ * Q22        # 5/8
    k2 = k1 - 6.0 * J2 / r**4
    k3 = k1 + J2 / r**4 + 1.25 * dQ * (1.0 / r) / np.sqrt(f) * Q21   # 5/4

    g_tt = -f * (1.0 + 2.0 * k1 * P2 + (2.0 / f) * (J2 / r**4) * (2.0 * c2 - 1.0))
    g_rr = (1.0 / f) * (1.0 - 2.0 * k2 * P2 - (2.0 / f) * (J2 / r**4))
    g_thth = r * r * (1.0 - 2.0 * k3 * P2)
    g_phph = g_thth * s2
    g_tph = -2.0 * J / r * s2
    return g_tt, g_rr, g_thth, g_phph, g_tph


@njit(cache=True)
def _inv5(gtt, grr, gthth, gphph, gtph):
    """Inverse of a stationary-axisymmetric metric (t-phi 2x2 block + r, theta)."""
    det_tp = gtt * gphph - gtph * gtph
    return (gphph / det_tp, 1.0 / grr, 1.0 / gthth, gtt / det_tp, -gtph / det_tp)


@njit(cache=True)
def _num_geodesics(q, cov):
    """Hamiltonian geodesic RHS for ANY njit covariant metric cov(r, theta).

    dx^mu/dl = g^{mu nu} k_nu ;  dk_mu/dl = -1/2 (d_mu g^{ab}) k_a k_b .
    t, phi are cyclic so dk_t = dk_phi = 0. The two nonzero momentum
    derivatives use 4th-order central finite differences of the inverse metric.
    Correct for physical (null, H=0) geodesics; validated against analytic Kerr.
    """
    r = q[1]
    th = q[2]
    kt, kr, kth, kph = q[4], q[5], q[6], q[7]

    igtt, igrr, igthth, igphph, igtph = _inv5(*cov(r, th))
    out = np.empty(8)
    out[0] = igtt * kt + igtph * kph
    out[1] = igrr * kr
    out[2] = igthth * kth
    out[3] = igtph * kt + igphph * kph

    hr = 1e-4 * max(1.0, r)
    hth = 1e-4
    rp2 = _inv5(*cov(r + 2*hr, th)); rp1 = _inv5(*cov(r + hr, th))
    rm1 = _inv5(*cov(r - hr, th));   rm2 = _inv5(*cov(r - 2*hr, th))
    tp2 = _inv5(*cov(r, th + 2*hth)); tp1 = _inv5(*cov(r, th + hth))
    tm1 = _inv5(*cov(r, th - hth));   tm2 = _inv5(*cov(r, th - 2*hth))
    c = 1.0 / 12.0

    kk0 = kt * kt; kk1 = kr * kr; kk2 = kth * kth; kk3 = kph * kph
    kk4 = 2.0 * kt * kph
    sr = 0.0
    st_ = 0.0
    for i in range(5):
        dri = (-rp2[i] + 8.0*rp1[i] - 8.0*rm1[i] + rm2[i]) * c / hr
        dti = (-tp2[i] + 8.0*tp1[i] - 8.0*tm1[i] + tm2[i]) * c / hth
        kki = kk0 if i == 0 else (kk1 if i == 1 else (kk2 if i == 2 else
                                  (kk3 if i == 3 else kk4)))
        sr += dri * kki
        st_ += dti * kki
    out[4] = 0.0
    out[5] = -0.5 * sr
    out[6] = -0.5 * st_
    out[7] = 0.0
    return out


class NeutronStarGR:
    """
    Rotating neutron star with an exact Kerr (full-GR) exterior.

    Parameters
    ----------
    R_eq : float                 equatorial surface radius [M].
    spin_freq_Hz : float         rotational frequency [Hz].
    mass_solar : float           gravitational mass [Msun] (geometrizes spin).
    exterior : {"kerr", "kerr-num", "ht"}
        "kerr"     : analytic Kerr geodesics (production, exact; Q = -J^2/M).
        "kerr-num" : Kerr via the numerical geodesic engine (validation/template).
        "ht"       : Hartle-Thorne with an INDEPENDENT quadrupole Q = -q_factor
                     J^2/M (the physical NS value; Kerr is q_factor = 1). Uses
                     the numerical geodesic engine.
    q_factor : float             NS quadrupole strength kappa in Q = -kappa J^2/M
                                 (1 = Kerr; real NS ~ 2-8, EOS dependent). "ht".
    I_factor : float             moment of inertia I = I_factor * M R_eq^2.
    oblate : bool                oblate surface R(theta) (as in NeutronStar).
    """

    def __init__(self, R_eq, spin_freq_Hz=0.0, mass_solar=1.4,
                 exterior="kerr", q_factor=1.0, I_factor=0.4, oblate=False):
        self.R_eq = float(R_eq)
        self.mass_solar = float(mass_solar)
        self.exterior = exterior
        Omega, J, a = _spin_from_frequency(spin_freq_Hz, mass_solar,
                                           self.R_eq, I_factor)
        self.Omega_spin = Omega
        self.J = J
        self.a = a

        self.oblate = bool(oblate)
        x = 1.0 / self.R_eq
        omega_bar = self.Omega_spin * self.R_eq ** 1.5
        self.o2 = (omega_bar ** 2 * (-0.788 + 1.030 * x)) if self.oblate else 0.0

        self.EH = self.R_eq
        self.ISCOco = 6.0
        self.ISCOcounter = 6.0
        self._omega_nb = _make_omega_nb(self.Omega_spin)

        if exterior == "kerr":
            self._kerr = kerr.BlackHole(a)
            self._rhs_nb = self._kerr._rhs_nb
            self._metric_nb = self._kerr._metric_nb
        elif exterior == "kerr-num":
            aa = a

            @njit(cache=True)
            def cov(r, th):
                return _cov_kerr(r, th, aa)

            @njit(cache=True)
            def rhs(q):
                return _num_geodesics(q, cov)

            @njit(cache=True)
            def met(x):
                return _cov_kerr(x[1], x[2], aa)

            self._rhs_nb = rhs
            self._metric_nb = met
        elif exterior == "ht":
            JJ = a                              # J = a  (M = 1)
            QQ = -q_factor * a * a              # Q = -kappa J^2/M  (M = 1)
            self.q_factor = q_factor
            self.Q_quad = QQ

            @njit(cache=True)
            def cov(r, th):
                return _cov_ht(r, th, JJ, QQ)

            @njit(cache=True)
            def rhs(q):
                return _num_geodesics(q, cov)

            @njit(cache=True)
            def met(x):
                return _cov_ht(x[1], x[2], JJ, QQ)

            self._rhs_nb = rhs
            self._metric_nb = met
        else:
            raise ValueError(f"Unknown exterior: {exterior!r} "
                             "(use 'kerr', 'kerr-num' or 'ht')")

    # --- oblate surface ----------------------------------------------------
    def R_of_theta(self, theta):
        return self.R_eq * (1.0 + self.o2 * np.cos(theta) ** 2)

    def dR_dtheta(self, theta):
        return -2.0 * self.R_eq * self.o2 * np.sin(theta) * np.cos(theta)

    # --- metric interface --------------------------------------------------
    def metric(self, x):
        return list(self._metric_nb(np.asarray(x, dtype=np.float64)))

    def inverse_metric(self, x):
        return list(_inv5(*self._metric_nb(np.asarray(x, dtype=np.float64))))

    def geodesics(self, q, lmbda):
        return list(self._rhs_nb(np.asarray(q, dtype=np.float64)))

    def Omega(self, r, corotating=True):
        return self.Omega_spin


# ===========================================================================
# Hartle-Thorne (NS-specific quadrupole) -- IMPLEMENTED above (_cov_ht, "ht").
# ---------------------------------------------------------------------------
# The Kerr exterior fixes the quadrupole to Q = -J^2/M. A neutron star has
# Q = -kappa J^2/M with kappa ~ 2-8 (EOS dependent), captured by exterior="ht",
# q_factor=kappa using the Hartle-Thorne (1968) O(J^2) exterior metric
# (Boshkayev, Quevedo & Ruffini 2012). Validated: reduces to Schwarzschild for
# J=Q=0 to 1e-14, matches Kerr to O(J^2) (coordinate difference aside), and the
# numerical geodesics conserve the Hamiltonian to ~1e-9 on surface-hitting rays
# (adaptive RK is fine here -- H drift only appears for photons plunging toward
# the horizon, which a stellar surface at R_star >> 2M never reaches).
# ===========================================================================
