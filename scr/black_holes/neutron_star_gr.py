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

Two backends:
  "kerr"     : the VALIDATED analytic Kerr geodesic kernels of kerr.py
               (fast, exact). This is the production full-GR model.
  "kerr-num" : the same Kerr metric integrated with a generic NUMERICAL geodesic
               engine (Hamiltonian RHS by finite-differencing the metric). It
               exists to (a) validate the engine against the analytic result and
               (b) provide a template for arbitrary axisymmetric metrics. On the
               physical null shell it reproduces the analytic RHS to ~1e-6; over
               a full surface-hitting trajectory it agrees to ~1% (the FD
               Hamiltonian is not symplectic, so H drifts slowly -- a symplectic
               integrator such as integrator.tao would be used for precision).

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
    exterior : {"kerr", "kerr-num"}
        "kerr"     : analytic Kerr geodesics (production, exact).
        "kerr-num" : Kerr via the numerical geodesic engine (validation/template).
    I_factor : float             moment of inertia I = I_factor * M R_eq^2.
    oblate : bool                oblate surface R(theta) (as in NeutronStar).
    """

    def __init__(self, R_eq, spin_freq_Hz=0.0, mass_solar=1.4,
                 exterior="kerr", I_factor=0.4, oblate=False):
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
        else:
            raise ValueError(f"Unknown exterior: {exterior!r} "
                             "(use 'kerr' or 'kerr-num')")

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
# Note on Hartle-Thorne (NS-specific quadrupole)
# ---------------------------------------------------------------------------
# The Kerr exterior fixes the quadrupole to Q = -J^2/M. A neutron star has
# Q = -kappa J^2/M with kappa ~ 2-8 (EOS dependent). Capturing this needs the
# Hartle-Thorne (1968) O(J^2) exterior metric, which has the same drop-in shape:
# supply an njit  cov_ht(r, theta) -> (g_tt, g_rr, g_thth, g_phph, g_tph)  and
# reuse _num_geodesics above. For accuracy over the long observer path the FD
# Hamiltonian should be paired with the symplectic Tao integrator
# (integrator.tao) rather than an adaptive RK, since the plain FD gradient is
# not symplectic and drifts H at the ~1% level on surface-hitting trajectories.
# ===========================================================================
