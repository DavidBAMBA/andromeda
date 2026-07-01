"""
===============================================================================
Neutron star — Schwarzschild exterior metric with a rigidly rotating surface
===============================================================================
The exterior of a slowly/moderately rotating neutron star is well described by
the Schwarzschild metric (the "Schwarzschild+Doppler" / Oblate-Schwarzschild
approximation used by NICER modelling codes such as X-PSI). The ONLY things a
neutron star changes with respect to schwarzschild.BlackHole are:

  * the terminal-crossing radius is the stellar surface R_eq, not r = 2M, so we
    set  self.EH = R_eq  and the existing integrators/events stop at the surface
    with no kernel changes (a backward photon "originates" at r = R_eq);
  * the emitting matter is the surface itself, rotating *rigidly* at a constant
    angular velocity Omega_spin, so Omega(r) is a constant, not the Keplerian
    1/r^{3/2} of an accretion disk.

Because the metric is literally Schwarzschild, we reuse schwarzschild's Numba
hooks (_geodesics_nb, _metric_nb) verbatim and only override the Omega hook.

Units: G = c = M = 1 (geometrized). Radii are in units of M; Omega is in 1/M.
===============================================================================
"""
from math import sin, pi

from numba import njit

from scr.black_holes.schwarzschild import _geodesics_nb, _metric_nb

# GM_sun / c^3 in seconds — converts a spin frequency (Hz) to geometrized 1/M.
_T_SUN = 4.925490947e-6  # s


def _make_omega_nb(omega_val):
    """Numba hook: rigid-rotation angular velocity (constant, independent of r)."""
    @njit(cache=True)
    def _omega_nb(r):
        return omega_val
    return _omega_nb


class NeutronStar:
    """
    Schwarzschild-exterior neutron star with a rigidly rotating surface.

    Parameters
    ----------
    R_eq : float
        Equatorial (Phase 1: spherical) surface radius in units of M.
    spin_freq_Hz : float
        Rotational frequency in Hz. Converted to a geometrized Omega using the
        star mass. Ignored if ``omega_geo`` is given.
    mass_solar : float
        Gravitational mass in solar masses (only used to geometrize spin_freq_Hz).
    omega_geo : float or None
        Directly set the geometrized surface angular velocity (1/M), bypassing
        the Hz conversion. Useful for validation against published dimensionless
        setups.
    oblate : bool
        If True, the surface is the Oblate-Schwarzschild (OS) shape
        R(theta) = R_eq [1 + o2 cos^2(theta)] with o2 from the AlGendy &
        Morsink (2014) fit; the photons still propagate in the Schwarzschild
        exterior (this is X-PSI's OS mode). If False, a spherical surface
        r = R_eq (pure Schwarzschild+Doppler limit, o2 = 0).

    Drop-in interface with schwarzschild.BlackHole: exposes ``metric``,
    ``inverse_metric``, ``geodesics``, ``Omega`` and the Numba hooks
    ``_rhs_nb``, ``_metric_nb``, ``_omega_nb``, plus ``a``, ``EH``,
    ``ISCOco``, ``ISCOcounter`` so ``detector.photon_coords`` and the
    integrator/parallel tracer work unmodified.
    """

    def __init__(self, R_eq, spin_freq_Hz=0.0, mass_solar=1.4, omega_geo=None,
                 oblate=False):
        self.R_eq = float(R_eq)
        self.mass_solar = float(mass_solar)

        if omega_geo is not None:
            self.spin_freq_Hz = None
            self.Omega_spin = float(omega_geo)
        else:
            self.spin_freq_Hz = float(spin_freq_Hz)
            # Omega [1/M] = 2*pi*nu[Hz] * (G M / c^3) = 2*pi*nu * mass_solar * T_sun
            self.Omega_spin = 2.0 * pi * self.spin_freq_Hz * self.mass_solar * _T_SUN

        # Oblate-Schwarzschild surface deformation (AlGendy & Morsink 2014).
        # o2 = Omega_bar^2 (-0.788 + 1.030 x),  x = M/R_eq,
        # Omega_bar = Omega_spin * sqrt(R_eq^3 / M)  (dimensionless spin).
        self.oblate = bool(oblate)
        x = 1.0 / self.R_eq
        omega_bar = self.Omega_spin * self.R_eq ** 1.5
        self.o2 = (omega_bar ** 2 * (-0.788 + 1.030 * x)) if self.oblate else 0.0

        # Guard: the OS approximation (and a NS interpretation) requires the
        # whole surface to sit well outside the photon sphere (r = 3M). A polar
        # radius below that means an unphysically fast spin for this R_eq.
        R_pole = self.R_eq * (1.0 + self.o2)
        if self.oblate and R_pole < 3.0:
            import warnings
            warnings.warn(
                f"NeutronStar: polar radius R(0)={R_pole:.2f}M < 3M (photon "
                f"sphere) for Omega_bar={self.Omega_spin*self.R_eq**1.5:.2f}; "
                f"the oblate-Schwarzschild approximation is invalid here.")

        # Drop-in attributes expected across the codebase.
        self.a = 0.0
        self.EH = self.R_eq            # equatorial surface radius (terminal crossing)
        self.ISCOco = 6.0              # present for the disk interface; unused here
        self.ISCOcounter = 6.0

        # Numba hot-path hooks (detected by parallel/common dispatchers).
        # Metric + geodesic RHS are identical to Schwarzschild; only Omega differs.
        self._rhs_nb = _geodesics_nb
        self._metric_nb = _metric_nb
        self._omega_nb = _make_omega_nb(self.Omega_spin)

    def Omega(self, r, corotating=True):
        """Constant, rigid-rotation angular velocity of the stellar surface."""
        return self.Omega_spin

    def R_of_theta(self, theta):
        """Oblate surface radius R(theta) = R_eq [1 + o2 cos^2(theta)]."""
        import numpy as np
        return self.R_eq * (1.0 + self.o2 * np.cos(theta) ** 2)

    def dR_dtheta(self, theta):
        """Meridional slope dR/dtheta of the oblate surface."""
        import numpy as np
        return -2.0 * self.R_eq * self.o2 * np.sin(theta) * np.cos(theta)

    def metric(self, x):
        """Schwarzschild metric components [g_tt, g_rr, g_thth, g_phph, g_tph]."""
        r = x[1]
        g_tt = -(1.0 - 2.0 / r)
        g_rr = -1.0 / g_tt
        g_thth = r ** 2
        g_phph = (r * sin(x[2])) ** 2
        g_tph = 0.0
        return [g_tt, g_rr, g_thth, g_phph, g_tph]

    def inverse_metric(self, x):
        """Inverse Schwarzschild metric [g^tt, g^rr, g^thth, g^phph, g^tph]."""
        r = x[1]
        gtt = -1.0 / (1.0 - 2.0 / r)
        grr = -1.0 / gtt
        gthth = 1.0 / r ** 2
        gphph = 1.0 / (r * sin(x[2])) ** 2
        gtph = 0.0
        return [gtt, grr, gthth, gphph, gtph]

    def geodesics(self, q, lmbda):
        """Hamiltonian geodesic RHS (scipy fallback path). Same as Schwarzschild."""
        return list(_geodesics_nb(q))
