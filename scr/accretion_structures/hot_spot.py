"""
===============================================================================
Hot spot on a rotating neutron-star surface
===============================================================================
Unlike an accretion disk (emission is a function of radius r), a hot spot emits
from an angular patch of the stellar surface and its visibility depends on the
rotational phase. The emission therefore depends on the surface-hit colatitude
theta, azimuth phi and rotational phase, plus the local emission angle psi (the
angle between the outgoing photon and the surface normal).

This module holds the two *phase/angle*-dependent pieces of physics, kept in
plain NumPy so they can be evaluated cheaply for many rotational phases from a
single ray-traced "hit map" (see common/pulsar.py). The heavy, GR part
(geodesic integration + cos(psi) + redshift g) lives in the Numba kernel
common/_numba_kernels_hotspot.py.

  * spot membership : great-circle angular distance <= rho_spot
  * local emission  : Lambertian I_em ∝ cos(psi)  (PLACEHOLDER — a tabulated
                      H/He atmosphere beaming function replaces this in Phase 3
                      before any NICER-precision claim)

Angles are stored in radians internally; constructor takes degrees.
===============================================================================
"""
import numpy as np

from scr.accretion_structures.atmospheres import Lambertian, Isotropic


class HotSpot:
    """
    Circular hot spot on the surface of a ``NeutronStar``.

    Parameters
    ----------
    neutron_star : NeutronStar
        The star the spot lives on (kept for context; surface radius etc.).
    theta_spot_deg : float
        Colatitude of the spot centre (deg from the rotation axis).
    rho_spot_deg : float
        Angular radius (opening half-angle) of the spot (deg).
    phase0_deg : float
        Azimuth of the spot centre at rotational phase 0 (deg).
    limb_darkening : bool
        Only used when ``atmosphere`` is None: True -> Lambertian, False ->
        isotropic. Kept for backward compatibility.
    atmosphere : callable or None
        Beaming law ``atm(cos_psi) -> I_em`` (see accretion_structures.
        atmospheres). If None, defaults to Lambertian (limb_darkening=True) or
        Isotropic (False). This is where a tabulated NSX/McPHAC atmosphere plugs
        in with no kernel change.
    """

    def __init__(self, neutron_star, theta_spot_deg, rho_spot_deg,
                 phase0_deg=0.0, limb_darkening=True, atmosphere=None):
        self.ns = neutron_star
        self.theta_spot = np.radians(theta_spot_deg)
        self.rho_spot = np.radians(rho_spot_deg)
        self.cos_rho = np.cos(self.rho_spot)
        self.phase0 = np.radians(phase0_deg)
        self.limb_darkening = bool(limb_darkening)
        if atmosphere is None:
            atmosphere = Lambertian() if limb_darkening else Isotropic()
        self.atmosphere = atmosphere

    def in_spot(self, theta_hit, phi_hit, phase_rad):
        """
        Boolean membership: is the surface-hit point inside the spot at this
        rotational phase? Vectorised over NumPy arrays.

        The star rotates, so the spot centre azimuth is phi0 + phase. Membership
        is the great-circle angular distance test cos(gamma) >= cos(rho_spot).
        """
        phi_spot = self.phase0 + phase_rad
        cos_gamma = (np.cos(theta_hit) * np.cos(self.theta_spot)
                     + np.sin(theta_hit) * np.sin(self.theta_spot)
                     * np.cos(phi_hit - phi_spot))
        return cos_gamma >= self.cos_rho

    def emission(self, cos_psi):
        """
        Local specific-intensity emission law (bolometric) as a function of the
        emission angle, delegated to the configured atmosphere model. Vectorised.
        """
        return self.atmosphere(cos_psi)
