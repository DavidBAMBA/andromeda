"""
===============================================================================
Surface-emission beaming laws (atmosphere models) for the neutron-star hot spot
===============================================================================
Each model is a callable ``atm(cos_psi) -> I_em`` (vectorised over NumPy arrays),
returning the local specific intensity as a function of the emission angle
psi (cos_psi = mu, the cosine measured from the surface normal). Only the
visible hemisphere (mu > 0) emits toward the observer.

This is the single plug-in point for the Phase-3 atmosphere upgrade: swapping
the gray/Lambertian placeholder for a tabulated hydrogen/helium atmosphere
(NSX, McPHAC) is just ``HotSpot(..., atmosphere=TableAtmosphere.from_file(...))``
— no change to the ray-tracing kernel.
===============================================================================
"""
import numpy as np


class Lambertian:
    """Gray/Lambertian surface: I_em ∝ cos(psi). Pure geometric projection,
    no radiative-transfer beaming. This is the Phase-1 placeholder."""
    name = "lambertian"

    def __call__(self, cos_psi):
        return np.clip(cos_psi, 0.0, 1.0)


class Isotropic:
    """Isotropic emission from the visible hemisphere (no limb darkening)."""
    name = "isotropic"

    def __call__(self, cos_psi):
        mu = np.clip(cos_psi, 0.0, 1.0)
        return np.where(mu > 0.0, 1.0, 0.0)


class HopfBeaming:
    """Semi-infinite electron-scattering atmosphere beaming (Chandrasekhar
    H-function / Hopf), normalised to 1 at mu = 1:

        I(mu)/I(1) ≈ 0.42822 + 0.92236 mu - 0.085751 mu^2

    A physically-motivated stand-in for a scattering-dominated NS atmosphere
    (limb-brightened relative to Lambertian). Not a substitute for a real
    tabulated model, but closer to it than the gray law."""
    name = "hopf"
    _C0, _C1, _C2 = 0.42822, 0.92236, -0.085751
    _NORM = _C0 + _C1 + _C2                      # value at mu = 1

    def __call__(self, cos_psi):
        mu = np.clip(cos_psi, 0.0, 1.0)
        I = (self._C0 + self._C1 * mu + self._C2 * mu * mu) / self._NORM
        return np.where(mu > 0.0, I, 0.0)


class TableAtmosphere:
    """Interpolated beaming law I_em(mu) from a tabulated atmosphere.

    Real NICER-modelling atmospheres (NSX, McPHAC) are tabulated as
    I(E, mu | T_eff, log g); pass the energy-averaged (bolometric) beaming here,
    or use ``pulse_spectrum`` for the energy-resolved path. ``mu_grid`` must be
    ascending in [0, 1]."""
    name = "table"

    def __init__(self, mu_grid, I_grid):
        self.mu = np.asarray(mu_grid, dtype=float)
        self.I = np.asarray(I_grid, dtype=float)

    def __call__(self, cos_psi):
        mu = np.clip(cos_psi, 0.0, 1.0)
        return np.where(mu > 0.0, np.interp(mu, self.mu, self.I), 0.0)

    @classmethod
    def from_file(cls, path):
        """Load a two-column (mu, I) beaming table from a text file."""
        data = np.loadtxt(path)
        return cls(data[:, 0], data[:, 1])
