"""
===============================================================================
ex36 - Oblate-Schwarzschild (OS) vs full-GR (Kerr exterior): systematic map
===============================================================================
The OS approximation (used by X-PSI and by ex32) propagates photons in the
SPHERICAL Schwarzschild metric and only deforms the surface. It ignores the two
GR effects of rotation on the spacetime itself: frame dragging and the mass
quadrupole. Here we quantify what that costs.

At each (spin, radius) grid point TARTARUS renders the SAME oblate hot-spot
pulse profile twice:

    * OS      : Schwarzschild metric  + oblate surface  (neutron_star.py)
    * full GR : exact Kerr metric     + oblate surface  (neutron_star_gr.py)

Both use the identical oblate surface and rigid-rotation Doppler, so the
difference isolates frame dragging + the (Kerr) quadrupole. The Kerr exterior is
an exact GR rotating solution; a neutron star's true quadrupole is larger
(Q = -kappa J^2/M, kappa ~ 2-8), so this is a conservative lower bound on the
full-GR correction. We plot the fractional RMS shape difference as a heat map.

Run from the repo root:
    python ex36.ns_OS_vs_fullGR.py
===============================================================================
"""
import math

import numpy as np
import matplotlib.pyplot as plt

from scr.black_holes.neutron_star import NeutronStar
from scr.black_holes.neutron_star_gr import NeutronStarGR
from scr.accretion_structures.hot_spot import HotSpot
from scr.detectors import image_plane
from scr.common.pulsar import PulsarImage

import warnings
warnings.filterwarnings("ignore")

SPINS_HZ = [200.0, 400.0, 600.0, 800.0]
R_KM = [10.0, 11.0, 12.0, 13.0, 14.0]
MASS = 1.4
KM_PER_M = 1.4766 * MASS
IOTA = math.radians(60.0)
THETA_SPOT, RHO_SPOT = 60.0, 10.0
RES = 72
PHASES = np.arange(0, 360, 10)
OUT = "images/ns_OS_vs_fullGR_ex36.png"


def profile(ns, det):
    pul = PulsarImage(ns, HotSpot(ns, THETA_SPOT, RHO_SPOT, 0.0), det)
    pul.create_photons()
    pul.compute_hitmap(backend="numba", progress=False)
    p = pul.pulse_profile(PHASES)
    return p / p.mean()


def main():
    det = image_plane.detector(D=100.0, iota=IOTA, x_side=9.0,
                               x_pixels=RES, ratio="1:1")
    diff = np.zeros((len(SPINS_HZ), len(R_KM)))
    for i, nu in enumerate(SPINS_HZ):
        for j, Rk in enumerate(R_KM):
            R_M = Rk / KM_PER_M
            os_ns = NeutronStar(R_eq=R_M, spin_freq_Hz=nu, mass_solar=MASS,
                                oblate=True)
            gr_ns = NeutronStarGR(R_eq=R_M, spin_freq_Hz=nu, mass_solar=MASS,
                                  exterior="kerr", oblate=True)
            d = np.sqrt(np.mean((profile(gr_ns, det) - profile(os_ns, det)) ** 2))
            diff[i, j] = 100.0 * d
            print(f"  nu={nu:4.0f}Hz R={Rk:4.1f}km (a={gr_ns.a:.3f}): "
                  f"OS-vs-fullGR shape RMS = {diff[i, j]:5.2f}%")

    fig, ax = plt.subplots(figsize=(6.4, 4.6))
    im = ax.imshow(diff, origin="lower", aspect="auto", cmap="magma",
                   extent=[R_KM[0]-0.5, R_KM[-1]+0.5,
                           SPINS_HZ[0]-100, SPINS_HZ[-1]+100])
    for i, nu in enumerate(SPINS_HZ):
        for j, Rk in enumerate(R_KM):
            ax.text(Rk, nu, f"{diff[i, j]:.1f}", ha="center", va="center",
                    color="w", fontsize=8)
    ax.set_xlabel(r"equatorial radius $R_{\rm eq}$ [km]")
    ax.set_ylabel("spin frequency [Hz]")
    ax.set_title("OS vs full-GR (Kerr) pulse-profile difference\n"
                 r"frame dragging + quadrupole ($M=1.4\,M_\odot$, $\iota=60^\circ$)")
    cb = fig.colorbar(im, ax=ax)
    cb.set_label("fractional RMS shape difference [%]")
    fig.tight_layout()
    fig.savefig(OUT, dpi=200, bbox_inches="tight")
    print(f"\nSaved: {OUT}")
    print(f"max OS-vs-full-GR difference on grid: {diff.max():.2f}%")


if __name__ == "__main__":
    main()
