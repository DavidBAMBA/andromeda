"""
===============================================================================
ex32 - Oblate-Schwarzschild (OS) vs Schwarzschild+Doppler (S+D): systematic map
===============================================================================
The research result. For a grid of spin frequency x equatorial radius, TARTARUS
renders the SAME hot-spot pulse profile twice at each grid point:

    * S+D : spherical surface (oblate=False), Doppler at the given spin,
    * OS  : oblate surface R(theta)=R_eq[1+o2 cos^2 theta] (oblate=True),
            SAME spin/Doppler.

Because the Doppler treatment is identical, the difference isolates the effect
of the *stellar oblateness* on the pulse profile. We plot the fractional RMS
difference of the (mean-normalised) profiles as a heat map — the systematic
error incurred by neglecting oblateness, and TARTARUS's independent,
brute-force-geodesic cross-check of the semi-analytic OS approximation used by
X-PSI (cf. Jakab & Morsink 2025).

Run from the repo root:
    python ex32.ns_OS_vs_SD.py
===============================================================================
"""
import math

import numpy as np
import matplotlib.pyplot as plt

from scr.black_holes.neutron_star import NeutronStar
from scr.accretion_structures.hot_spot import HotSpot
from scr.detectors import image_plane
from scr.common.pulsar import PulsarImage

import warnings
warnings.filterwarnings("ignore")

# --- grid + geometry ------------------------------------------------------ #
SPINS_HZ = [200.0, 400.0, 600.0, 800.0]
R_KM = [10.0, 11.0, 12.0, 13.0, 14.0]        # equatorial radius [km]
MASS = 1.4                                    # solar masses
KM_PER_M = 1.4766 * MASS                       # 1 gravitational radius in km
IOTA = math.radians(60.0)
THETA_SPOT, RHO_SPOT = 60.0, 10.0
RES = 56
PHASES = np.arange(0, 360, 10)
OUT = "images/ns_OS_vs_SD_ex32.png"


def profile(R_eq_M, spin_hz, oblate, det):
    ns = NeutronStar(R_eq=R_eq_M, spin_freq_Hz=spin_hz, mass_solar=MASS,
                     oblate=oblate)
    spot = HotSpot(ns, THETA_SPOT, RHO_SPOT, phase0_deg=0.0)
    pul = PulsarImage(ns, spot, det)
    pul.create_photons()
    pul.compute_hitmap(backend="numba", progress=False)
    pr = pul.pulse_profile(PHASES)
    return pr


def main():
    det = image_plane.detector(D=100.0, iota=IOTA, x_side=9.0,
                               x_pixels=RES, ratio="1:1")
    diff = np.zeros((len(SPINS_HZ), len(R_KM)))
    for i, nu in enumerate(SPINS_HZ):
        for j, Rk in enumerate(R_KM):
            R_M = Rk / KM_PER_M
            p_sd = profile(R_M, nu, False, det)
            p_os = profile(R_M, nu, True, det)
            # Mean-normalise (shape comparison), fractional RMS difference.
            s = p_sd / p_sd.mean() if p_sd.mean() > 0 else p_sd
            o = p_os / p_os.mean() if p_os.mean() > 0 else p_os
            diff[i, j] = 100.0 * np.sqrt(np.mean((o - s) ** 2))
            print(f"  nu={nu:4.0f}Hz R={Rk:4.1f}km (R={R_M:.2f}M): "
                  f"OS-vs-S+D shape RMS = {diff[i, j]:5.2f}%")

    fig, ax = plt.subplots(figsize=(6.4, 4.6))
    im = ax.imshow(diff, origin="lower", aspect="auto", cmap="viridis",
                   extent=[R_KM[0]-0.5, R_KM[-1]+0.5,
                           SPINS_HZ[0]-100, SPINS_HZ[-1]+100])
    for i, nu in enumerate(SPINS_HZ):
        for j, Rk in enumerate(R_KM):
            ax.text(Rk, nu, f"{diff[i, j]:.1f}", ha="center", va="center",
                    color="w", fontsize=8)
    ax.set_xlabel(r"equatorial radius $R_{\rm eq}$ [km]")
    ax.set_ylabel("spin frequency [Hz]")
    ax.set_title("OS vs S+D pulse-profile difference "
                 r"($M=1.4\,M_\odot$, $\iota=60^\circ$)")
    cb = fig.colorbar(im, ax=ax)
    cb.set_label("fractional RMS shape difference [%]")
    fig.tight_layout()
    fig.savefig(OUT, dpi=200, bbox_inches="tight")
    print(f"\nSaved: {OUT}")
    print(f"max OS-vs-S+D difference on grid: {diff.max():.2f}% "
          f"(fastest spin, most compact)")


if __name__ == "__main__":
    main()
