"""
===============================================================================
ex37 - TARTARUS pulse-profile predictions for the NICER targets J0030 / J0437
===============================================================================
Feeds the PUBLISHED best-fit mass/radius/spin/inclination of the two flagship
NICER millisecond pulsars into TARTARUS and produces the predicted rotational
pulse profile, computed with the full-GR (Kerr) rotating exterior + oblate
surface + a Hopf electron-scattering atmosphere. Each target is shown twice
(full GR vs the Oblate-Schwarzschild approximation) to expose the size of the
frame-dragging + quadrupole correction at the real parameters.

Targets (representative single-spot geometry; the published fits use multi-spot
configurations):
  PSR J0030+0451  Riley et al. 2019 (ApJL 887, L21):  M=1.34 Msun, Req=12.71 km,
                  nu=205.53 Hz
  PSR J0437-4715  Choudhury et al. 2024 (ApJL 971, L20): M=1.418 Msun,
                  Req=11.36 km, nu=173.7 Hz, i=137.5 deg

This is the MODEL side of a NICER comparison. The OBSERVED side (folded
phase-energy counts) plugs into the same pipeline via
pulse_spectrum.load_response_ogip(rmf, arf) + fold_response, using the HEASARC
response files -- no code here changes to run on the real data.

Run:  python ex37.ns_nicer_targets.py
===============================================================================
"""
import math

import numpy as np
import matplotlib.pyplot as plt

from scr.black_holes.neutron_star import NeutronStar
from scr.black_holes.neutron_star_gr import NeutronStarGR
from scr.accretion_structures.hot_spot import HotSpot
from scr.accretion_structures.atmospheres import HopfBeaming
from scr.detectors import image_plane
from scr.common.pulsar import PulsarImage
from scr.common.pulse_spectrum import pulsed_fraction, harmonic_content

import warnings
warnings.filterwarnings("ignore")

KM_PER_MSUN = 1.4766                    # 1 gravitational radius per Msun [km]
RES = 140
PHASES = np.arange(0, 360, 6)

TARGETS = [
    dict(name="PSR J0030+0451", ref="Riley+2019",
         mass=1.34, R_km=12.71, nu=205.53, iota_deg=54.0,
         spot_colat=70.0, spot_rho=25.0),
    dict(name="PSR J0437-4715", ref="Choudhury+2024",
         mass=1.418, R_km=11.36, nu=173.7, iota_deg=137.5,
         spot_colat=30.0, spot_rho=20.0),
]
OUT = "images/ns_nicer_targets_ex37.png"


def profile(ns, iota, spot_colat, spot_rho):
    det = image_plane.detector(D=100.0, iota=iota, x_side=9.0,
                               x_pixels=RES, ratio="1:1")
    spot = HotSpot(ns, spot_colat, spot_rho, 0.0, atmosphere=HopfBeaming())
    pul = PulsarImage(ns, spot, det)
    pul.create_photons()
    pul.compute_hitmap(backend="numba", progress=False)
    return pul.pulse_profile(PHASES)


def main():
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4))

    for ax, tg in zip(axes, TARGETS):
        R_M = tg["R_km"] / (KM_PER_MSUN * tg["mass"])
        iota = math.radians(tg["iota_deg"])
        print(f"\n{tg['name']} ({tg['ref']}): M={tg['mass']} Msun, "
              f"Req={tg['R_km']} km (R={R_M:.2f} M), nu={tg['nu']} Hz")

        os_ns = NeutronStar(R_eq=R_M, spin_freq_Hz=tg["nu"],
                            mass_solar=tg["mass"], oblate=True)
        gr_ns = NeutronStarGR(R_eq=R_M, spin_freq_Hz=tg["nu"],
                              mass_solar=tg["mass"], exterior="kerr", oblate=True)
        print(f"   frame-dragging spin a = {gr_ns.a:.4f}")

        pO = profile(os_ns, iota, tg["spot_colat"], tg["spot_rho"])
        pG = profile(gr_ns, iota, tg["spot_colat"], tg["spot_rho"])
        nO, nG = pO / pO.max(), pG / pG.max()
        rms = 100.0 * np.sqrt(np.mean((nG / nG.mean() - nO / nO.mean()) ** 2))
        print(f"   pulsed fraction: OS={pulsed_fraction(pO):.3f} "
              f"full-GR={pulsed_fraction(pG):.3f}")
        print(f"   harmonics (full-GR) |c_k|/|c_0| = "
              f"{np.round(harmonic_content(pG, 3), 3)}")
        print(f"   OS-vs-full-GR shape RMS = {rms:.2f}%")

        ax.plot(PHASES, nO, "--", color="#2c7fb8", lw=1.8,
                label="Oblate-Schwarzschild")
        ax.plot(PHASES, nG, "-", color="#c0392b", lw=1.8,
                label="full GR (Kerr exterior)")
        ax.set_title(f"{tg['name']}\n"
                     rf"$M={tg['mass']}\,M_\odot$, $R={tg['R_km']}$ km, "
                     rf"$\nu={tg['nu']:.0f}$ Hz", fontsize=10)
        ax.set_xlabel("rotational phase [deg]")
        ax.set_ylabel("normalised flux")
        ax.set_xlim(0, 360)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)

    fig.tight_layout()
    fig.savefig(OUT, dpi=200, bbox_inches="tight")
    print(f"\nSaved: {OUT}")
    print("NOTE: model predictions. For a data-level comparison, fold the "
          "observed HEASARC response via pulse_spectrum.load_response_ogip().")


if __name__ == "__main__":
    main()
