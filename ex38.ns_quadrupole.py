"""
===============================================================================
ex38 - The neutron-star quadrupole: Oblate-Schwarzschild -> Kerr -> Hartle-Thorne
===============================================================================
The exterior spacetime of a rotating neutron star carries a mass quadrupole
Q = -kappa J^2/M whose strength kappa ~ 2-8 depends on the equation of state.
The Kerr metric fixes kappa = 1; only the Hartle-Thorne metric lets kappa float
to the physical NS value. This script isolates that effect: for a fast pulsar it
overlays the SAME hot-spot pulse profile computed with

    * OS            : Schwarzschild metric + oblate surface (no frame dragging),
    * full GR, Kerr : exact Kerr exterior (kappa = 1),
    * full GR, HT   : Hartle-Thorne exterior with kappa = 2, 4, 6,

so the fan-out of the HT curves is the pure quadrupole signature that a
Kerr-exterior (or OS) model cannot reproduce. This is the NS-specific full-GR
correction TARTARUS adds on top of X-PSI-style OS modelling.

Run:  python ex38.ns_quadrupole.py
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

R_M = 5.0
NU = 700.0
IOTA = math.radians(65.0)
THETA_SPOT, RHO_SPOT = 60.0, 12.0
RES = 120
PHASES = np.arange(0, 360, 8)
OUT = "images/ns_quadrupole_ex38.png"


def nprofile(ns, det):
    pul = PulsarImage(ns, HotSpot(ns, THETA_SPOT, RHO_SPOT, 0.0), det)
    pul.create_photons()
    pul.compute_hitmap(backend="numba", progress=False)
    p = pul.pulse_profile(PHASES)
    return p / p.mean()


def main():
    det = image_plane.detector(D=100.0, iota=IOTA, x_side=8.0, x_pixels=RES,
                               ratio="1:1")

    models = [
        ("OS (Schwarzschild)", NeutronStar(R_eq=R_M, spin_freq_Hz=NU, oblate=True),
         "0.5", "--"),
        (r"full GR, Kerr ($\kappa=1$)",
         NeutronStarGR(R_eq=R_M, spin_freq_Hz=NU, exterior="kerr", oblate=True),
         "#c0392b", "-"),
        (r"HT ($\kappa=2$)",
         NeutronStarGR(R_eq=R_M, spin_freq_Hz=NU, exterior="ht", q_factor=2.0,
                       oblate=True), "#e67e22", "-"),
        (r"HT ($\kappa=4$)",
         NeutronStarGR(R_eq=R_M, spin_freq_Hz=NU, exterior="ht", q_factor=4.0,
                       oblate=True), "#2980b9", "-"),
        (r"HT ($\kappa=6$)",
         NeutronStarGR(R_eq=R_M, spin_freq_Hz=NU, exterior="ht", q_factor=6.0,
                       oblate=True), "#8e44ad", "-"),
    ]
    a = models[1][1].a
    print(f"R={R_M}M, nu={NU}Hz, spin a={a:.3f}  (Q = -kappa a^2/M)")

    profiles = [(lab, nprofile(ns, det), col, ls) for lab, ns, col, ls in models]
    kerr_ref = profiles[1][1]                      # Kerr profile (kappa = 1)

    fig, (axL, axR) = plt.subplots(1, 2, figsize=(12, 4.6))
    for lab, p, col, ls in profiles:
        axL.plot(PHASES, p, ls, color=col, lw=1.9, label=lab)
        # residual against Kerr -> isolates the quadrupole (and, for OS, the
        # whole frame-dragging correction).
        axR.plot(PHASES, 100.0 * (p - kerr_ref), ls, color=col, lw=1.9)
        rms = 100.0 * np.sqrt(np.mean((p - profiles[0][1]) ** 2))
        print(f"  {lab:26s}: shape RMS vs OS = {rms:5.2f}%")

    axL.set_xlabel("rotational phase [deg]")
    axL.set_ylabel("normalised flux")
    axL.set_title("Pulse profile vs spacetime model")
    axL.set_xlim(0, 360); axL.grid(alpha=0.3); axL.legend(fontsize=8, ncol=2)

    axR.axhline(0, color="#c0392b", lw=1.0)
    axR.set_xlabel("rotational phase [deg]")
    axR.set_ylabel(r"residual vs Kerr  [% of mean flux]")
    axR.set_title("frame dragging (OS) vs quadrupole (HT fan)")
    axR.set_xlim(0, 360); axR.grid(alpha=0.3)

    fig.suptitle(rf"$R={R_M}M$, $\nu={NU:.0f}$ Hz, $a={a:.2f}$,  "
                 r"$Q=-\kappa\,J^2/M$", y=1.02)
    fig.tight_layout()
    fig.savefig(OUT, dpi=200, bbox_inches="tight")
    print(f"\nSaved: {OUT}")


if __name__ == "__main__":
    main()
