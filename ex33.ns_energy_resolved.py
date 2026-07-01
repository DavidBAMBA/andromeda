"""
===============================================================================
ex33 - Energy-resolved neutron-star pulse profile (NICER-style), Phase 3
===============================================================================
Phase-AND-energy resolved hot-spot signal for a representative isolated
millisecond pulsar (parameters loosely after PSR J0030+0451: M = 1.4 Msun,
R_eq ~ 13 km, nu ~ 205 Hz), with an oblate surface, a Hopf electron-scattering
beaming law and a blackbody colour temperature. Demonstrates the full Phase-3
pipeline: ray-traced hit map -> redshift-shifted blackbody spectrum -> optional
instrument-response fold.

Left  : phase-energy spectrogram (observed photon flux).
Right : energy-band pulse profiles, showing that harder photons are more
        strongly modulated (Doppler/redshift are energy-dependent) — the
        hallmark NICER exploits.

A real posterior-level comparison replaces the blackbody with a tabulated
NSX/McPHAC atmosphere and folds the true NICER ARF/RMF (HEASARC) via
pulse_spectrum.fold_response; the machinery here is exactly that pipeline.

Run from the repo root:
    python ex33.ns_energy_resolved.py
===============================================================================
"""
import math

import numpy as np
import matplotlib.pyplot as plt

from scr.black_holes.neutron_star import NeutronStar
from scr.accretion_structures.hot_spot import HotSpot
from scr.accretion_structures.atmospheres import HopfBeaming
from scr.detectors import image_plane
from scr.common.pulsar import PulsarImage
from scr.common.pulse_spectrum import (phase_energy_map, fold_response,
                                       pulsed_fraction)

import warnings
warnings.filterwarnings("ignore")

# --- representative J0030-like scene --------------------------------------- #
MASS = 1.4
R_KM = 13.0
R_M = R_KM / (1.4766 * MASS)
NU = 205.0
IOTA = math.radians(60.0)
THETA_SPOT, RHO_SPOT = 70.0, 12.0
KT_KEV = 0.15
ENERGIES = np.linspace(0.2, 3.0, 48)          # NICER-like soft X-ray band
PHASES = np.arange(0, 360, 6)
RES = 200
OUT = "images/ns_energy_resolved_ex33.png"


def main():
    ns = NeutronStar(R_eq=R_M, spin_freq_Hz=NU, mass_solar=MASS, oblate=True)
    spot = HotSpot(ns, THETA_SPOT, RHO_SPOT, phase0_deg=0.0,
                   atmosphere=HopfBeaming())
    det = image_plane.detector(D=100.0, iota=IOTA, x_side=9.0,
                               x_pixels=RES, ratio="1:1")
    pul = PulsarImage(ns, spot, det)
    pul.create_photons()
    pul.compute_hitmap(backend="numba")
    print(f"o2={ns.o2:.4f}  R(pole)={ns.R_of_theta(0):.3f}M  R(eq)={R_M:.3f}M")

    # Phase-energy photon signal, then a trivial (identity) response fold.
    signal = phase_energy_map(pul, PHASES, ENERGIES, KT_KEV, quantity="photon")
    counts = fold_response(signal, ENERGIES)     # rmf/arf=None -> identity

    fig, (axL, axR) = plt.subplots(1, 2, figsize=(11.5, 4.6))

    im = axL.pcolormesh(PHASES, ENERGIES, counts.T, cmap="inferno",
                        shading="auto")
    axL.set_xlabel("rotational phase [deg]")
    axL.set_ylabel("observed energy [keV]")
    axL.set_title("phase-energy spectrogram")
    fig.colorbar(im, ax=axL, label="photon flux [arb.]")

    # Pulse profiles in three energy bands (soft / medium / hard).
    bands = [(0.2, 0.6, "soft 0.2-0.6 keV"),
             (0.8, 1.4, "medium 0.8-1.4 keV"),
             (1.8, 3.0, "hard 1.8-3.0 keV")]
    for lo, hi, lab in bands:
        m = (ENERGIES >= lo) & (ENERGIES <= hi)
        prof = counts[:, m].sum(axis=1)
        pf = pulsed_fraction(prof)
        axR.plot(PHASES, prof / prof.max(), label=f"{lab}  (PF={pf:.2f})")
    axR.set_xlabel("rotational phase [deg]")
    axR.set_ylabel("normalised band flux")
    axR.set_title("energy-band pulse profiles")
    axR.set_xlim(0, 360)
    axR.grid(alpha=0.3)
    axR.legend(fontsize=8)

    fig.tight_layout()
    fig.savefig(OUT, dpi=200, bbox_inches="tight")
    print(f"Saved: {OUT}")


if __name__ == "__main__":
    main()
