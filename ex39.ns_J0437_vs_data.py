"""
===============================================================================
ex39 - TARTARUS vs REAL NICER data: PSR J0437-4715
===============================================================================
Overlays a TARTARUS full-GR two-hot-spot model on the REAL NICER 3C50
phase-folded data of PSR J0437-4715 (Choudhury et al. 2024 reproduction
package, Zenodo 13766753), folded through the REAL NICER effective area (ARF).

  * data  : j0437_3c50_..._converted_to_counts.txt  (270 channels x 32 phases,
            ~2.1e6 counts, 0.30-3.0 keV)
  * model : NeutronStarGR (exact Kerr exterior) + two hot spots + blackbody
            surface, at published-headline parameters (M ~ 1.42 Msun,
            R_eq ~ 11.36 km, spin 173.6 Hz, cos i ~ -0.73), folded through the
            real ARF over the data band.

This is a SHAPE/consistency check, not a posterior fit (no background,
interstellar absorption or NICER RMF fitted here -- the RMF conserves total
counts so it drops out of the energy-summed pulse profile). It demonstrates the
end-to-end pipeline running on genuine NICER data and producing a physically
consistent low-amplitude pulse and soft thermal spectrum.

Run:  python ex39.ns_J0437_vs_data.py
===============================================================================
"""
import math

import numpy as np
import matplotlib.pyplot as plt

from scr.black_holes.neutron_star_gr import NeutronStarGR
from scr.accretion_structures.hot_spot import HotSpot
from scr.accretion_structures.atmospheres import HopfBeaming
from scr.detectors import image_plane
from scr.common.pulsar import PulsarImage
from scr.common.pulse_spectrum import (phase_energy_map, load_nicer_3c50,
                                       pulsed_fraction)

import warnings
warnings.filterwarnings("ignore")

DATA_DIR = ("datos_nicer/PSR_J0437_4715_NICER_XPSI_analysis/"
            "PSR_J0437_4715_NICER_XPSI_analysis/J0437_prodcuts/3C50")

# --- published-headline J0437 parameters (Choudhury et al. 2024) ------------
MASS = 1.42
R_KM = 11.36
R_M = R_KM / (1.4766 * MASS)
NU = 173.6
INC = math.radians(137.0)                     # cos i ~ -0.73
# two hot spots: (colatitude deg, angular radius deg, kT keV, phase0 deg)
SPOTS = [(24.0, 10.0, 0.19, 0.0),             # primary  (log10 T ~ 6.35)
         (150.0, 28.0, 0.11, 175.0)]          # large cooler secondary
RES = 200
OUT = "images/ns_J0437_vs_data_ex39.png"


def model_signals(energies, phases_deg):
    """Two-spot phase-energy photon signal, ray traced once and summed."""
    ns = NeutronStarGR(R_eq=R_M, spin_freq_Hz=NU, mass_solar=MASS,
                       exterior="kerr", oblate=True)
    det = image_plane.detector(D=100.0, iota=INC, x_side=1.3 * R_M, x_pixels=RES,
                               ratio="1:1")
    pul = PulsarImage(ns, HotSpot(ns, *SPOTS[0][:2], SPOTS[0][3],
                                  atmosphere=HopfBeaming()), det)
    pul.create_photons()
    pul.compute_hitmap(backend="numba")        # ONE ray-tracing pass

    total = np.zeros((len(phases_deg), len(energies)))
    for colat, rho, kT, ph0 in SPOTS:
        pul.spot = HotSpot(ns, colat, rho, ph0, atmosphere=HopfBeaming())
        total += phase_energy_map(pul, phases_deg, energies, kT, quantity="photon")
    return total


def main():
    d = load_nicer_3c50(DATA_DIR)
    counts, phases01 = d["counts"], d["phases"]
    n_phase = counts.shape[1]
    obs_prof = counts.sum(axis=0)                          # per phase
    obs_spec = counts.sum(axis=1)                          # per channel
    obs_err = np.sqrt(obs_prof)

    # --- model on the real ARF grid, restricted to the data band ---
    band = (d["arf_e"] >= 0.28) & (d["arf_e"] <= 3.05)
    E = d["arf_e"][band][::3]                              # subsample for speed
    area = np.interp(E, d["arf_e"], d["arf_area"])
    dE = np.gradient(E)
    phases_deg = (phases01 * 360.0)

    sig = model_signals(E, phases_deg)                    # (Nphase, NE) photons
    mod = (sig * (area * dE)[None, :]).sum(axis=1)         # fold ARF -> per phase

    # Align arbitrary phase zero by circular cross-correlation.
    cc = [np.corrcoef(np.roll(mod, k), obs_prof)[0, 1] for k in range(n_phase)]
    mod = np.roll(mod, int(np.argmax(cc)))

    # The unpulsed background + absolute normalisation are physical nuisances
    # (TARTARUS predicts the pulse SHAPE, not the source+background+absorption
    # level). Fit them out with a weighted affine map  obs ~ A*mod + B.
    w = 1.0 / obs_err ** 2
    Sxx = np.sum(w * mod * mod); Sx = np.sum(w * mod); S1 = np.sum(w)
    Sy = np.sum(w * obs_prof); Sxy = np.sum(w * mod * obs_prof)
    det = Sxx * S1 - Sx * Sx
    A = (Sxy * S1 - Sx * Sy) / det
    B = (Sxx * Sy - Sx * Sxy) / det
    fit = A * mod + B
    resid = (obs_prof - fit) / obs_err
    chi2 = np.sum(resid ** 2)
    dof = n_phase - 2

    print(f"R={R_KM}km (R={R_M:.2f}M), nu={NU}Hz, i=137deg")
    print(f"  observed pulsed fraction = {pulsed_fraction(obs_prof):.3f}")
    print(f"  model    pulsed fraction = {pulsed_fraction(fit):.3f}")
    print(f"  shape fit chi2/dof = {chi2:.1f}/{dof} = {chi2/dof:.2f} "
          f"(background level B and norm A fitted out)")

    fig, (axP, axR) = plt.subplots(2, 1, figsize=(7.6, 6.2),
                                   gridspec_kw={"height_ratios": [3, 1]},
                                   sharex=True)
    ph2 = np.concatenate([phases01, phases01 + 1.0])       # two cycles
    axP.errorbar(ph2, np.tile(obs_prof, 2), yerr=np.tile(obs_err, 2),
                 fmt="o", ms=3.5, color="0.25", capsize=0, label="NICER 3C50 data")
    axP.plot(ph2, np.tile(fit, 2), "-", color="#c0392b", lw=2.2,
             label="TARTARUS full-GR model (+bkg)")
    axP.set_ylabel("counts / phase bin")
    axP.set_title("PSR J0437-4715: TARTARUS vs real NICER data (0.3-3 keV)")
    axP.legend(fontsize=9); axP.grid(alpha=0.3)
    axP.text(0.02, 0.05, rf"$\chi^2/\nu = {chi2/dof:.2f}$", transform=axP.transAxes,
             fontsize=11, color="#c0392b")

    axR.axhspan(-1, 1, color="0.85"); axR.axhline(0, color="0.4", lw=0.8)
    axR.plot(ph2, np.tile(resid, 2), "o-", ms=3, color="#c0392b", lw=1)
    axR.set_ylabel(r"resid [$\sigma$]"); axR.set_xlabel("rotational phase (cycles)")
    axR.grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(OUT, dpi=200, bbox_inches="tight")
    print(f"\nSaved: {OUT}")
    print("(spectrum needs the NICER RMF + background + absorption -- X-PSI's "
          "forward model; the RMF cancels in the energy-summed pulse profile.)")


if __name__ == "__main__":
    main()
