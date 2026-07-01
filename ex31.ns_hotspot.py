"""
===============================================================================
ex31 - Neutron-star hot-spot light bending (Phase 1, spherical)
===============================================================================
Backward ray tracing of a rotating neutron star with a single circular hot spot
on its (Schwarzschild-exterior) surface. Demonstrates the three signatures of
strong-field surface emission:

  * gravitational light bending (the spot stays visible well past phase 90 deg,
    and a clean zero-flux window appears only on the far side),
  * relativistic Doppler boosting (the approaching limb is much brighter than
    the sub-observer phase),
  * the rotational pulse profile (flux vs phase).

Produces a 2-panel figure: the surface image at the peak phase + the pulse
profile. The heavy geodesic integration runs once (Numba); every phase is then
a cheap NumPy evaluation.

Run from the repo root:
    python ex31.ns_hotspot.py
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


# --- scene ---------------------------------------------------------------- #
R_EQ = 4.5           # equatorial surface radius [M]
OMEGA = 0.06         # geometrized surface angular velocity [1/M]
THETA_SPOT = 90.0    # spot colatitude [deg]  (equatorial)
RHO_SPOT = 15.0      # spot angular radius [deg]
IOTA = math.pi / 2   # edge-on observer
D = 100.0            # observer distance [M]
RES = 400            # pixels per side
OUT = "images/ns_hotspot_ex31.png"


def main():
    ns = NeutronStar(R_eq=R_EQ, omega_geo=OMEGA)
    spot = HotSpot(ns, theta_spot_deg=THETA_SPOT, rho_spot_deg=RHO_SPOT,
                   phase0_deg=0.0, limb_darkening=True)
    det = image_plane.detector(D=D, iota=IOTA, x_side=8.0,
                               x_pixels=RES, ratio="1:1")

    pul = PulsarImage(ns, spot, det)
    pul.create_photons()
    pul.compute_hitmap(backend="numba")

    phases = np.arange(0, 360, 5)
    prof = pul.pulse_profile(phases)
    peak_phase = float(phases[int(np.argmax(prof))])
    print(f"Peak flux at phase {peak_phase:.0f} deg "
          f"(pulsed fraction "
          f"{(prof.max()-prof.min())/(prof.max()+prof.min()):.2f})")

    img = pul.render_frame(peak_phase)
    if img.max() > 0:
        img = img / img.max()

    fig, (axL, axR) = plt.subplots(1, 2, figsize=(11, 4.6))

    axL.imshow(img.T, cmap="afmhot", origin="lower",
               extent=[-8, 8, -8, 8], interpolation="nearest")
    axL.set_title(rf"surface image @ phase {peak_phase:.0f}$^\circ$ "
                  rf"($R={R_EQ}M$, edge-on)")
    axL.set_xlabel(r"$\alpha\ [M]$")
    axL.set_ylabel(r"$\beta\ [M]$")
    axL.set_aspect("equal")

    axR.plot(phases, prof, "-", color="#c0392b", lw=1.8)
    axR.axvspan(150, 210, color="0.85", label="hidden (light-bending limit)")
    axR.set_title("pulse profile (light bending + Doppler)")
    axR.set_xlabel("rotational phase [deg]")
    axR.set_ylabel("bolometric flux [arb.]")
    axR.set_xlim(0, 360)
    axR.grid(alpha=0.3)
    axR.legend(fontsize=8, loc="upper left")

    fig.tight_layout()
    fig.savefig(OUT, dpi=200, bbox_inches="tight")
    print(f"Saved: {OUT}")


if __name__ == "__main__":
    main()
