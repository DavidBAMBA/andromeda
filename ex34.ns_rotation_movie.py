"""
===============================================================================
ex34 - Rotating neutron-star hot-spot animation (interactive-camera demo)
===============================================================================
Demonstrates the key performance property of the driver: the geodesics are
integrated ONCE (compute_hitmap); every rotational phase is then a cheap NumPy
re-evaluation (render_frame), so a full-rotation movie is essentially free after
the single ray-tracing pass. This is exactly the loop an interactive camera
(matplotlib slider / Qt) would run — phase never rebuilds the photon batch.

Writes an animated GIF of one full rotation.

Run from the repo root:
    python ex34.ns_rotation_movie.py
===============================================================================
"""
import math
import time

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter

from scr.black_holes.neutron_star import NeutronStar
from scr.accretion_structures.hot_spot import HotSpot
from scr.accretion_structures.atmospheres import HopfBeaming
from scr.detectors import image_plane
from scr.common.pulsar import PulsarImage

import warnings
warnings.filterwarnings("ignore")

MASS = 1.4
R_M = 12.0 / (1.4766 * MASS)
NU = 600.0
IOTA = math.radians(75.0)
RES = 220
N_FRAMES = 60
OUT = "images/ns_rotation_ex34.gif"


def main():
    ns = NeutronStar(R_eq=R_M, spin_freq_Hz=NU, mass_solar=MASS, oblate=True)
    spot = HotSpot(ns, theta_spot_deg=70, rho_spot_deg=13, phase0_deg=0.0,
                   atmosphere=HopfBeaming())
    det = image_plane.detector(D=100.0, iota=IOTA, x_side=9.0,
                               x_pixels=RES, ratio="1:1")
    pul = PulsarImage(ns, spot, det)
    pul.create_photons()
    pul.compute_hitmap(backend="numba")          # the ONE expensive pass

    phases = np.linspace(0, 360, N_FRAMES, endpoint=False)
    prof = pul.pulse_profile(phases)
    vmax = max(pul.render_frame(float(p)).max() for p in phases)

    # Time the per-frame cost (post-hitmap) to make the point.
    t0 = time.perf_counter()
    frames = [pul.render_frame(float(p)) for p in phases]
    dt = (time.perf_counter() - t0) / N_FRAMES
    print(f"per-frame render (hit map cached): {dt*1e3:.2f} ms  "
          f"-> {1.0/dt:.0f} fps")

    fig, (axI, axP) = plt.subplots(1, 2, figsize=(10.5, 4.6))
    imshow = axI.imshow(frames[0].T, cmap="afmhot", origin="lower",
                        extent=[-9, 9, -9, 9], vmin=0, vmax=vmax,
                        interpolation="nearest")
    axI.set_xlabel(r"$\alpha\ [M]$"); axI.set_ylabel(r"$\beta\ [M]$")
    axI.set_title(rf"$\nu={NU:.0f}$ Hz, $\iota=75^\circ$ (oblate)")

    axP.plot(phases, prof, color="0.6", lw=1.2)
    marker, = axP.plot([phases[0]], [prof[0]], "o", color="#c0392b", ms=7)
    axP.set_xlabel("phase [deg]"); axP.set_ylabel("bolometric flux [arb.]")
    axP.set_xlim(0, 360); axP.grid(alpha=0.3)

    def update(k):
        imshow.set_data(frames[k].T)
        marker.set_data([phases[k]], [prof[k]])
        return imshow, marker

    anim = FuncAnimation(fig, update, frames=N_FRAMES, blit=True)
    anim.save(OUT, writer=PillowWriter(fps=15))
    print(f"Saved: {OUT}")


if __name__ == "__main__":
    main()
