"""
===============================================================================
ex35 - "No Gravity vs Strong Gravity" neutron-star light-bending movie
===============================================================================
A TARTARUS remake of the NASA/NICER light-bending visualisation
(https://svs.gsfc.nasa.gov/20268/): a rotating neutron star with a hot spot,
shown twice —

    * No Gravity   : flat-space straight-line projection. The spot foreshortens
                     to a thin crescent and hides for half the rotation.
    * Strong Gravity: full TARTARUS ray tracing. Gravitational light bending
                     (a) magnifies the whole star, (b) keeps the spot large and
                     visible far past the limb, and (c) DEFORMS it into a
                     stretched drop/ellipse — the effect NICER exploits.

A deliberately compact star (R = 4M) is used, exactly as the NASA animation
exaggerates the bending for clarity: the spot deformation is then obvious across
most of the visible face, not only at the extreme limb. Each panel shows the
rotating star (3-D shaded, lon/lat wireframe) above its live brightness curve,
traced out in a yellow->red gradient with a moving marker. The heavy ray tracing
runs ONCE; every frame is a cheap re-evaluation.

Run from the repo root:
    python ex35.ns_light_bending_movie.py            -> images/ns_light_bending_ex35.gif
===============================================================================
"""
import math

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.animation import FuncAnimation, PillowWriter
from scipy.ndimage import rotate as ndrotate

from scr.black_holes.neutron_star import NeutronStar
from scr.accretion_structures.hot_spot import HotSpot
from scr.accretion_structures.atmospheres import Isotropic
from scr.detectors import image_plane
from scr.common.pulsar import PulsarImage

import warnings
warnings.filterwarnings("ignore")

# --- scene (compact star -> strong, visible light bending, NASA-style) ------ #
R_M = 3.8                              # compact surface radius [M] (strong lensing)
NU = 300.0
IOTA = math.radians(90.0)              # EQUATORIAL observer: axis vertical, poles
                                       # sit on the limb -> only strong gravity
                                       # (which sees past the limb) reveals BOTH.
SPOT_COLAT, SPOT_RHO = 45.0, 24.0
D = 500.0
RES = 240
N_FRAMES = 72
ROLL = -30.0                           # roll the view so the spin axis is diagonal
EXT = R_M / (1 - 2 / R_M) ** 0.5 * 1.22   # common panel scale (M); GR looks bigger
OUT = "images/ns_light_bending_ex35.gif"

BG = "#05070f"
NAVY = np.array([0.02, 0.03, 0.09])
STARB = np.array([0.10, 0.21, 0.40])       # sphere base blue
GRIDC = np.array([0.33, 0.74, 0.96])       # cyan wireframe
COL_NOGRAV = np.array([1.00, 0.87, 0.16])  # yellow spot
COL_GRAV = np.array([1.00, 0.45, 0.10])    # orange spot


# --------------------------------------------------------------------------- #
def flat_maps(res, iota, R, ext):
    """No-gravity: near-side intersection of parallel rays with a sphere R."""
    n_obs = np.array([math.sin(iota), 0.0, math.cos(iota)])
    e1 = np.array([0.0, 1.0, 0.0])
    e2 = np.cross(n_obs, e1)
    ax = np.linspace(-ext, ext, res)
    A, B = np.meshgrid(ax, ax, indexing="ij")
    a, b = A.ravel(), B.ravel()
    disc = R * R - a * a - b * b
    hit = disc >= 0.0
    s = np.sqrt(np.clip(disc, 0.0, None))
    P = a[:, None] * e1 + b[:, None] * e2 + s[:, None] * n_obs
    theta = np.arccos(np.clip(P[:, 2] / R, -1, 1))
    phi = np.arctan2(P[:, 1], P[:, 0])
    return hit.astype(float), theta, phi, s / R, (res, res)


def spot_intensity(theta, phi, phase_rad, spots, weight):
    I = np.zeros_like(theta)
    for th_s, rho, phase0, _ in spots:
        cos_rho = math.cos(math.radians(rho))
        phi_s = math.radians(phase0) + phase_rad
        cg = (np.cos(theta) * math.cos(math.radians(th_s))
              + np.sin(theta) * math.sin(math.radians(th_s))
              * np.cos(phi - phi_s))
        I = I + (cg >= cos_rho) * weight
    return I


def scatter2d(idx_i, idx_j, vals, shape):
    img = np.full(shape, np.nan)
    img[idx_i, idx_j] = vals
    return img


def _grid(theta_img, phi_img, n_lat=9, n_lon=12, w=0.04):
    dlat, dlon = np.pi / n_lat, 2 * np.pi / n_lon
    ra = np.mod(theta_img, dlat) / dlat
    rb = np.mod(phi_img, dlon) / dlon
    return np.nan_to_num((np.minimum(ra, 1 - ra) < w)
                         + (np.minimum(rb, 1 - rb) < w)) > 0


def compose(hit_img, theta_img, phi_img, spot_img, shade_img, color):
    H, W = hit_img.shape
    rgb = np.tile(NAVY, (H, W, 1))
    star = np.nan_to_num(hit_img) > 0
    shd = (0.30 + 0.72 * np.clip(np.nan_to_num(shade_img), 0, 1))[..., None]
    rgb[star] = (STARB * shd)[star]                       # 3-D shaded sphere
    g = _grid(theta_img, phi_img) & star
    rgb[g] = (GRIDC * (0.45 + 0.55 * shd))[g]             # cyan wireframe
    b = np.nan_to_num(spot_img)
    if b.max() > 0:
        b = b / b.max()
    m = b > 0.03
    rgb[m] = (0.15 * STARB + np.clip(b[..., None], 0.4, 1.0)
              * color * (0.7 + 0.3 * shd))[m]
    return np.clip(rgb, 0, 1)


def roll_view(rgb):
    """Roll the composed image about the line of sight (aesthetic diagonal axis).
    A roll about the LOS is a physical symmetry, so this changes nothing but the
    on-screen orientation; 'nearest' extends the navy border into the corners."""
    if ROLL == 0.0:
        return rgb
    return ndrotate(rgb, ROLL, axes=(0, 1), reshape=False, order=1, mode="nearest")


def gradient_curve(ax, x, y):
    yn = (y - y.min()) / (np.ptp(y) + 1e-12)
    pts = np.array([x, y]).T.reshape(-1, 1, 2)
    segs = np.concatenate([pts[:-1], pts[1:]], axis=1)
    lc = LineCollection(segs, cmap="autumn", linewidth=2.6)
    lc.set_array(yn[:-1])
    ax.add_collection(lc)


def main():
    # --- Strong gravity: real TARTARUS ray tracing (spherical, compact) ---
    ns = NeutronStar(R_eq=R_M, spin_freq_Hz=NU, oblate=False)
    det = image_plane.detector(D=D, iota=IOTA, x_side=EXT, x_pixels=RES,
                               ratio="1:1")
    pul = PulsarImage(ns, HotSpot(ns, SPOT_COLAT, SPOT_RHO, 0.0), det)
    pul.create_photons()
    pul.compute_hitmap(backend="numba")
    hm = pul._hitmap
    shp = (det.x_pixels, det.y_pixels)
    hitG = scatter2d(pul._idx_i, pul._idx_j, hm["hit"], shp)
    thG = scatter2d(pul._idx_i, pul._idx_j, hm["theta"], shp)
    phG = scatter2d(pul._idx_i, pul._idx_j, hm["phi"], shp)
    shdG = scatter2d(pul._idx_i, pul._idx_j, hm["cospsi"], shp)   # limb darkening
    wG = hm["hit"] * hm["gfac"] ** 4

    # --- No gravity: flat-space projection at the SAME scale ---
    hitF, thF, phF, cvF, shpF = flat_maps(RES, IOTA, R_M, EXT)
    fi, fj = np.arange(RES * RES) // RES, np.arange(RES * RES) % RES
    hitF2 = scatter2d(fi, fj, hitF, shpF)
    thF2 = scatter2d(fi, fj, thF, shpF)
    phF2 = scatter2d(fi, fj, phF, shpF)
    shdF = scatter2d(fi, fj, cvF, shpF)
    wF = hitF * np.clip(cvF, 0, None)

    spots = [(SPOT_COLAT, SPOT_RHO, 0.0, Isotropic())]
    phases = np.linspace(0, 360, N_FRAMES, endpoint=False)
    profG = np.array([spot_intensity(hm["theta"], hm["phi"], math.radians(p),
                                     spots, wG).sum() for p in phases])
    profF = np.array([spot_intensity(thF, phF, math.radians(p),
                                     spots, wF).sum() for p in phases])
    profG /= profG.max()
    profF /= profF.max()

    def frameG(p):
        s = scatter2d(pul._idx_i, pul._idx_j,
                      spot_intensity(hm["theta"], hm["phi"], math.radians(p),
                                     spots, wG), shp)
        return roll_view(compose(hitG, thG, phG, s, shdG, COL_GRAV))

    def frameF(p):
        s = scatter2d(fi, fj,
                      spot_intensity(thF, phF, math.radians(p), spots, wF), shpF)
        return roll_view(compose(hitF2, thF2, phF2, s, shdF, COL_NOGRAV))

    # --- figure ---
    fig = plt.figure(figsize=(11, 6.6), facecolor=BG)
    gs = fig.add_gridspec(2, 2, height_ratios=[2.5, 1.0], hspace=0.06,
                          wspace=0.05, left=0.04, right=0.98, top=0.94,
                          bottom=0.08)
    axNF, axSF = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1])
    axNP, axSP = fig.add_subplot(gs[1, 0]), fig.add_subplot(gs[1, 1])

    for ax, title in ((axNF, "No Gravity"), (axSF, "Strong Gravity")):
        ax.set_facecolor(BG); ax.set_xticks([]); ax.set_yticks([])
        ax.set_title(title, color="white", fontsize=16, pad=8)
        for sp in ax.spines.values():
            sp.set_visible(False)
    imN = axNF.imshow(np.transpose(frameF(0), (1, 0, 2)), origin="lower")
    imS = axSF.imshow(np.transpose(frameG(0), (1, 0, 2)), origin="lower")

    for ax, prof in ((axNP, profF), (axSP, profG)):
        ax.set_facecolor(BG)
        gradient_curve(ax, phases, prof)
        ax.set_xlim(0, 360); ax.set_ylim(-0.05, 1.12)
        ax.set_xticks([]); ax.set_yticks([])
        ax.set_ylabel("Brightness", color="white", fontsize=11)
        ax.set_xlabel("Time", color="white", fontsize=11)
        for sp in ax.spines.values():
            sp.set_color("#3a4a66")
    dotN, = axNP.plot([phases[0]], [profF[0]], "o", color="white", ms=7, zorder=5)
    dotS, = axSP.plot([phases[0]], [profG[0]], "o", color="white", ms=7, zorder=5)

    def update(k):
        p = phases[k]
        imN.set_data(np.transpose(frameF(p), (1, 0, 2)))
        imS.set_data(np.transpose(frameG(p), (1, 0, 2)))
        dotN.set_data([p], [profF[k]])
        dotS.set_data([p], [profG[k]])
        return imN, imS, dotN, dotS

    anim = FuncAnimation(fig, update, frames=N_FRAMES, blit=False)
    anim.save(OUT, writer=PillowWriter(fps=15),
              savefig_kwargs={"facecolor": BG})
    print(f"Saved: {OUT}")
    print(f"pulsed fraction  No-Gravity={np.ptp(profF)/(profF.max()+profF.min()):.2f}"
          f"  vs  Strong-Gravity={np.ptp(profG)/(profG.max()+profG.min()):.2f}")


if __name__ == "__main__":
    main()
