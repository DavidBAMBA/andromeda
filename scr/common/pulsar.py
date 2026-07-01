"""
===============================================================================
PulsarImage — hot-spot pulse-profile driver for a rotating neutron star
===============================================================================
Mirrors common.Image, but for a stellar surface + hot spot instead of a black
hole + accretion disk. The heavy GR work (tracing every photon to the surface
and reading off the emission angle cos(psi) and redshift g) is done ONCE by the
Numba kernel _render_hitmap_nb; because those quantities are phase-independent
(the Schwarzschild exterior is static), every rotational phase is then a cheap
NumPy evaluation of spot membership + emission law.

Typical use
-----------
    ns  = NeutronStar(R_eq=5.0, omega_geo=0.02)
    hs  = HotSpot(ns, theta_spot_deg=60, rho_spot_deg=12, phase0_deg=0)
    det = image_plane.detector(D=100, iota=pi/2, x_side=8, x_pixels=128, ratio='1:1')
    pul = PulsarImage(ns, hs, det)
    pul.create_photons()
    prof = pul.pulse_profile(np.arange(0, 360, 10))   # flux vs phase
    img  = pul.render_frame(phase_deg=0.0)            # 2-D intensity map
===============================================================================
"""
import sys
import time
from multiprocessing import cpu_count

import numpy as np
import matplotlib.pyplot as plt
import numba

from scr.common._numba_kernels import _null_omega_nb
from scr.common._numba_kernels_hotspot import (_render_hitmap_nb,
                                               _render_hitmap_oblate_nb)
from scr.common.integrator import integrate, make_events


class PulsarImage:
    """
    Driver tying a NeutronStar, a HotSpot and a detector into pulse profiles
    and phase-resolved images.
    """

    def __init__(self, neutron_star, hot_spot, detector):
        self.ns = neutron_star
        self.spot = hot_spot
        self.detector = detector

        # Photon batch (filled by create_photons).
        self._y0_batch = None
        self._idx_i = None
        self._idx_j = None
        # Phase-independent per-photon hit map (filled by compute_hitmap).
        self._hitmap = None

    # ------------------------------------------------------------------ setup
    def create_photons(self):
        """Build the initial-condition batch, one null 4-momentum per pixel."""
        det = self.detector
        n = det.x_pixels * det.y_pixels
        idx_i = np.empty(n, dtype=np.int32)
        idx_j = np.empty(n, dtype=np.int32)
        y0 = np.empty((n, 8), dtype=np.float64)

        print(f"Creating {n} photons ...")
        k = 0
        for i, a in enumerate(det.alphaRange):
            for j, b in enumerate(det.betaRange):
                idx_i[k] = i
                idx_j[k] = j
                y0[k, :] = det.photon_coords(self.ns, a, b)
                k += 1
        self._idx_i, self._idx_j, self._y0_batch = idx_i, idx_j, y0

    def _geometry(self, r_escape, final_lmbda):
        D = self.detector.D
        r_escape = 1.1 * D if r_escape is None else r_escape
        final_lmbda = 1.5 * D if final_lmbda is None else final_lmbda
        return float(r_escape), float(final_lmbda)

    # ---------------------------------------------------------------- tracing
    def compute_hitmap(self, backend="numba", n_workers=None,
                       r_escape=None, final_lmbda=None,
                       rtol=1e-9, atol=1e-11, progress=True):
        """
        Trace every photon to the surface once and store the phase-independent
        per-photon hit map: (hit, theta, phi, cos_psi, g).

        backend : "numba" (production, parallel) or "scipy" (DOP853, reference).
        """
        if self._y0_batch is None:
            self.create_photons()
        r_esc, final_lmbda = self._geometry(r_escape, final_lmbda)

        t0 = time.perf_counter()
        if backend == "numba":
            hm = self._hitmap_numba(n_workers, r_esc, final_lmbda, rtol, atol,
                                    progress)
        elif backend == "scipy":
            hm = self._hitmap_scipy(r_esc, final_lmbda, rtol, atol, progress)
        else:
            raise ValueError(f"Unknown backend: {backend!r}")
        hm["wall"] = time.perf_counter() - t0
        hm["backend"] = backend
        self._hitmap = hm
        if progress:
            frac = float(hm["hit"].mean())
            print(f"  [{backend}] {hm['wall']:.2f}s; "
                  f"surface-hit fraction = {frac:.3f}")
        return hm

    def _hitmap_numba(self, n_workers, r_esc, final_lmbda, rtol, atol, progress):
        if n_workers is None:
            n_workers = cpu_count()
        n_workers = max(1, n_workers)
        numba.set_num_threads(n_workers)
        omega_nb = (self.ns._omega_nb if self.ns._omega_nb is not None
                    else _null_omega_nb)
        if progress:
            n = self._y0_batch.shape[0]
            kind = "oblate" if self.ns.oblate else "spherical"
            sys.stdout.write(f"  prange ({kind}): {n} photons / {n_workers} "
                             f"threads (first call compiles the kernel) ...\n")
            sys.stdout.flush()
        if self.ns.oblate:
            hit, theta, phi, cospsi, gfac = _render_hitmap_oblate_nb(
                self.ns._rhs_nb, self.ns._metric_nb, omega_nb,
                self._y0_batch, -float(final_lmbda),
                float(self.ns.R_eq), float(self.ns.o2), float(r_esc), rtol, atol)
        else:
            hit, theta, phi, cospsi, gfac = _render_hitmap_nb(
                self.ns._rhs_nb, self.ns._metric_nb, omega_nb,
                self._y0_batch, -float(final_lmbda),
                float(self.ns.EH), float(r_esc), rtol, atol)
        return dict(hit=hit, theta=theta, phi=phi, cospsi=cospsi, gfac=gfac)

    def _hitmap_scipy(self, r_esc, final_lmbda, rtol, atol, progress):
        """Reference path: scipy DOP853 with a (possibly theta-dependent)
        surface event. Slow; used for validation and as a metric-agnostic
        fallback."""
        ns = self.ns

        if ns.oblate:
            # Terminal inward crossing of r = R(theta); escape stays terminal out.
            # The +1e-3 offset matches the numba kernel's eps_surf so the two
            # backends stop at the same numerical surface (clean parity).
            def surface(lmbda, y):
                return y[1] - ns.R_of_theta(y[2]) - 1e-3
            surface.terminal = True
            surface.direction = -1
            surface.name = "surface"

            def escape(lmbda, y):
                return y[1] - r_esc
            escape.terminal = True
            escape.direction = 1
            escape.name = "escape"
            events = [surface, escape]
            hit_status = "surface"
        else:
            events = make_events(ns, acc_structure=None, r_escape=r_esc)
            hit_status = "horizon"

        def rhs(lmbda, q):
            return ns.geodesics(q, lmbda)

        n = self._y0_batch.shape[0]
        hit = np.zeros(n)
        theta = np.zeros(n)
        phi = np.zeros(n)
        cospsi = np.zeros(n)
        gfac = np.zeros(n)

        for k in range(n):
            res = integrate(rhs, self._y0_batch[k], (0.0, -final_lmbda),
                            method="DOP853", events=events,
                            rtol=rtol, atol=atol)
            if res.status == hit_status:
                y = res.y_events[0][0] if len(res.y_events[0]) else res.y[-1]
                cp, g = self._emission_geometry(y)
                hit[k] = 1.0
                theta[k] = y[2]
                phi[k] = y[3]
                cospsi[k] = cp
                gfac[k] = g
            if progress and (k % max(1, n // 20) == 0 or k == n - 1):
                sys.stdout.write(f"\r  [scipy] {k+1}/{n}")
                sys.stdout.flush()
        if progress:
            sys.stdout.write("\n")
        return dict(hit=hit, theta=theta, phi=phi, cospsi=cospsi, gfac=gfac)

    def _emission_geometry(self, y):
        """(cos psi, g) at a surface-hit state, with the full (tilted) surface
        normal so it is correct for both spherical and oblate surfaces."""
        ns = self.ns
        g_tt, g_rr, g_thth, g_phph, g_tph = ns.metric(y[:4])
        k_t, k_r, k_th, k_phi = y[4], y[5], y[6], y[7]
        E_loc = -k_t / np.sqrt(-g_tt)
        p_rhat = k_r / np.sqrt(g_rr)
        p_thhat = k_th / np.sqrt(g_thth)
        Rp = ns.dR_dtheta(y[2])                 # 0 for a spherical surface
        n_rhat = 1.0 / np.sqrt(g_rr)
        n_thhat = -Rp / np.sqrt(g_thth)
        Nn = np.sqrt(n_rhat * n_rhat + n_thhat * n_thhat)
        cospsi = (p_rhat * n_rhat + p_thhat * n_thhat) / (E_loc * Nn)
        Om = ns.Omega_spin
        gfac = (np.sqrt(-g_tt - 2.0*g_tph*Om - g_phph*Om*Om)
                / (1.0 + k_phi*Om/k_t))
        return cospsi, gfac

    def _ensure_hitmap(self):
        if self._hitmap is None:
            self.compute_hitmap()

    # ------------------------------------------------------------- emission
    def _intensity_per_photon(self, phase_deg):
        """I_obs = g^4 * I_em(cos psi), gated by surface hit and spot membership.

        The g^4 factor is the bolometric intensity transform I_obs = g^4 I_em
        (Poutanen & Beloborodov 2006), appropriate for a stellar surface.
        """
        self._ensure_hitmap()
        hm = self._hitmap
        phase = np.radians(phase_deg)
        inside = self.spot.in_spot(hm["theta"], hm["phi"], phase)
        I_em = self.spot.emission(hm["cospsi"])
        return hm["hit"] * inside * (hm["gfac"] ** 4) * I_em

    def render_frame(self, phase_deg=0.0):
        """2-D intensity image of the star at a given rotational phase."""
        I = self._intensity_per_photon(phase_deg)
        img = np.zeros((self.detector.x_pixels, self.detector.y_pixels))
        img[self._idx_i, self._idx_j] = I
        return img

    def pulse_profile(self, phases_deg):
        """Bolometric flux (sum over pixels) as a function of rotational phase."""
        phases_deg = np.atleast_1d(phases_deg)
        return np.array([self._intensity_per_photon(p).sum()
                         for p in phases_deg])

    # ---------------------------------------------------------------- output
    def plot(self, phase_deg=0.0, savefig=False, filename=None, cmap="afmhot"):
        img = self.render_frame(phase_deg)
        mx = img.max()
        if mx > 0:
            img = img / mx
        ax = plt.figure().add_subplot(aspect="equal")
        ax.imshow(img.T, cmap=cmap, origin="lower")
        ax.set_title(f"phase = {phase_deg:.0f}$^\\circ$")
        plt.tick_params(left=False, right=False, labelleft=False,
                        labelbottom=False, bottom=False)
        if savefig and filename:
            plt.savefig("images/" + filename + ".png", dpi=300,
                        bbox_inches="tight")
        plt.show()

    def plot_pulse(self, phases_deg, savefig=False, filename=None):
        prof = self.pulse_profile(phases_deg)
        fig, ax = plt.subplots(figsize=(6, 3.2))
        ax.plot(phases_deg, prof, "-o", ms=3)
        ax.set_xlabel("rotational phase [deg]")
        ax.set_ylabel("bolometric flux [arb.]")
        ax.grid(alpha=0.3)
        if savefig and filename:
            plt.savefig("images/" + filename + ".png", dpi=300,
                        bbox_inches="tight")
        plt.show()
        return prof
