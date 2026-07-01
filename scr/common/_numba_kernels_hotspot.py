"""
Numba kernel for neutron-star hot-spot ray tracing.

Reuses the EXISTING, unmodified ``_solve_photon_nb`` from ``_numba_kernels``.
That solver already stops (status == 1) at the terminal inward crossing of
``r = r_hor + eps``; passing ``r_hor = R_star`` therefore makes it stop exactly
at the stellar surface — a backward-traced photon "originates" there.

The only genuinely new numerics are read off the photon's *own* final momentum
at the surface, so no closed-form shortcut and no change to the RK45 core:

    cos(psi) = (k_r / sqrt(g_rr)) / (-k_t / sqrt(-g_tt))     # local emission angle
    g        = sqrt(-g_tt - 2*Omega*g_tph - Omega^2*g_phph)
               / (1 + k_phi*Omega/k_t)                       # redshift factor

The ``g`` expression is letter-for-letter the redshift already used by
``doppler_shift`` / ``_doppler_inline_nb`` — only ``Omega`` differs (constant
rigid rotation instead of the Keplerian disk value).

Both ``cos(psi)`` and ``g`` are **independent of the rotational phase** (the
Schwarzschild exterior is static): the phase only moves the spot. So we
integrate every photon ONCE and return a per-photon "hit map"; the phase-
dependent spot membership + emission law are applied cheaply downstream
(NumPy, in common/pulsar.py), which also makes the Phase-3 atmosphere-table
upgrade a one-line change with no kernel recompile.
"""
from math import cos as mcos, sin as msin

import numpy as np
from numba import njit, prange

from scr.common._numba_kernels import _solve_photon_nb, _hermite_interp


@njit(parallel=True, nogil=True, cache=False)
def _render_hitmap_nb(rhs, metric, omega,
                      y0_batch, lmbda_end, r_surf, r_esc, rtol, atol):
    """
    Trace every photon to the stellar surface and read off the emission
    geometry there. Phase-independent; evaluated once per (D, iota, resolution).

    Parameters
    ----------
    rhs, metric, omega : njit hooks of the NeutronStar (_rhs_nb, _metric_nb,
        _omega_nb). ``omega(r)`` is the constant surface angular velocity.
    y0_batch : float64[n, 8]  initial photon states from detector.photon_coords.
    lmbda_end : float   affine-parameter end (negative: backward tracing).
    r_surf : float      stellar surface radius R_star (passed as _solve's r_hor).
    r_esc : float       escape radius (terminal outward).

    Returns
    -------
    hit    : float64[n]  1.0 if the photon reached the surface, else 0.0
    theta  : float64[n]  surface-hit colatitude
    phi    : float64[n]  surface-hit azimuth
    cospsi : float64[n]  cos of the local emission angle
    gfac   : float64[n]  redshift factor g = nu_obs / nu_em
    """
    n = y0_batch.shape[0]
    hit = np.zeros(n)
    theta = np.zeros(n)
    phi = np.zeros(n)
    cospsi = np.zeros(n)
    gfac = np.zeros(n)

    for idx in prange(n):
        status, y, n_hits, y_hits = _solve_photon_nb(
            rhs, y0_batch[idx], lmbda_end, r_surf, r_esc, rtol, atol)

        # status == 1 -> terminal inward crossing == stellar surface hit.
        if status == 1:
            g_tt, g_rr, g_thth, g_phph, g_tph = metric(y[:4])
            k_t = y[4]
            k_r = y[5]
            k_phi = y[7]

            # Local static-frame energy and radial momentum.
            E_loc = -k_t / (-g_tt) ** 0.5
            p_r = k_r / g_rr ** 0.5
            cp = p_r / E_loc

            Om = omega(y[1])
            gsh = ((-g_tt - 2.0 * g_tph * Om - g_phph * Om * Om) ** 0.5) \
                / (1.0 + k_phi * Om / k_t)

            hit[idx] = 1.0
            theta[idx] = y[2]
            phi[idx] = y[3]
            cospsi[idx] = cp
            gfac[idx] = gsh

    return hit, theta, phi, cospsi, gfac


# ===========================================================================
# Phase 2 — Oblate-Schwarzschild surface (theta-dependent stopping radius)
# ===========================================================================

@njit(cache=True)
def _R_surf_nb(theta, R_eq, o2):
    """Oblate surface radius R(theta) = R_eq [1 + o2 cos^2(theta)]."""
    c = mcos(theta)
    return R_eq * (1.0 + o2 * c * c)


@njit(cache=True, fastmath=False)
def _bisect_oblate(y0, dy0, y1, dy1, h, R_eq, o2, eps, n):
    """Refine the crossing of  r - R(theta) - eps = 0  on the Hermite arc."""
    s_lo, s_hi = 0.0, 1.0
    y_lo = _hermite_interp(y0, dy0, y1, dy1, h, 0.0, n)
    g_lo = y_lo[1] - _R_surf_nb(y_lo[2], R_eq, o2) - eps
    for _ in range(40):
        s_mid = 0.5 * (s_lo + s_hi)
        y_mid = _hermite_interp(y0, dy0, y1, dy1, h, s_mid, n)
        g_mid = y_mid[1] - _R_surf_nb(y_mid[2], R_eq, o2) - eps
        if g_mid * g_lo < 0.0:
            s_hi = s_mid
        else:
            s_lo = s_mid
            g_lo = g_mid
    return _hermite_interp(y0, dy0, y1, dy1, h, 0.5 * (s_lo + s_hi), n)


@njit(cache=True, fastmath=False)
def _solve_photon_nb_oblate(rhs, y0, lmbda_end, R_eq, o2, r_esc, rtol, atol):
    """RK45 (Dormand-Prince) photon integrator with a THETA-DEPENDENT surface
    event r = R(theta) (terminal, inward) and an escape event (terminal,
    outward). A structural copy of ``_solve_photon_nb`` with the constant-radius
    horizon threshold generalised to the oblate surface; the core RK45 step is
    identical. Returns (status, y_final): status 1 = surface, 2 = escape,
    0 = max lambda, -1 = nonfinite.
    """
    n = 8
    y = y0.copy()
    t0, t1 = 0.0, float(lmbda_end)
    sgn = 1.0 if t1 >= t0 else -1.0
    forward = sgn > 0.0

    h_max = abs(t1 - t0)
    h_min = 1e-14
    h = max(h_min, min(1e-2, h_max)) * sgn

    safety, min_scale, max_scale = 0.9, 0.2, 5.0
    max_steps = 1_000_000
    eps_surf = 1e-3

    A21 = 1.0/5.0
    A31 = 3.0/40.0;   A32 = 9.0/40.0
    A41 = 44.0/45.0;  A42 = -56.0/15.0;  A43 = 32.0/9.0
    A51 = 19372.0/6561.0;   A52 = -25360.0/2187.0
    A53 = 64448.0/6561.0;   A54 = -212.0/729.0
    A61 = 9017.0/3168.0;    A62 = -355.0/33.0;   A63 = 46732.0/5247.0
    A64 = 49.0/176.0;       A65 = -5103.0/18656.0
    A71 = 35.0/384.0;       A73 = 500.0/1113.0;  A74 = 125.0/192.0
    A75 = -2187.0/6784.0;   A76 = 11.0/84.0
    B41 = 5179.0/57600.0;   B43 = 7571.0/16695.0
    B44 = 393.0/640.0;      B45 = -92097.0/339200.0
    B46 = 187.0/2100.0;     B47 = 1.0/40.0

    status = 0
    y_tmp = np.empty(n)
    y_new = np.empty(n)

    surf_prev = y[1] - _R_surf_nb(y[2], R_eq, o2) - eps_surf
    escape_prev = y[1] - r_esc

    k1 = rhs(y)
    for m in range(n):
        if not np.isfinite(k1[m]):
            return -1, y

    t, accepted = t0, 0
    while accepted < max_steps:
        if abs(h) < h_min:
            h = h_min * sgn
        elif abs(h) > h_max:
            h = h_max * sgn
        if forward and t + h > t1:
            h = t1 - t
        if (not forward) and t + h < t1:
            h = t1 - t
        if (forward and t >= t1) or ((not forward) and t <= t1):
            status = 0
            break

        for m in range(n):
            y_tmp[m] = y[m] + h * A21 * k1[m]
        k2 = rhs(y_tmp)
        for m in range(n):
            y_tmp[m] = y[m] + h * (A31*k1[m] + A32*k2[m])
        k3 = rhs(y_tmp)
        for m in range(n):
            y_tmp[m] = y[m] + h * (A41*k1[m] + A42*k2[m] + A43*k3[m])
        k4 = rhs(y_tmp)
        for m in range(n):
            y_tmp[m] = y[m] + h * (A51*k1[m] + A52*k2[m] + A53*k3[m] + A54*k4[m])
        k5 = rhs(y_tmp)
        for m in range(n):
            y_tmp[m] = y[m] + h * (A61*k1[m] + A62*k2[m] + A63*k3[m] + A64*k4[m] + A65*k5[m])
        k6 = rhs(y_tmp)
        for m in range(n):
            y_new[m] = y[m] + h * (A71*k1[m] + A73*k3[m] + A74*k4[m] + A75*k5[m] + A76*k6[m])
        k7 = rhs(y_new)

        err_acc = 0.0
        ok_finite = True
        for m in range(n):
            if not np.isfinite(y_new[m]):
                ok_finite = False
                break
            y4 = y[m] + h * (B41*k1[m] + B43*k3[m] + B44*k4[m] + B45*k5[m] + B46*k6[m] + B47*k7[m])
            sc = atol + rtol * max(abs(y[m]), abs(y_new[m]))
            err_acc += ((y_new[m] - y4) / sc) ** 2
        if not ok_finite:
            return -1, y
        en = (err_acc / n) ** 0.5

        if en <= 1.0 or abs(h) <= 1.0001 * h_min:
            surf_new = y_new[1] - _R_surf_nb(y_new[2], R_eq, o2) - eps_surf
            escape_new = y_new[1] - r_esc

            if surf_prev > 0.0 and surf_new <= 0.0:
                y[:] = _bisect_oblate(y, k1, y_new, k7, h, R_eq, o2, eps_surf, n)
                status = 1
                break
            if escape_prev < 0.0 and escape_new >= 0.0:
                status = 2
                y[:] = y_new
                break

            t = t + h
            y[:] = y_new
            k1[:] = k7
            surf_prev = surf_new
            escape_prev = escape_new
            accepted += 1
            sc_h = max_scale if en == 0.0 else max(min_scale, min(safety * (1.0/en)**0.2, max_scale))
            h = np.sign(h) * max(h_min, min(abs(h) * sc_h, h_max))
        else:
            sc_h = max(min_scale, min(safety * (1.0/en)**0.25, 1.0))
            h = np.sign(h) * max(h_min, min(abs(h) * sc_h, h_max))

    return status, y


@njit(parallel=True, nogil=True, cache=False)
def _render_hitmap_oblate_nb(rhs, metric, omega,
                             y0_batch, lmbda_end, R_eq, o2, r_esc, rtol, atol):
    """Oblate-surface hit map. Same outputs as ``_render_hitmap_nb`` but the
    emission angle uses the FULL surface normal (r and theta components), which
    is tilted away from radial by the oblateness:

        F = r - R(theta),  normal covector (F_r, F_theta) = (1, -R'(theta)),
        R'(theta) = -2 R_eq o2 sin(theta) cos(theta).
    """
    n = y0_batch.shape[0]
    hit = np.zeros(n)
    theta = np.zeros(n)
    phi = np.zeros(n)
    cospsi = np.zeros(n)
    gfac = np.zeros(n)

    for idx in prange(n):
        status, y = _solve_photon_nb_oblate(
            rhs, y0_batch[idx], lmbda_end, R_eq, o2, r_esc, rtol, atol)

        if status == 1:
            g_tt, g_rr, g_thth, g_phph, g_tph = metric(y[:4])
            k_t = y[4]
            k_r = y[5]
            k_th = y[6]
            k_phi = y[7]

            E_loc = -k_t / (-g_tt) ** 0.5
            p_rhat = k_r / g_rr ** 0.5
            p_thhat = k_th / g_thth ** 0.5

            # Tilted surface normal in the local orthonormal frame.
            Rp = -2.0 * R_eq * o2 * msin(y[2]) * mcos(y[2])
            n_rhat = 1.0 / g_rr ** 0.5
            n_thhat = -Rp / g_thth ** 0.5
            Nn = (n_rhat * n_rhat + n_thhat * n_thhat) ** 0.5

            cp = (p_rhat * n_rhat + p_thhat * n_thhat) / (E_loc * Nn)

            Om = omega(y[1])
            gsh = ((-g_tt - 2.0 * g_tph * Om - g_phph * Om * Om) ** 0.5) \
                / (1.0 + k_phi * Om / k_t)

            hit[idx] = 1.0
            theta[idx] = y[2]
            phi[idx] = y[3]
            cospsi[idx] = cp
            gfac[idx] = gsh

    return hit, theta, phi, cospsi, gfac
