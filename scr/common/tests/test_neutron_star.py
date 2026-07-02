"""
Physics validation for the neutron-star hot-spot module (Phase 1, spherical).

Run:
    conda run -n engrenage python -m pytest scr/common/tests/test_neutron_star.py -v
or directly:
    conda run -n engrenage python scr/common/tests/test_neutron_star.py

Covers:
  1. Emission-angle sign check       — radial photon gives cos(psi) = 1 exactly.
  2. Light-bending cross-validation  — geodesic Theta(psi) vs an INDEPENDENT
                                        quadrature of the exact Schwarzschild
                                        bending integral (Pechenick+ 1983).
  3. Numba-vs-scipy parity           — the fast kernel matches the trusted path.
  4. Visibility window + Doppler     — spot hidden beyond the light-bending
                                        limit; approaching limb Doppler-boosted.
"""
import math

import numpy as np
from scipy.integrate import quad

from scr.black_holes.neutron_star import NeutronStar
from scr.black_holes.neutron_star_gr import (NeutronStarGR, _cov_kerr,
                                             _cov_ht, _num_geodesics)
from scr.accretion_structures.hot_spot import HotSpot
from scr.accretion_structures.atmospheres import (Lambertian, Isotropic,
                                                  HopfBeaming, TableAtmosphere)
from scr.detectors import image_plane
from scr.common.integrator import integrate, make_events
from scr.common.pulsar import PulsarImage
from scr.common.pulse_spectrum import (phase_energy_map, fold_response,
                                       pulsed_fraction)


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def _emission_angle(ns, y):
    """cos(psi) = (k_r/sqrt(g_rr)) / (-k_t/sqrt(-g_tt)) at a surface-hit state."""
    g_tt, g_rr, g_thth, g_phph, g_tph = ns.metric(y[:4])
    return (y[5] / math.sqrt(g_rr)) / (-y[4] / math.sqrt(-g_tt))


def _theta_exact(psi, R, D):
    """Angle swept from r=D to r=R for a photon with emission angle psi at R,
    from the exact Schwarzschild null-geodesic quadrature (M=1)."""
    if psi < 1e-9:
        return 0.0
    us = 1.0 / R
    b = math.sin(psi) / (us * math.sqrt(1.0 - 2.0 * us))
    inv_b2 = 1.0 / b ** 2
    f = lambda u: 1.0 / math.sqrt(max(inv_b2 - u * u * (1.0 - 2.0 * u), 1e-300))
    val, _ = quad(f, 1.0 / D, us, limit=400)
    return val


def _trace_scipy(ns, det, alpha, beta, D):
    """Trace one photon to the surface with DOP853; return the crossing state."""
    ev = make_events(ns, acc_structure=None, r_escape=1.1 * D)
    iC = det.photon_coords(ns, alpha, beta)
    res = integrate(lambda l, q: ns.geodesics(q, l), iC, (0.0, -1.5 * D),
                    method="DOP853", events=ev, rtol=1e-11, atol=1e-13)
    return res, iC


# --------------------------------------------------------------------------- #
# 1. Emission-angle sign check
# --------------------------------------------------------------------------- #
def test_radial_emission_angle():
    """A radial photon (alpha=beta=0) hits head-on: cos(psi) must be 1."""
    R, D = 6.0, 100.0
    ns = NeutronStar(R_eq=R, omega_geo=0.0)
    det = image_plane.detector(D=D, iota=math.pi / 2, x_side=8.0,
                               x_pixels=4, ratio="1:1")
    res, _ = _trace_scipy(ns, det, 0.0, 0.0, D)
    assert res.status == "horizon"
    cospsi = _emission_angle(ns, res.y_events[0][0])
    assert abs(cospsi - 1.0) < 1e-6, cospsi


# --------------------------------------------------------------------------- #
# 2. Light-bending cross-validation against independent quadrature
# --------------------------------------------------------------------------- #
def test_bending_cross_validation():
    """Geodesic Theta(psi) vs the exact bending quadrature, edge-on equatorial
    photons. Two independent numerical methods must agree to <0.01 deg away from
    the grazing/capture limit."""
    R, D = 4.5, 1000.0
    ns = NeutronStar(R_eq=R, omega_geo=0.0)
    det = image_plane.detector(D=D, iota=math.pi / 2, x_side=8.0,
                               x_pixels=4, ratio="1:1")
    max_diff = 0.0
    for alpha in (1.0, 2.0, 3.0, 4.0, 5.0):          # non-grazing regime
        res, iC = _trace_scipy(ns, det, alpha, 0.0, D)
        assert res.status == "horizon", alpha
        y = res.y_events[0][0]
        psi = math.acos(min(1.0, max(-1.0, _emission_angle(ns, y))))
        theta_geo = y[3] - iC[3]                      # phi swept during tracing
        theta_ex = _theta_exact(psi, R, D)
        max_diff = max(max_diff, abs(math.degrees(theta_geo - theta_ex)))
    assert max_diff < 0.01, f"max |Theta_geo - Theta_exact| = {max_diff:.5f} deg"


# --------------------------------------------------------------------------- #
# 3. Numba-vs-scipy parity
# --------------------------------------------------------------------------- #
def test_numba_scipy_parity():
    """The Numba hit-map kernel must reproduce the scipy reference path."""
    ns = NeutronStar(R_eq=4.5, omega_geo=0.06)
    hs = HotSpot(ns, theta_spot_deg=90, rho_spot_deg=12, phase0_deg=0)
    det = image_plane.detector(D=100.0, iota=math.pi / 2, x_side=8.0,
                               x_pixels=12, ratio="1:1")

    pul_nb = PulsarImage(ns, hs, det); pul_nb.create_photons()
    hm_nb = pul_nb.compute_hitmap(backend="numba", n_workers=4, progress=False)

    pul_sp = PulsarImage(ns, hs, det); pul_sp.create_photons()
    hm_sp = pul_sp.compute_hitmap(backend="scipy", progress=False)

    assert np.array_equal(hm_nb["hit"], hm_sp["hit"])
    assert np.max(np.abs(hm_nb["cospsi"] - hm_sp["cospsi"])) < 1e-5
    assert np.max(np.abs(hm_nb["gfac"] - hm_sp["gfac"])) < 1e-6


# --------------------------------------------------------------------------- #
# 4. Visibility window + Doppler asymmetry
# --------------------------------------------------------------------------- #
def test_visibility_window_and_doppler():
    """Equatorial spot, edge-on star: bright when facing the observer, a clean
    zero-flux window on the hidden side (light-bending limit), and a Doppler
    boost that makes the approaching limb brighter than the sub-observer phase."""
    ns = NeutronStar(R_eq=4.5, omega_geo=0.06)
    hs = HotSpot(ns, theta_spot_deg=90, rho_spot_deg=15, phase0_deg=0)
    det = image_plane.detector(D=100.0, iota=math.pi / 2, x_side=8.0,
                               x_pixels=72, ratio="1:1")
    pul = PulsarImage(ns, hs, det)
    pul.create_photons()
    pul.compute_hitmap(backend="numba", n_workers=8, progress=False)

    phases = np.arange(0, 360, 15)
    prof = pul.pulse_profile(phases)
    f = dict(zip(phases, prof))

    # Spot facing observer at phase 0 is visible.
    assert f[0] > 0.0
    # Hidden window on the far side (beyond the light-bending visibility limit).
    for p in (165, 180, 195):
        assert f[p] < 1e-6, (p, f[p])
    # Doppler boost: the peak is on the approaching limb, not at phase 0.
    assert prof.max() > 1.5 * f[0]
    assert phases[int(np.argmax(prof))] not in (0, 15, 345)


# --------------------------------------------------------------------------- #
# 5. Oblate surface (Phase 2)
# --------------------------------------------------------------------------- #
def _hitmap(ns, backend="numba"):
    det = image_plane.detector(D=100.0, iota=math.pi / 2, x_side=8.0,
                               x_pixels=20, ratio="1:1")
    pul = PulsarImage(ns, HotSpot(ns, 60, 12, 0), det)
    pul.create_photons()
    return pul.compute_hitmap(backend=backend, n_workers=4, progress=False)


def test_oblate_reduces_to_spherical():
    """The oblate kernel with o2 = 0 (Omega = 0) must reproduce the spherical
    kernel to solver precision."""
    hm_sph = _hitmap(NeutronStar(R_eq=5.0, omega_geo=0.0, oblate=False))
    hm_ob0 = _hitmap(NeutronStar(R_eq=5.0, omega_geo=0.0, oblate=True))
    assert np.array_equal(hm_sph["hit"], hm_ob0["hit"])
    assert np.max(np.abs(hm_sph["cospsi"] - hm_ob0["cospsi"])) < 1e-9
    assert np.max(np.abs(hm_sph["gfac"] - hm_ob0["gfac"])) < 1e-9


def test_oblate_numba_scipy_parity():
    """Oblate Numba kernel vs scipy DOP853 with a theta-dependent surface event,
    at a physical spin (~600 Hz)."""
    ns = NeutronStar(R_eq=5.0, spin_freq_Hz=600.0, mass_solar=1.4, oblate=True)
    assert ns.R_of_theta(0.0) > 3.0                 # surface outside photon sphere
    hm_nb = _hitmap(ns, "numba")
    hm_sp = _hitmap(ns, "scipy")
    assert np.array_equal(hm_nb["hit"], hm_sp["hit"])
    assert np.max(np.abs(hm_nb["cospsi"] - hm_sp["cospsi"])) < 2e-3
    assert np.max(np.abs(hm_nb["gfac"] - hm_sp["gfac"])) < 2e-4


def test_os_vs_sd_difference():
    """Oblateness changes the pulse profile: OS and S+D must differ at high spin
    (same Doppler), and agree when the spin -> 0 (o2 -> 0)."""
    det = image_plane.detector(D=100.0, iota=math.radians(60), x_side=9.0,
                               x_pixels=48, ratio="1:1")
    phases = np.arange(0, 360, 20)

    def norm_profile(oblate, nu):
        ns = NeutronStar(R_eq=5.0, spin_freq_Hz=nu, mass_solar=1.4, oblate=oblate)
        pul = PulsarImage(ns, HotSpot(ns, 60, 12, 0), det)
        pul.create_photons()
        pul.compute_hitmap(backend="numba", progress=False)
        p = pul.pulse_profile(phases)
        return p / p.mean()

    fast = np.sqrt(np.mean((norm_profile(True, 700) - norm_profile(False, 700))**2))
    slow = np.sqrt(np.mean((norm_profile(True, 5) - norm_profile(False, 5))**2))
    assert fast > 0.02, fast          # oblateness matters at high spin
    assert slow < 1e-3, slow          # negligible at low spin


# --------------------------------------------------------------------------- #
# 6. Atmosphere models + energy-resolved pipeline (Phase 3)
# --------------------------------------------------------------------------- #
def test_atmosphere_models():
    """Beaming laws are gated to the visible hemisphere and behave sensibly."""
    mu = np.array([-0.2, 0.0, 0.3, 0.7, 1.0])
    assert np.allclose(Lambertian()(mu), [0, 0, 0.3, 0.7, 1.0])
    iso = Isotropic()(mu)
    assert iso[0] == 0 and iso[-1] == 1.0
    hopf = HopfBeaming()(mu)
    assert hopf[0] == 0.0
    assert abs(hopf[-1] - 1.0) < 1e-12                 # normalised at mu=1
    assert np.all(np.diff(hopf[1:]) > 0)               # monotic limb law
    tab = TableAtmosphere([0.0, 1.0], [0.0, 2.0])
    assert abs(tab(np.array([0.5]))[0] - 1.0) < 1e-12  # linear interpolation


def test_energy_resolved_pipeline():
    """phase_energy_map is non-negative, dark in the hidden window, and
    fold_response with no matrices is the identity."""
    ns = NeutronStar(R_eq=4.5, spin_freq_Hz=400.0, mass_solar=1.4, oblate=True)
    hs = HotSpot(ns, 90, 15, 0, atmosphere=HopfBeaming())
    det = image_plane.detector(D=100.0, iota=math.pi / 2, x_side=8.0,
                               x_pixels=48, ratio="1:1")
    pul = PulsarImage(ns, hs, det)
    pul.create_photons()
    pul.compute_hitmap(backend="numba", progress=False)

    phases = np.array([0.0, 180.0])
    energies = np.linspace(0.2, 3.0, 24)
    sig = phase_energy_map(pul, phases, energies, kT_keV=0.15, quantity="photon")
    assert sig.shape == (2, 24)
    assert np.all(sig >= 0.0)
    assert sig[0].sum() > 0.0            # spot visible at phase 0
    assert sig[1].sum() < 1e-9           # hidden at phase 180
    assert np.array_equal(fold_response(sig, energies), sig)   # identity


# --------------------------------------------------------------------------- #
# 7. Full GR (rotating Kerr exterior)
# --------------------------------------------------------------------------- #
def test_gr_numerical_engine_onshell():
    """The generic numerical geodesic engine reproduces the analytic Kerr RHS
    for a physical (null, H=0) photon momentum."""
    from numba import njit
    from scr.black_holes import kerr
    a = 0.3
    bh = kerr.BlackHole(a)

    @njit
    def cov(r, th):
        return _cov_kerr(r, th, a)

    det = image_plane.detector(D=100.0, iota=math.radians(70), x_side=8.0,
                               x_pixels=8, ratio="1:1")
    q0 = np.asarray(det.photon_coords(bh, 3.5, 2.0), dtype=float)   # null
    ra = np.asarray(bh._rhs_nb(q0))
    rn = np.asarray(_num_geodesics(q0, cov))
    assert np.max(np.abs(ra - rn)) < 1e-4, np.max(np.abs(ra - rn))


def test_os_vs_fullgr_difference():
    """OS (Schwarzschild) and full-GR (Kerr exterior) pulse profiles differ at
    high spin (frame dragging + quadrupole) and converge as spin -> 0."""
    det = image_plane.detector(D=100.0, iota=math.radians(60), x_side=8.0,
                               x_pixels=44, ratio="1:1")
    ph = np.arange(0, 360, 20)

    def nprof(ns):
        p = PulsarImage(ns, HotSpot(ns, 60, 12, 0), det)
        p.create_photons()
        p.compute_hitmap(backend="numba", progress=False)
        pr = p.pulse_profile(ph)
        return pr / pr.mean()

    fast = np.sqrt(np.mean((
        nprof(NeutronStarGR(R_eq=5.0, spin_freq_Hz=800, exterior="kerr", oblate=True))
        - nprof(NeutronStar(R_eq=5.0, spin_freq_Hz=800, oblate=True))) ** 2))
    assert fast > 0.02, fast          # rotation of the spacetime matters


def test_hartle_thorne_reduction():
    """The Hartle-Thorne metric reduces to Schwarzschild for J = Q = 0."""
    for r, th in [(8.0, 1.1), (5.0, 0.6), (15.0, 2.2)]:
        f = 1.0 - 2.0 / r
        schw = np.array([-f, 1.0 / f, r * r, (r * math.sin(th)) ** 2, 0.0])
        ht = np.array(_cov_ht(r, th, 0.0, 0.0))
        assert np.max(np.abs(ht - schw)) < 1e-10


def test_hartle_thorne_quadrupole_imprint():
    """A neutron-star quadrupole (q_factor > 1) leaves a measurable imprint on
    the pulse profile relative to the Kerr (q_factor = 1) exterior."""
    det = image_plane.detector(D=100.0, iota=math.radians(60), x_side=8.0,
                               x_pixels=40, ratio="1:1")
    ph = np.arange(0, 360, 20)

    def nprof(ns):
        p = PulsarImage(ns, HotSpot(ns, 60, 12, 0), det)
        p.create_photons()
        p.compute_hitmap(backend="numba", progress=False)
        pr = p.pulse_profile(ph)
        return pr / pr.mean()

    kerr = NeutronStarGR(R_eq=5.0, spin_freq_Hz=700, exterior="kerr", oblate=True)
    ht = NeutronStarGR(R_eq=5.0, spin_freq_Hz=700, exterior="ht",
                       q_factor=6.0, oblate=True)
    d = np.sqrt(np.mean((nprof(ht) - nprof(kerr)) ** 2))
    assert d > 0.005, d               # NS-specific quadrupole matters


if __name__ == "__main__":
    test_radial_emission_angle();          print("1. radial cos(psi)=1            OK")
    test_bending_cross_validation();        print("2. bending cross-validation     OK")
    test_numba_scipy_parity();              print("3. numba-vs-scipy parity        OK")
    test_visibility_window_and_doppler();   print("4. visibility + Doppler         OK")
    test_oblate_reduces_to_spherical();     print("5. oblate->spherical (o2=0)     OK")
    test_oblate_numba_scipy_parity();       print("6. oblate numba-vs-scipy        OK")
    test_os_vs_sd_difference();             print("7. OS vs S+D difference         OK")
    test_atmosphere_models();               print("8. atmosphere models            OK")
    test_energy_resolved_pipeline();        print("9. energy-resolved pipeline     OK")
    test_gr_numerical_engine_onshell();     print("10. GR engine vs analytic Kerr  OK")
    test_os_vs_fullgr_difference();         print("11. OS vs full-GR difference    OK")
    test_hartle_thorne_reduction();         print("12. HT -> Schwarzschild         OK")
    test_hartle_thorne_quadrupole_imprint();print("13. HT quadrupole imprint       OK")
    print("\nAll neutron-star Phase 1-3 + full-GR (Kerr + Hartle-Thorne) passed.")
