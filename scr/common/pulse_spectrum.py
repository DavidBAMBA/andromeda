"""
===============================================================================
Energy-resolved pulse profiles + instrument-response folding (Phase 3)
===============================================================================
Turns a PulsarImage hit map into a phase-AND-energy resolved signal, then folds
it through an instrument response to produce NICER-style counts.

Physics
-------
Every photon carries its own surface redshift g and emission angle mu = cos(psi),
computed once by the ray-tracing kernel and independent of rotational phase. For
a blackbody surface of colour temperature kT with a beaming law b(mu):

  emitted photon intensity    N_em(E)   ∝ b(mu) E^2 / (exp(E/kT) - 1)
  observed (E_obs = g E_em)   N_obs(E)  = g^2 b(mu) N_em(E/g)            (photons)
  observed energy intensity   I_obs(E)  = g^3 b(mu) I_em(E/g)            (energy)

Integrating the energy intensity over E recovers the g^4 bolometric transform
used by PulsarImage.pulse_profile, so the two are consistent.

Real NICER-precision modelling replaces the blackbody with a tabulated
atmosphere N_em(E, mu | T_eff, log g) (NSX/McPHAC) — passed via the ``atmosphere``
of the HotSpot / an energy-dependent hook — and folds the true NICER ARF/RMF
(HEASARC) with ``fold_response``. This module builds that pipeline; the only
external inputs it still needs for a real comparison are those tables.
===============================================================================
"""
import numpy as np


def _planck_photon(E_over_g, kT):
    """Photon-number Planck shape E^2 / (exp(E/kT) - 1) (per emitted energy)."""
    x = E_over_g / kT
    return E_over_g ** 2 / np.expm1(np.clip(x, 1e-8, 500.0))


def _planck_energy(E_over_g, kT):
    """Energy Planck shape E^3 / (exp(E/kT) - 1)."""
    x = E_over_g / kT
    return E_over_g ** 3 / np.expm1(np.clip(x, 1e-8, 500.0))


def phase_energy_map(pulsar, phases_deg, energies_keV, kT_keV, quantity="photon"):
    """
    Phase- and energy-resolved signal of a hot spot.

    Parameters
    ----------
    pulsar : PulsarImage
        Its hit map is computed on demand (compute_hitmap) if not present.
    phases_deg : array (P,)
    energies_keV : array (K,)   observed photon energies.
    kT_keV : float              surface colour temperature.
    quantity : {"photon", "energy"}
        Observed photon-number spectrum (NICER-like) or energy spectrum.

    Returns
    -------
    signal : ndarray (P, K)   flux at each (phase, observed-energy) bin [arb.].
    """
    pulsar._ensure_hitmap()
    hm = pulsar._hitmap
    E = np.asarray(energies_keV, dtype=float)
    phases_deg = np.atleast_1d(phases_deg)
    beam = pulsar.spot.emission
    planck = _planck_photon if quantity == "photon" else _planck_energy
    g_exp = 2.0 if quantity == "photon" else 3.0

    out = np.zeros((len(phases_deg), len(E)))
    hit = hm["hit"] > 0
    for i, ph in enumerate(phases_deg):
        sel = hit & pulsar.spot.in_spot(hm["theta"], hm["phi"], np.radians(ph))
        if not np.any(sel):
            continue
        g = hm["gfac"][sel]                      # (M,)
        mu = hm["cospsi"][sel]                   # (M,)
        w = (g ** g_exp) * beam(mu)              # (M,) per-photon weight
        Eg = E[None, :] / g[:, None]             # (M, K) emitted energy
        out[i, :] = (w[:, None] * planck(Eg, kT_keV)).sum(axis=0)
    return out


def fold_response(signal, energies_keV, rmf=None, arf=None):
    """
    Fold a phase-energy signal through an instrument response.

    signal : (P, K_energy)
    arf    : (K_energy,) effective area vs energy (multiplicative), or None.
    rmf    : (K_channel, K_energy) redistribution matrix, or None.

    Returns (P, K_channel) counts if rmf given, else the (arf-weighted) (P, K)
    signal. With rmf=arf=None this is the identity — a placeholder until the
    real NICER ARF/RMF (HEASARC) are supplied.
    """
    S = np.asarray(signal, dtype=float)
    if arf is not None:
        S = S * np.asarray(arf, dtype=float)[None, :]
    if rmf is not None:
        return S @ np.asarray(rmf, dtype=float).T
    return S


def pulsed_fraction(profile):
    """(max - min) / (max + min) of a 1-D pulse profile."""
    profile = np.asarray(profile, dtype=float)
    mx, mn = profile.max(), profile.min()
    return (mx - mn) / (mx + mn) if (mx + mn) > 0 else 0.0
