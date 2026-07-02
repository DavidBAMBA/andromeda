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


def harmonic_content(profile, n_harmonics=4):
    """Relative amplitude |c_k|/|c_0| of the first Fourier harmonics of a pulse
    profile sampled uniformly over one rotation (a common NICER shape metric)."""
    p = np.asarray(profile, dtype=float)
    c = np.fft.rfft(p)
    c0 = np.abs(c[0]) / len(p)
    return np.abs(c[1:n_harmonics + 1]) / len(p) / (c0 + 1e-12)


def load_response_ogip(rmf_path, arf_path=None):
    """
    Load an OGIP instrument response (NICER ARF/RMF from HEASARC) so it can be
    folded with ``fold_response``. Requires astropy.

    Returns
    -------
    energies : (K,)         mid-point of each incident-energy bin [keV].
    channels : (Nchan,)     channel index.
    rmf      : (Nchan, K)   redistribution matrix (probability per channel).
    arf      : (K,)         effective area per energy [cm^2] (1.0 if arf_path None).

    Real NICER files: nixtiaveonaxis*.arf and nixtiref*.rmf on HEASARC/CALDB.
    This routine only *parses* them; nothing here needs to change to run on the
    genuine response.
    """
    from astropy.io import fits    # optional dependency; only needed for real data

    with fits.open(rmf_path) as hdul:
        # MATRIX / SPECRESP MATRIX extension (compressed variable-length rows).
        ext = hdul["MATRIX"] if "MATRIX" in hdul else hdul["SPECRESP MATRIX"]
        ebounds = hdul["EBOUNDS"].data
        elo = ext.data["ENERG_LO"]
        ehi = ext.data["ENERG_HI"]
        energies = 0.5 * (elo + ehi)
        n_chan = len(ebounds)
        rmf = np.zeros((n_chan, len(energies)))
        for k, row in enumerate(ext.data):
            f_chan = np.atleast_1d(row["F_CHAN"])
            n_ch = np.atleast_1d(row["N_CHAN"])
            matrix = np.atleast_1d(row["MATRIX"])
            pos = 0
            for fc, nc in zip(f_chan, n_ch):
                rmf[fc:fc + nc, k] = matrix[pos:pos + nc]
                pos += nc
        channels = np.arange(n_chan)

    if arf_path is not None:
        with fits.open(arf_path) as hdul:
            arf = np.asarray(hdul["SPECRESP"].data["SPECRESP"], dtype=float)
    else:
        arf = np.ones_like(energies)
    return energies, channels, rmf, arf


def load_nicer_3c50(data_dir):
    """
    Load the real NICER 3C50 phase-folded data products for PSR J0437-4715
    (Choudhury et al. 2024 reproduction package, Zenodo 13766753), stored as
    X-PSI text files rather than OGIP FITS.

    Parameters
    ----------
    data_dir : path to ``J0437_prodcuts/3C50``.

    Returns
    -------
    dict with
        counts    : (Nchan, Nphase)   observed phase-folded counts,
        phases    : (Nphase,)         phase-bin centres in [0, 1),
        chan_e    : (Nchan,)          channel mid-point energy [keV],
        arf_e     : (Karf,)           ARF incident-energy mid-points [keV],
        arf_area  : (Karf,)           effective area [cm^2].
    Data channels run 30..299 -> 0.30-3.00 keV (NICER soft band).
    """
    import os

    d = os.path.join(data_dir, "")
    counts = np.loadtxt(d + "j0437_3c50_cl_evt_merged_phase_converted_to_counts.txt")
    n_chan, n_phase = counts.shape
    phases = (np.arange(n_phase) + 0.5) / n_phase

    # channel -> energy (skip the 3-line unit header); data covers channels 30..
    eb = np.loadtxt(d + "nicer-rmf6s-teamonly-array50_full_energy_bounds.txt",
                    skiprows=3)
    ch0 = int(round(eb[0, 0]))                       # first listed channel (0)
    lo_ch = 30                                       # NICER 3C50 data start channel
    emin = eb[:, 1]
    emax = eb[:, 2]
    chan_e = 0.5 * (emin + emax)[lo_ch - ch0: lo_ch - ch0 + n_chan]

    arf = np.loadtxt(d + "nicer-consim135p-teamonly-array50_arf.txt", skiprows=3)
    arf_e = 0.5 * (arf[:, 0] + arf[:, 1])
    arf_area = arf[:, 2]

    return dict(counts=counts, phases=phases, chan_e=chan_e,
                arf_e=arf_e, arf_area=arf_area)
