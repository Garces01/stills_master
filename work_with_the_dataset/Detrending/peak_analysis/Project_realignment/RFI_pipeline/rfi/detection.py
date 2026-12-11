"""
rfi.detection
=============
Step 3 - Statistical thresholding and spectral peak identification
(methodology Section 3).

Route M: time-mean significance of each component.  Route O: runs of
consecutive spectra above threshold, tested against the noise rate measured
on the negative tail (Poisson, family-wise false alarm).
"""

from __future__ import annotations

import numpy as np
from scipy import stats
from scipy.ndimage import median_filter

from .noise import _block_centre, _block_sigma, find_runs, waterfall_snr


# from unified_catalogue.py
def broad_z(r_broad: np.ndarray, block: int = 4096) -> np.ndarray:
    """
    Broad component in noise units for the per-spectrum test (Section 3.1): the
    time median of every channel (bandpass ripple, AsLS offset and persistent
    emission, which route M handles) is removed, then each spectrum is scaled
    per ``block`` channels (config: detection.broad_block).
    """
    d = r_broad - np.median(r_broad, axis=0, keepdims=True)
    z, _, _ = waterfall_snr(d, block)
    return z


# from unified_catalogue.py
def mean_significance_narrow(z_n: np.ndarray, block: int = 1024) -> np.ndarray:
    """Route M, narrow component (Section 3.2): time mean of z, recentred and scaled by its own noise per block."""
    m = np.nanmean(z_n, axis=0).astype(float)
    m = _block_centre(m, block)
    return m / _block_sigma(m, block)


# from unified_catalogue.py
def mean_significance_broad(r_broad: np.ndarray, cont_window: int = 2001,
                            block: int = 4096) -> tuple[np.ndarray, np.ndarray]:
    """
    Route M, broad component (Section 3.2): time mean of the broad component minus
    its ``cont_window``-channel running median, in its own noise units per ``block``.
    """
    m = r_broad.mean(axis=0).astype(float)
    q = m - median_filter(m, size=cont_window, mode='nearest')
    return q / _block_sigma(q, block), q


# from unified_catalogue.py
def _runs_at_least(hit: np.ndarray, m: int) -> tuple[np.ndarray, np.ndarray]:
    """Per channel: number of runs of >= m consecutive True spectra, and the mask of their spectra."""
    n_t = hit.shape[0]
    full = hit[:n_t - m + 1].copy()
    for k in range(1, m):
        full &= hit[k:n_t - m + 1 + k]
    prev = np.vstack([np.zeros((1, hit.shape[1]), bool), hit[:n_t - m]])
    n_runs = (full & ~prev).sum(axis=0)
    in_run = np.zeros_like(hit)
    for k in range(m):
        in_run[k:n_t - m + 1 + k] |= full
    return n_runs, in_run


# from unified_catalogue.py
def occupancy_test(z: np.ndarray, block: int, alpha_ch: float, z_hit: float = 5.0,
                   min_run: int = 2) -> dict:
    """
    Route O on one array of z (Section 3.3): runs of >= ``min_run`` spectra with
    z > ``z_hit``, against the rate of runs with z < -``z_hit`` in the same block
    (noise reference).  A channel is flagged when its number of runs is
    improbable under that Poisson rate at the per-channel level ``alpha_ch``.
    """
    n_t, n_f = z.shape
    n_pos, in_run = _runs_at_least(z > z_hit, min_run)
    n_neg, _ = _runs_at_least(z < -z_hit, min_run)
    lam_floor = (n_t - min_run + 1) * stats.norm.sf(z_hit) ** min_run
    lam = np.empty(n_f)
    m_crit = np.empty(n_f, int)
    for a in range(0, n_f, block):
        sl = slice(a, a + block)
        l0 = max(lam_floor, n_neg[sl].mean())
        m = 1
        while stats.poisson.sf(m - 1, l0) > alpha_ch:
            m += 1
        lam[sl], m_crit[sl] = l0, m
    return {'n_runs': n_pos, 'in_run': in_run, 'lambda0': lam, 'm_crit': m_crit, 'flag': n_pos >= m_crit}


# from unified_catalogue.py
def _merged_runs(flag: np.ndarray, gap: int = 3) -> list[tuple[int, int]]:
    """Runs of True channels; runs closer than ``gap`` channels are joined (config: detection.gap_merge)."""
    s, e = find_runs(flag)
    runs = []
    for a, b in zip(s, e):
        if runs and a - runs[-1][1] - 1 <= gap:
            runs[-1] = (runs[-1][0], int(b))
        else:
            runs.append((int(a), int(b)))
    return runs
