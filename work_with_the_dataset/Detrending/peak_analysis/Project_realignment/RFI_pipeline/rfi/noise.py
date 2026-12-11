"""
rfi.noise
=========
Robust noise statistics shared by every step: robust sigma (1.4826 MAD), runs of
True values, and spectra in units of their local noise (z = (r - mu) / sigma per block).
"""

from __future__ import annotations

import numpy as np



# from temporal_variability.py
def robust_sigma(x: np.ndarray, axis=None) -> np.ndarray:
    """Gaussian-equivalent standard deviation from the MAD (1.4826 x MAD)."""
    med = np.median(x, axis=axis, keepdims=True)
    return 1.4826 * np.median(np.abs(x - med), axis=axis)


# from temporal_variability.py
def find_runs(mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Start and end (inclusive) indices of consecutive True runs."""
    m = np.r_[False, np.asarray(mask, bool), False].astype(int)
    d = np.diff(m)
    return np.flatnonzero(d == 1), np.flatnonzero(d == -1) - 1


# from peak_power_timeseries.py
WATERFALL_BLOCK = 1024     # channels per block used to estimate the local noise of each spectrum


# from peak_power_timeseries.py
def waterfall_snr(residual: np.ndarray, block: int = WATERFALL_BLOCK) -> tuple[np.ndarray, np.ndarray]:
    """
    Detrended spectra in units of the local noise, centred on the noise level.

        z(t, f) = (r(t, f) - mu(t, b)) / sigma(t, b)

    mu(t, b) is the median and sigma(t, b) = 1.4826 x MAD the robust noise of
    spectrum t in channel block b.  The median must be removed: AsLS (p = 0.02)
    follows the lower envelope of the noise, so the residual noise is centred
    about +1.45 sigma above zero, not at zero.  Without centring a threshold
    z > 5 is only 3.55 sigma above the noise and noise alone fills about 1 % of
    every 46-channel bin.  sigma follows both the bandpass (noise grows with the
    system power) and the transit (noise up to x3).  Noise ~ N(0, 1), RFI >> 1.

    Returns z (n_t, n_f), sigma (n_t, n_blocks) and mu (n_t, n_blocks).
    """
    n_t, n_f = residual.shape
    nb = int(np.ceil(n_f / block))
    sigma = np.empty((n_t, nb), np.float32)
    mu = np.empty((n_t, nb), np.float32)
    for b in range(nb):
        blk = residual[:, b * block:(b + 1) * block].astype(float)
        mu[:, b] = np.median(blk, axis=1)
        sigma[:, b] = robust_sigma(blk, axis=1)
    sigma[~(sigma > 0)] = np.nan
    z = (residual - np.repeat(mu, block, axis=1)[:, :n_f]) / np.repeat(sigma, block, axis=1)[:, :n_f]
    return z.astype(np.float32), sigma, mu


# from peak_power_timeseries.py
def centre_waterfall(z: np.ndarray, block: int = WATERFALL_BLOCK) -> np.ndarray:
    """
    Centre a waterfall saved before the median was removed (z = r / sigma):
    subtracting the per-spectrum, per-block median of z gives exactly
    (r - mu) / sigma, so old files need no recomputation.
    """
    z = z.astype(np.float32)
    for b in range(int(np.ceil(z.shape[1] / block))):
        sl = slice(b * block, (b + 1) * block)
        z[:, sl] -= np.median(z[:, sl], axis=1, keepdims=True)
    return z


# from unified_catalogue.py
def _block_sigma(x: np.ndarray, block: int) -> np.ndarray:
    """Robust sigma of a 1-D profile (about its block median), per block, for every channel."""
    s = np.empty(len(x))
    for a in range(0, len(x), block):
        s[a:a + block] = robust_sigma(x[a:a + block])
    s[~(s > 0)] = np.nan
    return s


# from unified_catalogue.py
def _block_centre(x: np.ndarray, block: int) -> np.ndarray:
    out = np.empty(len(x))
    for a in range(0, len(x), block):
        out[a:a + block] = x[a:a + block] - np.nanmedian(x[a:a + block])
    return out
