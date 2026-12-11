"""
rfi.baseline
============
Step 2 - Spectral baseline estimation and detrending (methodology Section 2).

AsLS baseline of every spectrum (no time averaging), residual = spectrum -
baseline, split of the residual into broad and narrow components, and the
noise ratio that flags the band roll-off.
"""

from __future__ import annotations

from functools import partial
import multiprocessing as mp
import numpy as np
from concurrent.futures import ProcessPoolExecutor
from scipy.ndimage import median_filter


from .noise import waterfall_snr


# from temporal_variability.py
def fit_baseline(y: np.ndarray, freq: np.ndarray, method: str = 'asls', **kwargs) -> np.ndarray:
    """
    Background of one spectrum with a ``pybaselines`` algorithm, in linear power.

    ``method`` is any ``pybaselines.Baseline`` method name ('asls', 'arpls',
    'aspls', 'iarpls', 'airpls', 'snip', ...); ``kwargs`` are passed through.
    """
    from pybaselines import Baseline
    y = np.asarray(y, dtype=float)
    fitter = Baseline(x_data=np.asarray(freq, dtype=float))
    if not hasattr(fitter, method):
        raise ValueError(f"pybaselines has no method '{method}'.")
    baseline, _ = getattr(fitter, method)(y, **kwargs)
    return np.asarray(baseline, dtype=float)


# from temporal_variability.py
def _baseline_chunk(args):
    rows, freq, method, kwargs = args
    return np.vstack([fit_baseline(r, freq, method, **kwargs) for r in rows]).astype(np.float32)


# from temporal_variability.py
def detrend_cube(data: np.ndarray, freq: np.ndarray, method: str = 'asls',
                 n_jobs: int = 12, **kwargs) -> np.ndarray:
    """
    Fit the background of every spectrum independently (no time averaging).

    Returns the baseline cube (float32, same shape as ``data``); the residual
    is ``data - baseline``.
    """
    data = np.asarray(data)
    n_jobs = max(1, min(n_jobs, len(data)))
    chunks = np.array_split(np.arange(len(data)), n_jobs * 4)
    tasks = [(data[c].astype(float), freq, method, kwargs) for c in chunks if len(c)]
    if n_jobs == 1:
        parts = [_baseline_chunk(t) for t in tasks]
    else:
        with ProcessPoolExecutor(n_jobs, mp_context=mp.get_context('fork')) as ex:
            parts = list(ex.map(_baseline_chunk, tasks))
    return np.vstack(parts)


# from unified_catalogue.py
def _medfilt_rows(x: np.ndarray, size: int) -> np.ndarray:
    return median_filter(x, size=(1, size), mode='nearest')


# from unified_catalogue.py
def split_scales(residual: np.ndarray, n_jobs: int = 12,
                 scale_channels: int = 61) -> tuple[np.ndarray, np.ndarray]:
    """
    Narrow / broad decomposition (methodology Section 2.3).

    r_broad = running median of every spectrum over ``scale_channels`` channels
    (config: baseline.scale_channels); r_narrow = r - r_broad.
    """
    r = residual.astype(np.float32)
    chunks = np.array_split(r, max(1, n_jobs * 2), axis=0)
    with ProcessPoolExecutor(n_jobs, mp_context=mp.get_context('fork')) as ex:
        rb = np.vstack(list(ex.map(partial(_medfilt_rows, size=scale_channels), chunks)))
    return r - rb, rb


def noise_ratio(residual: np.ndarray, block: int = 1024) -> np.ndarray:
    """
    System noise of every channel relative to the band (methodology Section 2.4):
    median over time of the per-spectrum noise of its block, divided by the
    median over the whole band.  Values < config low_noise_ratio flag the
    band roll-off (low reliability).
    """
    _, sig, _ = waterfall_snr(residual, block)
    nr_blk = np.nanmedian(sig, axis=0) / np.nanmedian(sig)
    return np.repeat(nr_blk, block)[:residual.shape[1]]
