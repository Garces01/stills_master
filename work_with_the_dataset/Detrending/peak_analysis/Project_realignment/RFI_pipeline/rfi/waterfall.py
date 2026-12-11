"""
rfi.waterfall
=============
Detrended spectra of a scan in noise units (waterfall), saved for quick-look
figures and for checking the catalogue; not used for occupancy.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .config import Config

import numpy as np
import os
import pandas as pd

from .noise import WATERFALL_BLOCK, centre_waterfall, find_runs, waterfall_snr
from .services import channel_services
from .data import ScanData, background_level, load_scan
from .baseline import detrend_cube


# from peak_power_timeseries.py
def waterfall_path(wf_dir: str, scan: str) -> str:
    return os.path.join(wf_dir, f"waterfall_{scan.replace('/', '_')}.npz")


# from peak_power_timeseries.py
def save_waterfall(wf_dir: str, sd: ScanData, residual: np.ndarray, in_transit: np.ndarray) -> str:
    """Store z = (residual - local median) / local noise as float16 (about 80 MB per scan) with its axes."""
    os.makedirs(wf_dir, exist_ok=True)
    z, sigma, mu = waterfall_snr(residual)
    p = waterfall_path(wf_dir, sd.scan)
    np.savez(p, z=np.clip(np.nan_to_num(z, nan=0.0), -6e4, 6e4).astype(np.float16),
             sigma=sigma, mu=mu, centred=True, block=WATERFALL_BLOCK, freq_khz=sd.freq_khz, t_rel=sd.t_rel,
             timestamp=sd.timestamp, row_index=sd.row_index, in_transit=np.asarray(in_transit, bool))
    return p


# from peak_power_timeseries.py
def load_waterfall(path: str, scan: str, cfg: Config, wf_dir: str,
                   recompute: bool = False) -> dict:
    """
    Detrended waterfall of one scan: reloaded from ``wf_dir`` if it was saved,
    else the scan is loaded and every spectrum detrended with the same AsLS
    background as the time-series analysis (about 1-3 min per scan).
    """
    p = waterfall_path(wf_dir, scan)
    if recompute or not os.path.exists(p):
        sd = load_scan(path, scan, row_start=cfg.row_start, chan_start=cfg.chan_start,
                          chan_stop=cfg.chan_stop, nominal_cadence_s=cfg.nominal_cadence_s)
        bg = background_level(sd, cfg.transit_threshold)
        baseline = detrend_cube(sd.spectrum, sd.freq_khz, cfg.baseline_method, cfg.n_jobs,
                                   **cfg.baseline_kwargs)
        residual = sd.spectrum - baseline
        del baseline
        save_waterfall(wf_dir, sd, residual, bg['in_transit'].to_numpy())
        del residual, sd
    with np.load(p) as f:
        wf = {k: f[k] for k in f.files}
    if not bool(wf.get('centred', False)):              # file saved before the median was removed
        wf['z'] = centre_waterfall(wf['z'], int(wf.get('block', WATERFALL_BLOCK)))
        wf['centred'] = np.True_
    wf['scan'] = scan.replace('/', '_')
    return wf


# from peak_power_timeseries.py
def pool_waterfall(z: np.ndarray, freq_khz: np.ndarray, f_range_mhz=None, max_bins: int = 1400,
                   stat: str = 'max') -> tuple[np.ndarray, np.ndarray, int]:
    """
    Reduce the frequency axis to at most ``max_bins`` bins of k adjacent channels.

    stat='max' keeps narrow RFI visible (a 1-channel line still fills its bin);
    stat='mean' gives the average excess, which hides narrow lines in wide bins.
    Returns the pooled array, the bin edges [MHz] and k.
    """
    f = freq_khz / 1e3
    sel = np.ones(len(f), bool) if f_range_mhz is None else (f >= f_range_mhz[0]) & (f <= f_range_mhz[1])
    idx = np.flatnonzero(sel)
    if idx.size == 0:
        raise ValueError(f'no channel in {f_range_mhz} MHz')
    k = max(1, int(np.ceil(idx.size / max_bins)))
    n = (idx.size // k) * k
    idx = idx[:n]
    zz = z[:, idx].astype(np.float32).reshape(z.shape[0], n // k, k)
    zp = zz.max(axis=2) if stat == 'max' else zz.mean(axis=2)
    df = np.median(np.diff(f))
    edges = np.append(f[idx[::k]] - df / 2, f[idx[-1]] + df / 2)
    return zp, edges, k


# from peak_power_timeseries.py
def waterfall_features(wf: dict, f_range_mhz=None, max_bins: int = 1400, stat: str = 'max',
                       z_thresh: float = 5.0, min_pct: float = 5.0) -> pd.DataFrame:
    """
    Frequency ranges with RFI read from the waterfall, and how long they are occupied.

    Adjacent frequency bins occupied (z > z_thresh) in at least ``min_pct`` % of
    the spectra are merged into one range.  For each range a spectrum is
    occupied if any of its bins exceeds z_thresh; then:
      pct_time        % of spectra occupied
      n_runs          number of separate occupied runs
      longest_run_s   longest continuous occupied run [s]  (run length x cadence)
      median_run_s    median run duration [s]
      max_z           strongest bin in the range [noise sigma]
    """
    zp, edges, k = pool_waterfall(wf['z'], wf['freq_khz'], f_range_mhz, max_bins, stat)
    on = zp > z_thresh
    pct = 100 * on.mean(axis=0)
    dt = float(np.median(np.diff(wf['t_rel'])))
    rows = []
    for a, b in zip(*find_runs(pct >= min_pct)):
        x = on[:, a:b + 1].any(axis=1)
        r0, r1 = find_runs(x)
        dur = (r1 - r0 + 1) * dt
        f_lo, f_hi = edges[a], edges[b + 1]
        rows.append({'scan': wf['scan'], 'f_lo_MHz': f_lo, 'f_hi_MHz': f_hi, 'width_MHz': f_hi - f_lo,
                     'service': channel_services(np.array([0.5 * (f_lo + f_hi) * 1e3]))[0],
                     'pct_time': 100 * x.mean(), 'n_runs': len(r0),
                     'longest_run_s': dur.max() if len(dur) else 0.0,
                     'median_run_s': float(np.median(dur)) if len(dur) else 0.0,
                     'max_z': float(zp[:, a:b + 1].max())})
    return pd.DataFrame(rows)
