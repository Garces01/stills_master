"""
temporal_variability.py
=======================
Temporal and spectral variability of catalogued RFI features in SKAMPI
time-frequency data, measured at the native spectrometer cadence.

This module extends ``rfi_pipeline.py``; it does not replace it.  The ITU-R
bandwidth functions (``_compute_b99``, ``_compute_xdb``,
``_compute_moment_metrics``) and the two-level peak detector
(``detect_peaks``: high = MAD + 3 std, then low = MAD + 5 std on the channels
left after masking the high-level features) are imported and reused.

Sections (mirroring the analysis notebook)
------------------------------------------
1. Data preparation        load_scan, check_integrity, background_level
2. Background & series     fit_baseline, detrend_cube, baseline_injection_test,
                           match_features_across_scans, extract_feature_timeseries,
                           legacy_levels_cube
3. Temporal behaviour      clean_detections, detect_events, temporal_metrics,
                           classify_temporal
4. Periodicity             periodicity_analysis (periodogram / Lomb-Scargle,
                           ACF, AR(1) and two-state Markov null models)
5. Spectral variability    spectral_metrics_row, spectral_timeseries,
                           spectral_noise_mc, spectral_variability
6. Group comparison        feature_level_table, group_tests
7. Time-bin sensitivity    timebin_sensitivity
8. Validation              b99_validation, inject_signals

Units: frequency in kHz (as in rfi_pipeline), time in seconds, power in the
linear spectrometer units ("counts").  Integrated power is counts x kHz.
"""

from __future__ import annotations

import os
# One BLAS thread per process: the banded AsLS solves are ~10x faster this way
# and the spectra are parallelised over processes instead.  Only effective if
# this module (or these variables) come before the first numpy import.
for _var in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_var, '1')

import json
import warnings
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass, field
import multiprocessing as mp

import numpy as np
import pandas as pd
from scipy import signal, stats
from scipy.ndimage import binary_dilation, maximum_filter1d
from scipy.special import erf

from rfi_pipeline import (_compute_b99, _compute_moment_metrics, _compute_xdb,
                          detect_peaks)

NATIVE_CADENCE_S = 0.153
HALF_POWER_DB = 10 * np.log10(2)          # 3.0103 dB: FWHM on linear power
SCAN_TYPES = {'000': 'Azimuth-Scan', '001': 'Elevation-Scan'}
POLARIZATIONS = {'P0': 'Horizontal', 'P1': 'Vertical'}


# ─────────────────────────────────────────────────────────────────────────────
# 0. Reproducible settings
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class AnalysisConfig:
    """Every tunable parameter of the analysis, saved alongside the results."""
    # data selection (same slicing as peak_analyses_t6 / peak_analysis_by_services)
    row_start: int = 30
    chan_start: int = 1600
    chan_stop: int = -60
    nominal_cadence_s: float = NATIVE_CADENCE_S
    gap_factor: float = 1.5               # dt > gap_factor * median(dt) is a gap
    transit_threshold: float = 0.05       # broadband level > (1 + x) * off-source
    # background
    baseline_method: str = 'asls'
    # lam = 1e8 (not the 1e7 of the spectral catalogue): chosen in Section 2 by
    # flux-injection recovery and blank-window false-alarm calibration
    baseline_kwargs: dict = field(default_factory=lambda: {'lam': 1e8, 'p': 0.02})
    n_jobs: int = 12
    # noise and detection
    exclusion_pad: int = 20               # channels padded around catalogue features
    noise_guard: int = 10                 # channels between feature edge and noise flank
    noise_flank: int = 300                # noise channels per side
    alpha: float = 1e-3                   # false-alarm probability per spectrum per feature
    legacy_sigma: dict = field(default_factory=lambda: {'high': 3.0, 'low': 5.0})
    legacy_prominence: float = 0.5
    legacy_distance: int = 80
    legacy_edge_threshold: float = 0.05
    # events
    min_on_s: float = 0.30                # shortest accepted event (2 samples)
    max_gap_s: float = 0.16               # OFF gaps up to 1 sample are bridged
    continuous_occupancy: float = 0.90
    continuous_max_off_s: float = 1.0
    # periodicity
    min_cycles: float = 3.0
    min_samples_per_cycle: float = 4.0
    n_sim: int = 1000
    fap_threshold: float = 0.01
    period_tolerance: float = 0.15
    seed: int = 20231103
    # spectral metrics
    snr_floor: float = 3.0                # x-dB level must sit >= snr_floor * sigma
    n_noise_mc: int = 200

    def to_json(self, path: str) -> None:
        with open(path, 'w') as fh:
            json.dump(asdict(self), fh, indent=2)


# ─────────────────────────────────────────────────────────────────────────────
# 1. Data preparation
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class ScanData:
    """One scan of one observation, at native time and frequency resolution."""
    observation: str
    scan: str                      # HDF5 group, e.g. 'scan/000/P1_ND0'
    spectrum: np.ndarray           # (n_time, n_freq) float32, linear power
    freq_khz: np.ndarray           # (n_freq,)
    timestamp: np.ndarray          # (n_time,) Unix seconds (UTC)
    integration_time: np.ndarray   # (n_time,) seconds
    azimuth: np.ndarray
    elevation: np.ndarray
    saturated_samples: np.ndarray
    channel_mask: np.ndarray       # (n_freq,) static instrument mask from the file
    row_index: np.ndarray          # row of each spectrum in the original file
    meta: dict

    @property
    def name(self) -> str:
        return self.scan.replace('/', '_')

    @property
    def label(self) -> str:
        scan_id, pol_nd = self.scan.split('/')[1:]
        return f"{SCAN_TYPES.get(scan_id, scan_id)} | {POLARIZATIONS.get(pol_nd[:2], pol_nd)} pol."

    @property
    def t_rel(self) -> np.ndarray:
        return self.timestamp - self.timestamp[0]

    @property
    def cadence(self) -> float:
        return float(np.median(np.diff(self.timestamp)))

    @property
    def channel_width_khz(self) -> float:
        return float(np.median(np.diff(self.freq_khz)))


def load_scan(path: str, scan: str, row_start: int = 30, chan_start: int = 1600,
              chan_stop: int = -60, nominal_cadence_s: float = NATIVE_CADENCE_S) -> ScanData:
    """
    Read one scan from a SKAMPI EDD HDF5 file without any averaging.

    The first ``row_start`` spectra (antenna settling) and the band edges are
    dropped exactly as in the existing notebooks.  If the file has no usable
    timestamps they are rebuilt from ``nominal_cadence_s``.
    """
    import h5py
    with h5py.File(path, 'r') as f:
        if scan not in f:
            raise KeyError(f"{scan} not found in {path}")
        g = f[scan]
        n_rows = g['spectrum'].shape[0]
        rows = slice(row_start, None)
        chans = slice(chan_start, chan_stop)
        spectrum = g['spectrum'][rows, chans].astype(np.float32)
        freq_khz = g['frequency'][chans] / 1e3
        if 'timestamp' in g:
            timestamp = np.asarray(g['timestamp'][rows]).reshape(len(spectrum), -1)[:, 0].astype(float)
        else:
            timestamp = np.full(len(spectrum), np.nan)
        if not np.all(np.isfinite(timestamp)):
            warnings.warn(f"{scan}: timestamps missing; rebuilt from {nominal_cadence_s} s cadence.")
            timestamp = np.arange(len(spectrum)) * nominal_cadence_s

        def read(name, default=np.nan):
            if name not in g:
                return np.full(len(spectrum), default)
            return np.asarray(g[name][rows]).reshape(len(spectrum), -1)[:, 0].astype(float)

        integration_time = read('integration_time')
        azimuth, elevation = read('azimuth'), read('elevation')
        saturated = read('saturated_samples', 0)
        meta = {k: (v.tolist() if isinstance(v, np.ndarray) else
                    v.item() if isinstance(v, np.generic) else v)
                for k, v in f.attrs.items()}
        meta.update({f"scan_{k}": (v.tolist() if isinstance(v, np.ndarray) else
                                   v.item() if isinstance(v, np.generic) else v)
                     for k, v in f[scan.rsplit('/', 1)[0]].attrs.items()})
        mask = g['mask'][row_start, chans].astype(bool) if 'mask' in g else np.zeros(len(freq_khz), bool)
        if 'mask' in g and not np.array_equal(g['mask'][row_start, chans], g['mask'][n_rows - 1, chans]):
            warnings.warn(f"{scan}: the instrument mask changes with time; only the first row is kept.")

    return ScanData(
        observation=os.path.basename(path).split('.')[0], scan=scan,
        spectrum=spectrum, freq_khz=freq_khz, timestamp=timestamp,
        integration_time=integration_time, azimuth=azimuth,
        elevation=elevation, saturated_samples=saturated,
        channel_mask=mask, row_index=np.arange(row_start, n_rows), meta=meta)


def check_integrity(sd: ScanData, nominal_cadence_s: float = NATIVE_CADENCE_S,
                    gap_factor: float = 1.5) -> tuple[dict, pd.DataFrame]:
    """
    Data-integrity checks on one scan.

    Returns a summary dict and a per-spectrum quality table (``valid`` is False
    for spectra containing NaN, inf or non-positive power).
    """
    s = sd.spectrum
    n_t, n_f = s.shape
    finite = np.isfinite(s)
    nonpos = finite & (s <= 0)
    bad_row = (~finite).any(axis=1) | nonpos.any(axis=1)
    dt = np.diff(sd.timestamp)
    med_dt = float(np.median(dt))
    gaps = np.flatnonzero(dt > gap_factor * med_dt)
    missing = int(np.sum(np.round(dt[gaps] / med_dt) - 1)) if len(gaps) else 0
    df = np.diff(sd.freq_khz)

    summary = {
        'scan': sd.name,
        'n_time': n_t, 'n_freq': n_f,
        'shape_consistent': (len(sd.freq_khz) == n_f and len(sd.timestamp) == n_t),
        'n_nan': int(np.isnan(s).sum()), 'n_inf': int(np.isinf(s).sum()),
        'n_nonpositive': int(nonpos.sum()), 'n_invalid_spectra': int(bad_row.sum()),
        'time_monotonic': bool(np.all(dt > 0)),
        'n_duplicate_timestamps': int(np.sum(dt == 0)),
        'cadence_median_s': med_dt, 'cadence_min_s': float(dt.min()), 'cadence_max_s': float(dt.max()),
        'cadence_rel_spread': float((dt.max() - dt.min()) / med_dt),
        'cadence_vs_nominal': med_dt / nominal_cadence_s,
        'n_gaps': int(len(gaps)), 'n_missing_spectra': missing,
        'duration_s': float(sd.timestamp[-1] - sd.timestamp[0]),
        'integration_time_median_s': float(np.nanmedian(sd.integration_time)),
        'integration_time_min_s': float(np.nanmin(sd.integration_time)),
        'integration_time_max_s': float(np.nanmax(sd.integration_time)),
        'integration_over_cadence': float(np.nanmedian(sd.integration_time) / med_dt),
        'channel_width_khz': float(np.median(df)),
        'freq_axis_uniform': bool(np.allclose(df, np.median(df), rtol=1e-6)),
        'freq_min_khz': float(sd.freq_khz[0]), 'freq_max_khz': float(sd.freq_khz[-1]),
        'masked_channel_fraction': float(sd.channel_mask.mean()),
        'spectra_with_saturation': int(np.sum(sd.saturated_samples > 0)),
        'start_utc': pd.to_datetime(sd.timestamp[0], unit='s', utc=True).isoformat(),
    }
    quality = pd.DataFrame({
        'row_index': sd.row_index, 'timestamp': sd.timestamp, 't_rel': sd.t_rel,
        'dt_prev': np.r_[np.nan, dt], 'integration_time': sd.integration_time,
        'saturated_samples': sd.saturated_samples, 'azimuth': sd.azimuth,
        'elevation': sd.elevation, 'valid': ~bad_row,
    })
    return summary, quality


def background_level(sd: ScanData, threshold: float = 0.05) -> pd.DataFrame:
    """
    Broadband level of every spectrum and a continuum-transit flag.

    The per-spectrum median over all channels tracks the system power.  The
    off-source reference is the median of the lowest 20 % of these levels;
    spectra above (1 + threshold) x reference are flagged ``in_transit``.
    Radiometer noise scales with system power, so these spectra are noisier.
    """
    level = np.median(sd.spectrum, axis=1).astype(float)
    ref = np.median(np.sort(level)[: max(1, len(level) // 5)])
    ratio = level / ref
    return pd.DataFrame({'broadband_level': level, 'level_ratio': ratio,
                         'in_transit': ratio > 1 + threshold})


def robust_sigma(x: np.ndarray, axis=None) -> np.ndarray:
    """Gaussian-equivalent standard deviation from the MAD (1.4826 x MAD)."""
    med = np.median(x, axis=axis, keepdims=True)
    return 1.4826 * np.median(np.abs(x - med), axis=axis)


# ─────────────────────────────────────────────────────────────────────────────
# 2. Background estimation and feature time series
# ─────────────────────────────────────────────────────────────────────────────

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


def _baseline_chunk(args):
    rows, freq, method, kwargs = args
    return np.vstack([fit_baseline(r, freq, method, **kwargs) for r in rows]).astype(np.float32)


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


def gaussian_channel_profile(freq: np.ndarray, centre: float, fwhm: float) -> np.ndarray:
    """Gaussian line integrated over each channel (peak-normalised to 1)."""
    sigma = fwhm / (2 * np.sqrt(2 * np.log(2)))
    dch = float(np.median(np.diff(freq)))
    lo, hi = freq - dch / 2, freq + dch / 2
    prof = 0.5 * (erf((hi - centre) / (np.sqrt(2) * sigma)) - erf((lo - centre) / (np.sqrt(2) * sigma)))
    return prof / prof.max()


def baseline_injection_test(spectrum: np.ndarray, freq: np.ndarray, configs: list[dict],
                            centres_khz: list[float], fwhm_khz: list[float],
                            amplitude: float, clean_mask: np.ndarray,
                            smooth_channels: int = 64) -> pd.DataFrame:
    """
    How much of an injected feature each baseline configuration absorbs.

    A Gaussian of known FWHM and amplitude (linear counts) is added to a real
    spectrum at each centre.  The background is fitted with and without the
    injection; the difference of the two residuals is the recovered feature:

        flux_recovery = sum(r_inj - r_ref) / sum(injected)

    so noise and pre-existing structure cancel.  Each configuration is also
    scored on the un-injected spectrum over ``clean_mask`` channels:

        offset_sigma : median residual / sigma  (AsLS sits below the noise mean)
        misfit_index : robust std of the residual smoothed over
                       ``smooth_channels`` channels divided by the white-noise
                       expectation sigma / sqrt(smooth_channels); ~1 means no
                       structure left by the baseline, >1 means under-fitting.

    ``configs`` items are dicts with key 'method' plus pybaselines kwargs.
    """
    y = np.asarray(spectrum, dtype=float)
    rows = []
    for cfg in configs:
        kw = {k: v for k, v in cfg.items() if k != 'method'}
        method = cfg['method']
        b_ref = fit_baseline(y, freq, method, **kw)
        r_ref = y - b_ref
        rc = r_ref[clean_mask]
        sig = robust_sigma(rc)
        smooth = np.convolve(r_ref, np.ones(smooth_channels) / smooth_channels, mode='same')[clean_mask]
        base = {'method': method, **{k: v for k, v in kw.items()},
                'offset_sigma': float(np.median(rc) / sig),
                'misfit_index': float(robust_sigma(smooth) / (sig / np.sqrt(smooth_channels))),
                'frac_below_baseline': float(np.mean(rc < 0))}
        for w in fwhm_khz:
            inj = np.zeros_like(y)
            for c in centres_khz:
                inj += amplitude * gaussian_channel_profile(freq, c, w)
            r_inj = (y + inj) - fit_baseline(y + inj, freq, method, **kw)
            diff = r_inj - r_ref
            for c in centres_khz:
                sel = np.abs(freq - c) <= 3 * w
                rows.append({**base, 'fwhm_khz': w, 'centre_khz': c,
                             'flux_recovery': float(diff[sel].sum() / inj[sel].sum()),
                             'peak_recovery': float(diff[sel].max() / amplitude)})
    return pd.DataFrame(rows)


def baseline_stability(baseline: np.ndarray, residual: np.ndarray,
                       clean_mask: np.ndarray) -> pd.DataFrame:
    """
    Consecutive-spectrum stability of the fitted background.

    ``frac_change`` is the median over clean channels of |b_t - b_(t-1)| / b_t;
    ``noise_frac`` is the per-channel radiometer noise sigma_t / b_t.  A stable
    background changes far less between spectra than the per-channel noise.
    """
    b = baseline[:, clean_mask].astype(float)
    r = residual[:, clean_mask].astype(float)
    frac = np.r_[np.nan, np.median(np.abs(np.diff(b, axis=0)) / b[1:], axis=1)]
    noise = robust_sigma(r, axis=1) / np.median(b, axis=1)
    return pd.DataFrame({'frac_change': frac, 'noise_frac': noise,
                         'offset_sigma': np.median(r, axis=1) / robust_sigma(r, axis=1)})


def match_features_across_scans(catalogue: pd.DataFrame, min_overlap: float = 0.5) -> pd.DataFrame:
    """
    Give catalogue features that are the same emission in different scans a
    common ``feature_id``.

    Two entries from different scans are linked when one peak lies inside the
    other's channel range, or their ranges overlap by >= ``min_overlap`` of the
    shorter range.  Linked entries are merged with union-find.  This avoids the
    running-median frequency tolerance, which splits broad flat-topped
    carriers whose strongest channel moves between scans.
    """
    cat = catalogue.reset_index(drop=True).copy()
    parent = list(range(len(cat)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    s, e, pk = cat['start_index'].values, cat['end_index'].values, cat['peak_index'].values
    for i in range(len(cat)):
        for j in range(i + 1, len(cat)):
            if cat.at[i, 'scan'] == cat.at[j, 'scan']:
                continue
            inter = min(e[i], e[j]) - max(s[i], s[j]) + 1
            short = min(e[i] - s[i], e[j] - s[j]) + 1
            if (s[j] <= pk[i] <= e[j]) or (s[i] <= pk[j] <= e[i]) or (inter > 0 and inter / short >= min_overlap):
                parent[find(i)] = find(j)
    roots = np.array([find(i) for i in range(len(cat))])
    ref = pd.Series(cat['f_peak'].values).groupby(roots).median()
    order = {r: k for k, r in enumerate(ref.sort_values().index)}
    cat['feature_id'] = [f"F{order[r]:02d}_{ref[r] / 1e3:.2f}MHz" for r in roots]
    cat['f_ref_khz'] = [ref[r] for r in roots]
    cat['feature_key'] = cat['scan'] + ':' + cat['peak_index'].astype(str)
    dup = cat.groupby(['feature_id', 'scan']).size()
    if (dup > 1).any():
        warnings.warn(f"Features merged twice in one scan: {dup[dup > 1].index.tolist()}")
    return cat


def build_exclusion_mask(n_chan: int, catalogue: pd.DataFrame, pad: int = 20,
                         mean_residual_frac: np.ndarray | None = None,
                         n_sigma: float = 5.0) -> np.ndarray:
    """
    Channels that must not be used as noise reference.

    All catalogue feature ranges (every scan) padded by ``pad`` channels, plus
    channels whose time-mean fractional residual exceeds ``n_sigma`` robust
    sigmas (uncatalogued weak RFI), dilated by 5 channels.
    """
    excl = np.zeros(n_chan, bool)
    for a, b in zip(catalogue['start_index'], catalogue['end_index']):
        excl[max(0, a - pad): min(n_chan, b + pad + 1)] = True
    if mean_residual_frac is not None:
        m = np.asarray(mean_residual_frac)
        hot = m > np.median(m) + n_sigma * robust_sigma(m)
        excl |= binary_dilation(hot, iterations=5)
    return excl


def _flank_channels(start: int, end: int, exclude: np.ndarray, guard: int,
                    width: int) -> tuple[np.ndarray, np.ndarray]:
    """The ``width`` nearest usable channels on the left and on the right of a feature."""
    n = len(exclude)
    left, right = [], []
    i = start - guard - 1
    while i >= 0 and len(left) < width:
        if not exclude[i]:
            left.append(i)
        i -= 1
    i = end + guard + 1
    while i < n and len(right) < width:
        if not exclude[i]:
            right.append(i)
        i += 1
    return np.array(sorted(left), dtype=int), np.array(right, dtype=int)


def local_continuum(residual: np.ndarray, start: int, end: int, exclude: np.ndarray,
                    guard: int = 10, flank: int = 300, min_side: int = 30) -> dict:
    """
    Local continuum under a feature, per spectrum (standard line-free-channel
    baseline of radio spectroscopy, applied to the AsLS residual).

    The medians of the left and right flanks, placed at the median channel of
    each flank, define a straight line that is subtracted across the feature.
    This removes (i) the AsLS offset, which sits ~1 sigma below the noise mean
    and scales with the local bandpass power, and (ii) residual bandpass ripple
    on scales longer than the feature.  With one usable flank the level is
    constant.  sigma_t is the robust sigma of the flank channels about the line.

    Returns 'level' (n_t,) at the feature centre, 'slope' (n_t,) per channel,
    'centre' (channel), 'sigma' (n_t,) and the number of flank channels.
    """
    left, right = _flank_channels(start, end, exclude, guard, flank)
    sides = [s for s in (left, right) if len(s) >= min_side]
    if not sides:
        raise ValueError(f"No usable noise flanks around channels {start}-{end}.")
    centre = 0.5 * (start + end)
    meds = [np.median(residual[:, s].astype(float), axis=1) for s in sides]
    xs = [float(np.median(s)) for s in sides]
    if len(sides) == 2:
        slope = (meds[1] - meds[0]) / (xs[1] - xs[0])
        level = meds[0] + slope * (centre - xs[0])
    else:
        slope = np.zeros(len(residual))
        level = meds[0]
    idx = np.concatenate(sides)
    noise = residual[:, idx].astype(float) - (level[:, None] + slope[:, None] * (idx[None, :] - centre))
    return {'level': level, 'slope': slope, 'centre': centre,
            'sigma': robust_sigma(noise, axis=1), 'n_noise': len(idx)}


def continuum_at(cont: dict, channels: np.ndarray) -> np.ndarray:
    """Local continuum (n_t, len(channels)) evaluated at the given channels."""
    return cont['level'][:, None] + cont['slope'][:, None] * (np.asarray(channels)[None, :] - cont['centre'])


def _blank_windows(start: int, end: int, exclude: np.ndarray, guard: int, n_win: int,
                   max_windows: int = 20) -> list[int]:
    """Start channels of RFI-free windows of width ``n_win`` near a feature."""
    n = len(exclude)
    reach = max(2000, 6 * n_win)
    lo, hi = max(0, start - reach), min(n, end + reach + 1)
    ok = ~exclude.copy()
    ok[max(0, start - guard): min(n, end + guard + 1)] = False
    idx = np.flatnonzero(ok[lo:hi]) + lo
    if len(idx) == 0:
        return []
    runs = np.split(idx, np.flatnonzero(np.diff(idx) > 1) + 1)
    starts = []
    for run in runs:
        if len(run) >= n_win:
            starts.extend(range(run[0], run[-1] - n_win + 2, max(1, n_win // 2)))
    if len(starts) > max_windows:            # keep the windows closest to the feature
        starts = sorted(starts, key=lambda s0: abs(s0 + n_win / 2 - (start + end) / 2))[:max_windows]
    return sorted(starts)


def detection_thresholds(alpha: float, n_channels: int) -> tuple[float, float]:
    """
    Gaussian thresholds for the combined detector at total false-alarm ``alpha``.

    Half of alpha goes to each statistic (Bonferroni):
        integrated statistic: one test per spectrum  -> k_int  = Q^-1(alpha / 2)
        peak statistic: maximum of N channels        -> k_peak = Q^-1(alpha / 2N)
    """
    return float(stats.norm.isf(alpha / 2)), float(stats.norm.isf(alpha / (2 * n_channels)))


def _window_stats(residual: np.ndarray, start: int, end: int, exclude: np.ndarray,
                  guard: int, flank: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    """Continuum-subtracted excess of a window, plus its sum and max statistics."""
    cont = local_continuum(residual, start, end, exclude, guard, flank)
    ch = np.arange(start, end + 1)
    e = residual[:, start:end + 1].astype(float) - continuum_at(cont, ch)
    return e, e.sum(axis=1), e.max(axis=1), cont


def extract_feature_timeseries(residual: np.ndarray, freq: np.ndarray, feature: pd.Series,
                               exclude: np.ndarray, alpha: float = 1e-3,
                               guard: int = 10, flank: int = 300,
                               calibration: str = 'empirical') -> tuple[pd.DataFrame, dict]:
    """
    Per-spectrum time series of one catalogue feature at native cadence.

    For each spectrum t, with residual r = spectrum - AsLS baseline:

        continuum      straight line through the flank medians (local_continuum)
        sigma_t        robust per-channel noise of the flanks
        excess         e = r - continuum
        int_power      sum(max(e, 0)) * df    positive excess   [counts kHz]
        int_power_signed sum(e) * df          unbiased, used for detection
        peak_power     max(e) over the feature range
        peak_freq      parabolic interpolation around the peak channel
        snr_peak       max(e) / sigma_t
        snr_int        sum(e) / (c_N sigma_t sqrt(N)), minus the median blank-window
                       value (bias of the continuum fit), so ~N(0, 1) under noise

    c_N corrects the sqrt(N) noise scaling for correlated channels and residual
    ripple; it is measured on RFI-free "blank" windows of the same width N
    processed identically (own flanks, own continuum).  The blank windows also
    give the empirical false-alarm rate.

    Detection (H0: noise only) combines both statistics, alpha / 2 each.
    ``calibration='gaussian'`` uses Gaussian thresholds (detection_thresholds);
    ``'empirical'`` uses the (1 - alpha/2) quantiles of the blank-window
    statistics, never below the Gaussian values.  Empirical calibration absorbs
    non-Gaussian tails and residual baseline errors that Gaussian theory ignores.

    Returns the time-series DataFrame and a dict of per-feature constants.
    """
    start, end = int(feature['start_index']), int(feature['end_index'])
    n_win = end - start + 1
    dch = float(np.median(np.diff(freq)))
    e, e_sum, _, cont = _window_stats(residual, start, end, exclude, guard, flank)
    sigma = cont['sigma']

    k_int_g, k_peak_g = detection_thresholds(alpha, n_win)
    win = _blank_windows(start, end, exclude, guard, n_win)
    z_int_b, z_pk_b = [], []
    for s0 in win:
        try:
            _, b_sum, b_max, b_cont = _window_stats(residual, s0, s0 + n_win - 1, exclude, guard, flank)
        except ValueError:
            continue
        z_int_b.append(b_sum / (b_cont['sigma'] * np.sqrt(n_win)))
        z_pk_b.append(b_max / b_cont['sigma'])
    if z_int_b:
        z_int_b, z_pk_b = np.column_stack(z_int_b), np.column_stack(z_pk_b)
        c_n = float(robust_sigma(z_int_b.ravel()))
        bias = float(np.median(z_int_b))             # residual continuum-fit bias, sigma_int units
        z_int_b = (z_int_b - bias) / c_n
        # stacking a blank window over time: ~N(0, 1) only if errors are white in time
        blank_stack = z_int_b.sum(axis=0) / np.sqrt(z_int_b.shape[0])
        stack_scale = max(1.0, float(np.std(blank_stack, ddof=1))) if len(blank_stack) > 2 else np.nan
        if calibration == 'empirical':
            k_int = max(k_int_g, float(np.quantile(z_int_b, 1 - alpha / 2)))
            k_peak = max(k_peak_g, float(np.quantile(z_pk_b, 1 - alpha / 2)))
        else:
            k_int, k_peak = k_int_g, k_peak_g
        far_int = float(np.mean(z_int_b >= k_int))
        far_peak = float(np.mean(z_pk_b >= k_peak))
        far = float(np.mean((z_int_b >= k_int) | (z_pk_b >= k_peak)))
        far_gauss = float(np.mean((z_int_b >= k_int_g) | (z_pk_b >= k_peak_g)))
        n_blank = z_int_b.shape[1]
    else:
        c_n, k_int, k_peak, bias, stack_scale = 1.0, k_int_g, k_peak_g, 0.0, np.nan
        far = far_int = far_peak = far_gauss = np.nan
        n_blank = 0
        warnings.warn(f"No blank windows of width {n_win} near {feature.get('feature_key')}; "
                      "c_N = 1 and Gaussian thresholds used.")

    sig_int = c_n * sigma * np.sqrt(n_win)
    rows = np.arange(len(e))
    pk_loc = np.argmax(e, axis=1)
    pk_val = e[rows, pk_loc]
    # parabolic interpolation for sub-channel peak frequency
    left = e[rows, np.clip(pk_loc - 1, 0, n_win - 1)]
    right = e[rows, np.clip(pk_loc + 1, 0, n_win - 1)]
    denom = left - 2 * pk_val + right
    with np.errstate(divide='ignore', invalid='ignore'):
        delta = np.where((denom < 0) & (pk_loc > 0) & (pk_loc < n_win - 1),
                         0.5 * (left - right) / denom, 0.0)
    peak_freq = freq[start + pk_loc] + np.clip(delta, -0.5, 0.5) * dch

    snr_int = e_sum / sig_int - bias / c_n
    snr_peak = pk_val / sigma
    detected = (snr_int >= k_int) | (snr_peak >= k_peak)

    ts = pd.DataFrame({
        'int_power': np.clip(e, 0, None).sum(axis=1) * dch,
        'int_power_signed': e_sum * dch,
        'peak_power': pk_val,
        'peak_index_t': start + pk_loc,
        'peak_freq': np.where(detected, peak_freq, np.nan),
        'peak_freq_raw': peak_freq,
        'cont_level': cont['level'], 'cont_slope': cont['slope'],
        'noise_sigma': sigma, 'sigma_int': sig_int * dch,
        'snr_peak': snr_peak, 'snr_int': snr_int,
        'detected_raw': detected,
        'detected_int': snr_int >= k_int, 'detected_peak': snr_peak >= k_peak,
    })
    const = {'n_channels': n_win, 'cont_centre': cont['centre'], 'c_N': c_n,
             'k_int': k_int, 'k_peak': k_peak, 'k_int_gauss': k_int_g, 'k_peak_gauss': k_peak_g,
             'n_blank_windows': n_blank, 'snr_int_bias': bias / c_n, 'stack_null_scale': stack_scale, 'far_empirical': far, 'far_int': far_int,
             'far_peak': far_peak, 'far_gaussian_thresholds': far_gauss, 'far_nominal': alpha,
             'n_noise_channels': cont['n_noise']}
    return ts, const


def detection_at_alpha(ts: pd.DataFrame, n_channels: int, alpha: float) -> np.ndarray:
    """Recompute the detection flag of a stored time series at another alpha."""
    k_int, k_peak = detection_thresholds(alpha, n_channels)
    return ((ts['snr_int'] >= k_int) | (ts['snr_peak'] >= k_peak)).to_numpy()


def _legacy_levels_chunk(args):
    rows, sig_hi, sig_lo, prom, dist, edge = args
    out = []
    for p in rows:
        p = p.astype(float)
        hi = detect_peaks(p, sigma_value=sig_hi, prominence=prom, distance=dist, edge_threshold=edge)
        mask = np.zeros(len(p), bool)
        for pk in hi:
            mask[pk['start_index']:pk['end_index'] + 1] = True
        lo = detect_peaks(p, sigma_value=sig_lo, prominence=prom, distance=dist,
                          edge_threshold=edge, exclude_mask=mask)
        out.append(([pk['peak_index'] for pk in hi], [pk['peak_index'] for pk in lo]))
    return out


def legacy_levels_cube(residual: np.ndarray, sigma: dict | None = None, prominence: float = 0.5,
                       distance: int = 80, edge_threshold: float = 0.05,
                       n_jobs: int = 12) -> list[tuple[list[int], list[int]]]:
    """
    Run the existing two-level detector of ``rfi_pipeline`` on every spectrum.

    Per spectrum: high-level peaks at MAD + 3 std of the detrended spectrum,
    then low-level peaks at MAD + 5 std on the channels left after masking the
    high-level feature ranges.  Returns ``(high_peak_indices, low_peak_indices)``
    per spectrum.  The methodology is unchanged; only the input is per spectrum.
    """
    sigma = sigma or {'high': 3.0, 'low': 5.0}
    chunks = np.array_split(np.arange(len(residual)), max(1, n_jobs) * 4)
    tasks = [(residual[c], sigma['high'], sigma['low'], prominence, distance, edge_threshold)
             for c in chunks if len(c)]
    with ProcessPoolExecutor(n_jobs, mp_context=mp.get_context('fork')) as ex:
        parts = list(ex.map(_legacy_levels_chunk, tasks))
    return [row for part in parts for row in part]


def legacy_level_series(levels: list, start: int, end: int) -> np.ndarray:
    """'high', 'low' or '' per spectrum for the feature range [start, end]."""
    out = []
    for hi, lo in levels:
        if any(start <= k <= end for k in hi):
            out.append('high')
        elif any(start <= k <= end for k in lo):
            out.append('low')
        else:
            out.append('')
    return np.array(out, dtype=object)


# ─────────────────────────────────────────────────────────────────────────────
# 3. Events and temporal classification
# ─────────────────────────────────────────────────────────────────────────────

def find_runs(mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Start and end (inclusive) indices of consecutive True runs."""
    m = np.r_[False, np.asarray(mask, bool), False].astype(int)
    d = np.diff(m)
    return np.flatnonzero(d == 1), np.flatnonzero(d == -1) - 1


def clean_detections(on: np.ndarray, min_on: int = 2, max_gap: int = 1,
                     valid: np.ndarray | None = None) -> np.ndarray:
    """
    Turn per-spectrum detections into physically plausible ON intervals.

    1. OFF gaps of <= ``max_gap`` samples between ON samples are bridged
       (single missed detections inside a burst).
    2. ON runs shorter than ``min_on`` samples are discarded (isolated noise).
    Invalid spectra are never ON and are never bridged.
    """
    on = np.asarray(on, bool).copy()
    valid = np.ones_like(on) if valid is None else np.asarray(valid, bool)
    on &= valid
    if max_gap > 0:
        s, e = find_runs(~on)
        for a, b in zip(s, e):
            if a > 0 and b < len(on) - 1 and (b - a + 1) <= max_gap and valid[a:b + 1].all():
                on[a:b + 1] = True
    s, e = find_runs(on)
    for a, b in zip(s, e):
        if (b - a + 1) < min_on:
            on[a:b + 1] = False
    return on


def detect_events(on: np.ndarray, t: np.ndarray, dt: float) -> pd.DataFrame:
    """
    Emission events (ON runs) with start/end times and durations.

    Duration = n_samples x dt (each spectrum represents one cadence interval;
    the uncertainty on each edge is +/- dt).  Events touching the first or last
    spectrum are censored: their true duration is unknown.
    """
    s, e = find_runs(on)
    n = len(on)
    return pd.DataFrame({
        'event': np.arange(len(s)), 'i_start': s, 'i_end': e,
        't_start': t[s] if len(s) else [], 't_end': t[e] if len(s) else [],
        'n_samples': e - s + 1, 'duration_s': (e - s + 1) * dt,
        'left_censored': s == 0, 'right_censored': e == n - 1,
    })


def off_intervals(events: pd.DataFrame, n: int, dt: float) -> pd.DataFrame:
    """OFF intervals; leading/trailing ones are censored."""
    rows = []
    edges = [(-1, -1)] + list(zip(events['i_start'], events['i_end'])) + [(n, n)]
    for (a0, a1), (b0, b1) in zip(edges[:-1], edges[1:]):
        length = b0 - a1 - 1
        if length > 0:
            rows.append({'i_start': a1 + 1, 'i_end': b0 - 1, 'n_samples': length,
                         'duration_s': length * dt, 'censored': a1 == -1 or b0 == n})
    out = pd.DataFrame(rows, columns=['i_start', 'i_end', 'n_samples', 'duration_s', 'censored'])
    out['censored'] = out['censored'].astype(bool)
    return out


def _stats(x: np.ndarray, prefix: str) -> dict:
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if len(x) == 0:
        return {f'{prefix}_{k}': np.nan for k in ['mean', 'median', 'std', 'cv']}
    mean = x.mean()
    return {f'{prefix}_mean': mean, f'{prefix}_median': float(np.median(x)),
            f'{prefix}_std': x.std(ddof=1) if len(x) > 1 else np.nan,
            f'{prefix}_cv': (x.std(ddof=1) / abs(mean)) if len(x) > 1 and mean != 0 else np.nan}


def temporal_metrics(on: np.ndarray, power: np.ndarray, t: np.ndarray, dt: float,
                     in_transit: np.ndarray | None = None,
                     snr_int: np.ndarray | None = None) -> tuple[dict, pd.DataFrame, pd.DataFrame]:
    """
    Occupancy, event and duration statistics for one feature.

    ON/OFF duration statistics use only uncensored intervals.  The burstiness
    of the event start intervals tau is B = (std - mean) / (std + mean):
    -1 strictly periodic, 0 Poisson (random), +1 extremely bursty.

    ``off_stack_snr`` = sum(snr_int over OFF samples) / sqrt(n_off).  Under
    pure noise it is ~N(0, 1); a large value means the emission is still
    present, below the single-spectrum threshold, during "OFF" intervals, so
    those intervals are sensitivity drop-outs rather than true switch-offs.
    """
    on = np.asarray(on, bool)
    ev = detect_events(on, t, dt)
    off = off_intervals(ev, len(on), dt)
    ev_u = ev[~(ev['left_censored'] | ev['right_censored'])]
    off_u = off[~off['censored']] if len(off) else off
    starts = ev.loc[~ev['left_censored'], 't_start'].to_numpy()
    tau = np.diff(starts)
    res = {
        'n_samples': len(on), 'occupancy': float(on.mean()),
        'n_events': len(ev), 'n_events_uncensored': len(ev_u),
        'n_transitions': int(np.sum(np.diff(on.astype(int)) != 0)),
        'n_off_intervals': len(off), 'longest_off_s': float(off['duration_s'].max()) if len(off) else 0.0,
        'longest_on_s': float(ev['duration_s'].max()) if len(ev) else 0.0,
        **_stats(ev_u['duration_s'], 'on_s'), **_stats(off_u['duration_s'] if len(off_u) else [], 'off_s'),
        **_stats(tau, 'interval_s'),
        'burstiness': float((tau.std() - tau.mean()) / (tau.std() + tau.mean())) if len(tau) >= 3 else np.nan,
        **_stats(power[on], 'power_on'), **_stats(power, 'power_all'),
    }
    if snr_int is not None:
        z = np.asarray(snr_int, float)[~on]
        res['off_stack_snr'] = float(z.sum() / np.sqrt(len(z))) if len(z) else np.nan
    if in_transit is not None and on.any():
        it = np.asarray(in_transit, bool)
        res['occupancy_in_transit'] = float(on[it].mean()) if it.any() else np.nan
        res['occupancy_off_transit'] = float(on[~it].mean()) if (~it).any() else np.nan
        if it.any() and (~it).any():
            table = [[on[it].sum(), (~on[it]).sum()], [on[~it].sum(), (~on[~it]).sum()]]
            res['transit_fisher_p'] = float(stats.fisher_exact(table)[1])
            res['transit_limited'] = bool(res['transit_fisher_p'] < 0.01 and
                                          res['occupancy_in_transit'] < res['occupancy_off_transit'])
    return res, ev, off


def classify_temporal(m: dict, occupancy_cont: float = 0.90, max_off_cont_s: float = 1.0) -> str:
    """
    Temporal class from measured characteristics.

    not detected  no accepted event
    continuous    occupancy >= occupancy_cont and no OFF interval longer than
                  max_off_cont_s (short drop-outs are attributed to noise)
    single event  exactly one event that is not continuous
    intermittent  two or more events
    Periodicity is assessed separately and appended as a modifier, because a
    continuous or intermittent emission can also be periodic.
    """
    if m['n_events'] == 0:
        return 'not detected'
    if m['occupancy'] >= occupancy_cont and m['longest_off_s'] <= max_off_cont_s:
        return 'continuous'
    if m['n_events'] == 1:
        return 'single event'
    return 'intermittent'


# ─────────────────────────────────────────────────────────────────────────────
# 4. Periodicity
# ─────────────────────────────────────────────────────────────────────────────

def is_regular(t: np.ndarray, rel_tol: float = 0.01) -> bool:
    """True if the sampling is uniform to ``rel_tol`` with no gaps."""
    dt = np.diff(t)
    return bool(np.all(np.abs(dt - np.median(dt)) <= rel_tol * np.median(dt)))


def _prepare(x: np.ndarray, axis: int = -1, hp_sigma: float | None = None) -> np.ndarray:
    """
    Remove the mean, a linear trend and, if ``hp_sigma`` (samples) is given,
    slow variations: x - GaussianSmooth(x, hp_sigma).  Slow drifts such as the
    continuum transit would otherwise leak into the lowest test frequencies.
    The transfer of the high-pass at period P is 1 - exp(-2 pi^2 hp_sigma^2 / P^2).
    """
    from scipy.ndimage import gaussian_filter1d
    x = signal.detrend(np.asarray(x, float), axis=axis, type='linear')
    if hp_sigma:
        x = x - gaussian_filter1d(x, hp_sigma, axis=axis, mode='reflect')
    return x


def _spectrum(x: np.ndarray, t: np.ndarray, freqs: np.ndarray, regular: bool) -> np.ndarray:
    """Hann-windowed periodogram on ``freqs`` (regular) or Lomb-Scargle (irregular)."""
    x = np.atleast_2d(x)
    if regular:
        fs = 1 / np.median(np.diff(t))
        n = x.shape[-1]
        nfft = int(2 ** np.ceil(np.log2(8 * n)))      # zero padding interpolates peaks only
        f, p = signal.periodogram(x, fs=fs, window='hann', nfft=nfft, detrend=False, axis=-1)
        return np.vstack([np.interp(freqs, f, row) for row in p])
    from astropy.timeseries import LombScargle
    return np.vstack([LombScargle(t, row, fit_mean=False, center_data=True).power(freqs) for row in x])


def autocorrelation(x: np.ndarray, max_lag: int) -> np.ndarray:
    """Biased autocorrelation estimate r_k / r_0 for lags 0..max_lag (rows = series)."""
    x = np.atleast_2d(x)
    x = x - x.mean(axis=-1, keepdims=True)
    n = x.shape[-1]
    nfft = int(2 ** np.ceil(np.log2(2 * n)))
    fx = np.fft.rfft(x, nfft, axis=-1)
    r = np.fft.irfft(fx * np.conj(fx), nfft, axis=-1)[:, :max_lag + 1]
    with np.errstate(invalid='ignore', divide='ignore'):
        return r / r[:, :1]


def simulate_ar1(x: np.ndarray, n_sim: int, rng: np.random.Generator) -> np.ndarray:
    """AR(1) red-noise surrogates with the lag-1 correlation and variance of x (already prepared)."""
    rho = float(np.clip(autocorrelation(x, 1)[0, 1], 0.0, 0.98)) if np.std(x) > 0 else 0.0
    n = len(x)
    burn = 200
    eps = rng.standard_normal((n_sim, n + burn)) * np.std(x) * np.sqrt(1 - rho ** 2)
    return signal.lfilter([1.0], [1.0, -rho], eps, axis=-1)[:, burn:]


def simulate_markov(on: np.ndarray, n_sim: int, rng: np.random.Generator) -> np.ndarray:
    """
    Two-state Markov surrogates of a binary series.

    They keep the occupancy and the mean ON/OFF run lengths (geometric
    durations) but contain no periodicity: the null model for switching
    emissions.
    """
    on = np.asarray(on, bool)
    n = len(on)
    a, b = on[:-1], on[1:]
    p_on = (b & ~a).sum() / max(1, (~a).sum())          # P(OFF -> ON)
    p_off = (~b & a).sum() / max(1, a.sum())            # P(ON -> OFF)
    out = np.zeros((n_sim, n), bool)
    out[:, 0] = rng.random(n_sim) < on.mean()
    u = rng.random((n_sim, n))
    for k in range(1, n):
        prev = out[:, k - 1]
        out[:, k] = np.where(prev, u[:, k] >= p_off, u[:, k] < p_on)
    return out.astype(float)


def simulate_shuffled_runs(on: np.ndarray, n_sim: int, rng: np.random.Generator) -> np.ndarray:
    """
    Duration-shuffling surrogates of a binary series.

    The observed ON durations and OFF durations are each randomly permuted and
    re-assembled in alternation (same initial state, random circular shift).
    The surrogates keep the occupancy and the exact ON/OFF duration
    distributions, including the effect of event cleaning, but any regular
    ordering of the events is destroyed: the null hypothesis for periodic
    switching.
    """
    on = np.asarray(on, bool)
    n = len(on)
    s_on, e_on = find_runs(on)
    s_off, e_off = find_runs(~on)
    d_on, d_off = e_on - s_on + 1, e_off - s_off + 1
    first = bool(on[0])
    out = np.zeros((n_sim, n), bool)
    for k in range(n_sim):
        a, b = rng.permutation(d_on), rng.permutation(d_off)
        seq = []
        i = j = 0
        state = first
        while i < len(a) or j < len(b):
            if state and i < len(a):
                seq.append(np.ones(a[i], bool)); i += 1
            elif not state and j < len(b):
                seq.append(np.zeros(b[j], bool)); j += 1
            state = not state
        out[k] = np.roll(np.concatenate(seq)[:n], rng.integers(n))
    return out.astype(float)


def _period_match(p1: float, p2: float, tol: float) -> str:
    """'same', 'double' (p1 ~ 2 p2), 'half' (p1 ~ p2 / 2) or ''."""
    if not (np.isfinite(p1) and np.isfinite(p2)):
        return ''
    r = p1 / p2
    for name, target in [('same', 1.0), ('double', 2.0), ('half', 0.5)]:
        if abs(r / target - 1) <= tol:
            return name
    return ''


def periodicity_test(x: np.ndarray, t: np.ndarray, null: str, n_sim: int = 1000,
                     min_cycles: float = 3.0, min_samples_per_cycle: float = 4.0,
                     tol: float = 0.15, rng: np.random.Generator | None = None) -> dict:
    """
    Periodogram and ACF of one series against a non-periodic null model.

    Search band: f_min = min_cycles / T (at least ``min_cycles`` cycles in the
    observation) to f_max = fs / min_samples_per_cycle (well below the Nyquist
    frequency fs / 2).  Before the search the series is high-passed with a
    Gaussian of sigma = P_max / 3 (89 % amplitude kept at P_max), see _prepare.

    spectrum S0(f) from ``n_sim`` surrogates (``null`` = 'ar1', 'markov' or 'shuffle');
    spectrum S0(f) from ``n_sim`` surrogates (``null`` = 'ar1' or 'markov');
    the global false-alarm probability of a peak with ratio R is the fraction
    of surrogates whose maximum ratio over the whole band reaches R (this
    accounts for the number of frequencies searched).

    ACF: peaks are significant when they exceed the 99th percentile of the
    surrogate ACFs at that lag.  The ACF period is the first significant peak,
    refined by a least-squares fit lag_j = j x P over its significant multiples.
    """
    rng = rng or np.random.default_rng(0)
    t = np.asarray(t, float)
    x = np.asarray(x, float)
    n = len(x)
    T = t[-1] - t[0] + np.median(np.diff(t))
    fs = 1 / np.median(np.diff(t))
    regular = is_regular(t)
    f_min, f_max = min_cycles / T, fs / min_samples_per_cycle
    freqs = np.linspace(f_min, f_max, int(np.ceil((f_max - f_min) * T * 10)) + 1)
    out = {'regular_sampling': regular, 'method': 'periodogram (Hann)' if regular else 'Lomb-Scargle',
           'T_s': T, 'f_min_hz': f_min, 'f_max_hz': f_max, 'nyquist_hz': fs / 2,
           'freq_resolution_hz': 1 / T, 'null': null, 'hp_sigma_s': (T / min_cycles) / 3}
    if np.std(x) == 0 or n < 4 * min_samples_per_cycle:
        return {**out, 'testable': False}

    hp = (T / min_cycles) / 3 * fs              # high-pass sigma in samples: P_max / 3
    xp = _prepare(x, hp_sigma=hp)
    if null == 'ar1':
        sims = simulate_ar1(xp, n_sim, rng)
    elif null == 'markov':
        sims = simulate_markov(x > 0.5, n_sim, rng)
    else:
        sims = simulate_shuffled_runs(x > 0.5, n_sim, rng)
    sims = _prepare(sims, axis=-1, hp_sigma=hp)
    p_obs = _spectrum(xp, t, freqs, regular)[0]
    p_sim = _spectrum(sims, t, freqs, regular)
    s0 = p_sim.mean(axis=0)
    ratio = p_obs / s0
    max_sim = (p_sim / s0).max(axis=1)
    k = int(np.argmax(ratio))

    def fap(f):
        r = np.interp(f, freqs, ratio)
        return float((1 + np.sum(max_sim >= r)) / (n_sim + 1))

    max_lag = n // 2
    lags = np.arange(max_lag + 1) / fs
    acf = autocorrelation(xp, max_lag)[0]
    acf_env = np.percentile(autocorrelation(sims, max_lag), 99, axis=0)
    pk, _ = signal.find_peaks(acf, prominence=0.05)
    pk = pk[lags[pk] >= 1 / f_max]
    sig_pk = pk[acf[pk] > acf_env[pk]]
    p_acf = np.nan
    if len(sig_pk):
        p0 = lags[sig_pk[0]]
        j = np.round(lags[sig_pk] / p0)
        ok = np.abs(lags[sig_pk] - j * p0) <= tol * p0
        p_acf = float(np.sum(j[ok] * lags[sig_pk][ok]) / np.sum(j[ok] ** 2))
        if p_acf > T / min_cycles:
            p_acf = np.nan
    return {**out, 'testable': True, 'freqs': freqs, 'power': p_obs, 'null_mean': s0,
            'null_99': np.percentile(p_sim, 99, axis=0), 'ratio': ratio,
            'f_peak_hz': float(freqs[k]), 'P_periodogram_s': float(1 / freqs[k]),
            'at_band_edge': bool(freqs[k] - f_min < 2 / T or f_max - freqs[k] < 2 / T),
            'fap_periodogram': fap(freqs[k]), 'fap_at': fap,
            'lags_s': lags, 'acf': acf, 'acf_99': acf_env,
            'acf_peaks_s': lags[pk], 'acf_sig_peaks_s': lags[sig_pk], 'P_acf_s': p_acf}


def periodicity_analysis(power: np.ndarray, on: np.ndarray, t: np.ndarray, events: pd.DataFrame,
                         n_sim: int = 1000, min_cycles: float = 3.0,
                         min_samples_per_cycle: float = 4.0, tol: float = 0.15,
                         fap_threshold: float = 0.01, seed: int = 0) -> dict:
    """
    Combine power-series and binary-series evidence into a periodicity verdict.

    Null models: AR(1) red noise for the integrated power, duration-shuffling
    surrogates for the cleaned binary series (simulate_shuffled_runs).

    Criteria for a candidate period P:
        C1  periodogram global FAP < fap_threshold (at 1/P, or at its harmonic);
            a peak within 2 resolution elements of the band edge needs ACF support
        C2  a significant ACF peak at P (periodogram and ACF agree; a
            periodogram peak at 2/P is accepted as the harmonic of P)
        C3  at least ``min_cycles`` complete cycles in the observation
        C4  event start intervals are integer multiples of P (>= 70 % within
            tolerance) with >= 3 uncensored intervals; 'n/a' if fewer events
    Verdict: periodic (high) = C1-C4; periodic (moderate) = C1-C3 with C4 n/a;
    candidate = C1 and C3 only; aperiodic otherwise.
    """
    rng = np.random.default_rng(seed)
    res = {'power': periodicity_test(power, t, 'ar1', n_sim, min_cycles, min_samples_per_cycle, tol, rng)}
    on = np.asarray(on, bool)
    if 0 < on.mean() < 1 and on.sum() >= 2:
        res['binary'] = periodicity_test(on.astype(float), t, 'shuffle', n_sim, min_cycles,
                                         min_samples_per_cycle, tol, rng)
    T = t[-1] - t[0] + np.median(np.diff(t))
    starts = events.loc[~events['left_censored'], 't_start'].to_numpy() if len(events) else np.array([])
    tau = np.diff(starts)

    best = None
    for series, r in res.items():
        if not r.get('testable'):
            continue
        p_ps, p_acf = r['P_periodogram_s'], r['P_acf_s']
        match = _period_match(p_acf, p_ps, tol)
        if match == 'same':
            P, c2 = p_acf, True
            fap = r['fap_at'](1 / P)
        elif match == 'double':                    # periodogram picked the 2nd harmonic
            P, c2 = p_acf, True
            fap = min(r['fap_at'](1 / P), r['fap_periodogram'])
        else:
            P, c2 = p_ps, False
            fap = r['fap_periodogram']
        c1 = fap < fap_threshold and not (r['at_band_edge'] and not c2)
        n_cyc = T / P
        c3 = n_cyc >= min_cycles
        if len(tau) >= 3:
            mult = np.maximum(1, np.round(tau / P))
            within = np.abs(tau - mult * P) <= tol * P
            c4 = bool(within.mean() >= 0.7)
            per_var = float(np.std(tau[within] / mult[within], ddof=1)) if within.sum() > 1 else np.nan
        else:
            c4, per_var = None, np.nan
        if c1 and c2 and c3 and c4:
            verdict, score = 'periodic (high)', 4
        elif c1 and c2 and c3 and c4 is None:
            verdict, score = 'periodic (moderate)', 3
        elif c1 and c3:
            verdict, score = 'candidate', 2
        else:
            verdict, score = 'aperiodic', 0 if not c1 else 1
        cand = {'series': series, 'period_s': P, 'mod_freq_hz': 1 / P, 'fap': fap,
                'P_periodogram_s': p_ps, 'P_acf_s': p_acf, 'acf_match': match or 'none',
                'C1_significant': c1, 'C2_acf': c2, 'C3_cycles': c3, 'C4_intervals': c4,
                'n_cycles': n_cyc, 'period_std_s': per_var, 'at_band_edge': r['at_band_edge'],
                'verdict': verdict, 'score': score}
        if best is None or (score, -fap) > (best['score'], -best['fap']):
            best = cand
    res['best'] = best or {'verdict': 'not testable', 'score': -1}
    return res


def instrument_periods(series: dict[str, np.ndarray], t: np.ndarray, n_sim: int = 500,
                       min_cycles: float = 3.0, min_samples_per_cycle: float = 4.0,
                       fap_threshold: float = 0.01, seed: int = 1) -> pd.DataFrame:
    """Significant periodicities of instrumental series (pointing, gain, timing)."""
    rng = np.random.default_rng(seed)
    rows = []
    for name, x in series.items():
        if np.std(x) == 0:
            continue
        r = periodicity_test(x, t, 'ar1', n_sim, min_cycles, min_samples_per_cycle, 0.15, rng)
        if r.get('testable'):
            rows.append({'series': name, 'P_periodogram_s': r['P_periodogram_s'],
                         'fap': r['fap_periodogram'], 'P_acf_s': r['P_acf_s'],
                         'significant': r['fap_periodogram'] < fap_threshold})
    return pd.DataFrame(rows)


# ─────────────────────────────────────────────────────────────────────────────
# 5. Spectral variability
# ─────────────────────────────────────────────────────────────────────────────

def b99_itu(freq: np.ndarray, power: np.ndarray, start: int, end: int,
            clip_negative: bool = False) -> tuple[float, float, float]:
    """
    99 % occupied bandwidth following ITU-R SM.328-12 (beta/2 = 0.5 %).

    Each channel is treated as a bin of width df centred on its frequency.  The
    cumulative power is evaluated at bin edges and the frequencies below which
    0.5 % and above which 0.5 % of the total power lie are found by linear
    interpolation inside the crossing bin, so the result is not quantised to
    whole channels.  With ``clip_negative=False`` the signed excess is used:
    noise then averages to zero instead of adding a positive bias to the tails
    (the lower edge is the first crossing, the upper edge the last).
    """
    f = np.asarray(freq, float)[start:end + 1]
    p = np.asarray(power, float)[start:end + 1]
    if clip_negative:
        p = np.maximum(p, 0.0)
    total = p.sum()
    if len(p) < 2 or total <= 0:
        return np.nan, np.nan, np.nan
    dch = float(np.median(np.diff(f)))
    edges = np.r_[f - dch / 2, f[-1] + dch / 2]
    cum = np.r_[0.0, np.cumsum(p)] / total

    def crossing(level, first):
        above = np.flatnonzero(cum >= level) if first else np.flatnonzero(cum <= level)
        if not len(above):
            return np.nan
        i = above[0] if first else above[-1]
        if first:
            if i == 0:
                return edges[0]
            c0, c1, e0, e1 = cum[i - 1], cum[i], edges[i - 1], edges[i]
        else:
            if i == len(cum) - 1:
                return edges[-1]
            c0, c1, e0, e1 = cum[i], cum[i + 1], edges[i], edges[i + 1]
        return e0 + (level - c0) / (c1 - c0) * (e1 - e0) if c1 != c0 else 0.5 * (e0 + e1)

    lo, hi = crossing(0.005, True), crossing(0.995, False)
    return lo, hi, hi - lo


def spectral_metrics_row(freq: np.ndarray, excess: np.ndarray, start: int, end: int,
                         sigma: float, snr_floor: float = 3.0, levels=(10, 20, 30),
                         snr_int: float = np.nan) -> dict:
    """
    ITU-R / threshold bandwidths of one feature in one spectrum.

    ``excess`` is the full-length offset-corrected residual of that spectrum.
    Threshold bandwidths are measured on linear power at target = P_peak x
    10^(-N/10) (N = 3.01 for FWHM) with interpolated crossings
    (``rfi_pipeline._compute_xdb``).  A level is only meaningful if it lies
    above the noise, so each width carries a validity flag:

        valid_N  <=>  P_peak x 10^(-N/10) >= snr_floor x sigma

    B99 is flagged noise-limited when each 0.5 % tail is smaller than the 1-sigma
    uncertainty of the integrated power, i.e. when snr_int < 200 (``snr_int``
    passed by the caller); its edges then move with the noise.
    """
    seg = excess[start:end + 1]
    pk = int(start + np.argmax(seg))
    peak = float(excess[pk])
    lo, hi, b99 = b99_itu(freq, excess, start, end)
    _, _, b99_legacy = _compute_b99(freq, excess, start, end)
    xdb = _compute_xdb(freq, excess, pk, start, end, levels=(HALF_POWER_DB, *levels))
    mom = _compute_moment_metrics(freq, excess, pk, start, end)
    row = {'f_peak_ch': float(freq[pk]), 'peak_power_ch': peak, 'fc': mom['fc'], 'S': mom['S'],
           'B99': b99, 'B99_start': lo, 'B99_end': hi, 'B99_legacy': b99_legacy,
           'B99_noise_limited': bool(not snr_int >= 200)}
    key = f"B{HALF_POWER_DB}"
    row['FWHM'], row['FWHM_start'], row['FWHM_end'] = xdb[key], xdb[f'{key}_start'], xdb[f'{key}_end']
    row['FWHM_valid'] = bool(peak * 0.5 >= snr_floor * sigma)
    for N in levels:
        row[f'B{N}'] = xdb[f'B{N}']
        row[f'B{N}_valid'] = bool(peak * 10 ** (-N / 10) >= snr_floor * sigma)
        row[f'B{N}_start'], row[f'B{N}_end'] = xdb[f'B{N}_start'], xdb[f'B{N}_end']
    for name, (a, b) in {'asym_fwhm': ('FWHM_start', 'FWHM_end'), 'asym_B10': ('B10_start', 'B10_end')}.items():
        fa, fb = row[a], row[b]
        row[name] = ((fb - row['f_peak_ch']) - (row['f_peak_ch'] - fa)) / (fb - fa) \
            if np.isfinite(fa) and np.isfinite(fb) and fb > fa else np.nan
    if not row['B10_valid']:
        row['asym_B10'] = np.nan
    # B99 in the feature's own measurable support: the 0.5 % / 99.5 % rule of
    # ITU-R SM.328 applied within [B10 (else FWHM) edges +/- 1 FWHM], clipped to
    # the catalogue range.  For a Gaussian this window holds > 99.99 % of the
    # power; it excludes the noise-only channels that dominate B99 in wide ranges.
    lo_e, hi_e = (row['B10_start'], row['B10_end']) if row['B10_valid'] else (row['FWHM_start'], row['FWHM_end'])
    w = row['FWHM']
    if row['FWHM_valid'] and np.all(np.isfinite([lo_e, hi_e, w])):
        a2 = max(start, int(np.searchsorted(freq, lo_e - w)) - 1)
        b2 = min(end, int(np.searchsorted(freq, hi_e + w)))
        _, _, row['B99_adaptive'] = b99_itu(freq, excess, a2, b2) if b2 > a2 else (np.nan,) * 3
    else:
        row['B99_adaptive'] = np.nan
    return row


SPECTRAL_COLUMNS = ['B99', 'B99_adaptive', 'B99_legacy', 'FWHM', 'B10', 'B20', 'B30', 'fc', 'S', 'asym_fwhm', 'asym_B10']


def _excess_row(residual: np.ndarray, ts: pd.DataFrame, t_i: int, centre: float) -> np.ndarray:
    """Full-length residual of spectrum t_i minus the feature's local continuum line."""
    ch = np.arange(residual.shape[1])
    return (residual[t_i].astype(float) - ts['cont_level'].iat[t_i]
            - ts['cont_slope'].iat[t_i] * (ch - centre))


def spectral_timeseries(residual: np.ndarray, freq: np.ndarray, ts: pd.DataFrame, start: int,
                        end: int, on: np.ndarray, centre: float, snr_floor: float = 3.0) -> pd.DataFrame:
    """
    Spectral metrics for every spectrum in which the feature is ON.

    OFF spectra get NaN (no measurement), never zero bandwidth.  Widths whose
    level falls below the noise floor are set to NaN in the main column; the
    unfiltered value is kept in ``<metric>_raw``.
    """
    rows = []
    for t_i in range(len(ts)):
        if not on[t_i]:
            rows.append({})
            continue
        excess = _excess_row(residual, ts, t_i, centre)
        rows.append(spectral_metrics_row(freq, excess, start, end, ts['noise_sigma'].iat[t_i],
                                         snr_floor, snr_int=ts['snr_int'].iat[t_i]))
    out = pd.DataFrame(rows, index=ts.index)
    for c in ['FWHM', 'B10', 'B20', 'B30']:
        if c in out:
            out[f'{c}_raw'] = out[c]
            out.loc[~out[f'{c}_valid'].fillna(False).astype(bool), c] = np.nan
    return out


def spectral_noise_mc(residual: np.ndarray, baseline: np.ndarray, freq: np.ndarray, ts: pd.DataFrame,
                      start: int, end: int, on: np.ndarray, centre: float, n_mc: int = 200,
                      snr_floor: float = 3.0, seed: int = 0) -> pd.DataFrame:
    """
    Metric scatter expected from radiometer noise alone.

    The mean ON profile (each spectrum normalised to its peak) is scaled to the
    median ON peak power and Gaussian noise is added ``n_mc`` times before
    every metric is recomputed.  The noise per channel includes self-noise of
    a noise-like (digitally modulated) signal, since radiometer noise is
    proportional to the total power in the channel:

        sigma_k = sigma_t x (b_k + s_k) / b_k

    with b the fitted background and s the template.  For a constant-envelope
    (CW-like) signal this over-estimates the noise, so a variability ratio > 2
    is a conservative indication of intrinsic variability.
    """
    rng = np.random.default_rng(seed)
    idx = np.flatnonzero(on)
    if len(idx) < 3:
        return pd.DataFrame()
    pad = max(200, end - start + 1)
    lo, hi = max(0, start - pad), min(residual.shape[1], end + pad + 1)
    ch = np.arange(lo, hi)
    cont = (ts['cont_level'].to_numpy()[idx, None]
            + ts['cont_slope'].to_numpy()[idx, None] * (ch[None, :] - centre))
    seg = residual[idx, lo:hi].astype(float) - cont
    peaks = seg[:, start - lo:end - lo + 1].max(axis=1)
    template = np.mean(seg / peaks[:, None], axis=0) * np.median(peaks)
    sigma = float(np.median(ts['noise_sigma'].to_numpy()[idx]))
    b = np.median(baseline[idx, lo:hi].astype(float), axis=0)
    sigma_k = sigma * (b + np.clip(template, 0, None)) / b
    snr_int = float(np.median(ts['snr_int'].to_numpy()[idx]))
    f = freq[lo:hi]
    rows = []
    for _ in range(n_mc):
        y = template + rng.standard_normal(len(template)) * sigma_k
        rows.append(spectral_metrics_row(f, y, start - lo, end - lo, sigma, snr_floor, snr_int=snr_int))
    out = pd.DataFrame(rows)
    out['peak_freq'], out['peak_power'] = out['f_peak_ch'], out['peak_power_ch']
    for c in ['FWHM', 'B10', 'B20', 'B30']:
        out.loc[~out[f'{c}_valid'].astype(bool), c] = np.nan
    return out


def stacked_metrics(residual: np.ndarray, freq: np.ndarray, ts: pd.DataFrame, start: int, end: int,
                    rows: np.ndarray, centre: float, c_n: float, snr_floor: float = 3.0) -> dict:
    """
    ITU-R metrics of the mean (stacked) excess spectrum over the given spectra.

    ITU-R SM.328 defines B99 on the *mean* power of the emission, so stacking
    the ON spectra is the closest data equivalent: the noise falls as
    1/sqrt(n) and B99, B10-B30 become measurable for weaker emissions.  The
    stacked noise sigma and integrated SNR are propagated from the
    per-spectrum values.
    """
    rows = np.asarray(rows)
    if len(rows) == 0:
        return {}
    ch = np.arange(residual.shape[1])
    ex = np.zeros(residual.shape[1])
    for t_i in rows:
        ex += residual[t_i].astype(float) - ts['cont_level'].iat[t_i] - ts['cont_slope'].iat[t_i] * (ch - centre)
    ex /= len(rows)
    sig = float(np.sqrt(np.mean(ts['noise_sigma'].to_numpy()[rows] ** 2) / len(rows)))
    n = end - start + 1
    snr_int = float(ex[start:end + 1].sum() / (c_n * sig * np.sqrt(n)))
    m = spectral_metrics_row(freq, ex, start, end, sig, snr_floor, snr_int=snr_int)
    out = {'n_stacked': len(rows), 'snr_int': snr_int, 'peak_snr': m['peak_power_ch'] / sig}
    for k in ['B99', 'B99_legacy', 'B99_adaptive', 'B99_noise_limited', 'FWHM', 'FWHM_valid', 'B10', 'B10_valid',
              'B20', 'B20_valid', 'B30', 'B30_valid', 'fc', 'S', 'asym_fwhm', 'f_peak_ch']:
        out[k] = m[k]
    for k in ['FWHM', 'B10', 'B20', 'B30']:
        if not out[f'{k}_valid']:
            out[k] = np.nan
    return out


def _iqr(x):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    return float(np.subtract(*np.percentile(x, [75, 25]))) if len(x) >= 4 else np.nan


def describe(x: np.ndarray) -> dict:
    """Median, mean, std, IQR, min, max, CV of the finite values."""
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if len(x) == 0:
        return {k: np.nan for k in ['n', 'median', 'mean', 'std', 'iqr', 'min', 'max', 'cv']} | {'n': 0}
    mean = x.mean()
    std = x.std(ddof=1) if len(x) > 1 else np.nan
    return {'n': len(x), 'median': float(np.median(x)), 'mean': float(mean), 'std': std,
            'iqr': _iqr(x), 'min': float(x.min()), 'max': float(x.max()),
            'cv': std / abs(mean) if mean != 0 and np.isfinite(std) else np.nan}


def spectral_variability(ts: pd.DataFrame, events: pd.DataFrame, mc: pd.DataFrame,
                         metrics=('B99', 'B99_adaptive', 'B99_legacy', 'FWHM', 'B10', 'B20', 'B30', 'peak_freq', 'fc', 'peak_power',
                                  'S', 'asym_fwhm')) -> tuple[dict, pd.DataFrame]:
    """
    Per-feature spectral-variability summary.

    For each metric: descriptive statistics over ON spectra, the noise-only
    IQR from the Monte Carlo, and variability_ratio = observed IQR / noise IQR
    (> 2 suggests intrinsic variability; for peak_power the ratio mostly
    reflects real amplitude changes).  Also: linear drift of the peak
    frequency and of the centroid fc (Theil-Sen slope with 95 % CI), Spearman rho between peak power and
    bandwidth, and a Kruskal-Wallis test of FWHM and peak frequency between
    emission events (do bursts differ spectrally?).
    """
    on = ts['detected'].to_numpy(bool)
    d = ts[on]
    out, rows = {}, []
    for mtr in metrics:
        if mtr not in d:
            continue
        st = describe(d[mtr])
        mc_iqr = _iqr(mc[mtr]) if len(mc) and mtr in mc else np.nan
        ratio = st['iqr'] / mc_iqr if np.isfinite(st['iqr']) and mc_iqr and np.isfinite(mc_iqr) and mc_iqr > 0 else np.nan
        rows.append({'metric': mtr, **st, 'noise_iqr': mc_iqr, 'variability_ratio': ratio})
        for k, v in st.items():
            out[f'{mtr}_{k}'] = v
        out[f'{mtr}_variability_ratio'] = ratio
    if len(d) >= 5:
        tt = d['t_rel'].to_numpy()
        for col, tag in [('peak_freq', 'drift'), ('fc', 'fc_drift')]:
            ff = d[col].to_numpy()
            ok = np.isfinite(ff)
            if ok.sum() >= 5 and np.ptp(ff[ok]) > 0:
                sl, ic, lo, hi = stats.theilslopes(ff[ok], tt[ok], 0.95)
                out.update({f'{tag}_khz_per_s': sl, f'{tag}_ci_lo': lo, f'{tag}_ci_hi': hi,
                            f'{tag}_significant': bool(lo > 0 or hi < 0),
                            f'{tag}_total_khz': sl * np.ptp(tt)})
        for bw in ['FWHM', 'B99']:
            ok = np.isfinite(d[bw]) & np.isfinite(d['peak_power'])
            if ok.sum() >= 10:
                rho, p = stats.spearmanr(d.loc[ok, 'peak_power'], d.loc[ok, bw])
                out[f'spearman_power_{bw}'], out[f'spearman_power_{bw}_p'] = rho, p
    if len(events):
        ev_id = np.full(len(ts), -1)
        for _, e in events.iterrows():
            ev_id[int(e['i_start']):int(e['i_end']) + 1] = int(e['event'])
        for mtr in ['FWHM', 'peak_freq']:
            groups = [ts.loc[(ev_id == k) & on, mtr].dropna() for k in np.unique(ev_id[ev_id >= 0])]
            groups = [g for g in groups if len(g) >= 3]
            if len(groups) >= 2 and np.ptp(np.concatenate(groups)) > 0:
                H, p = stats.kruskal(*groups)
                out[f'between_events_{mtr}_H'], out[f'between_events_{mtr}_p'] = H, p
    return out, pd.DataFrame(rows)


# ─────────────────────────────────────────────────────────────────────────────
# Per-scan orchestration (Sections 2-5)
# ─────────────────────────────────────────────────────────────────────────────

def process_scan(sd: ScanData, residual: np.ndarray, baseline: np.ndarray, features: pd.DataFrame,
                 exclude: np.ndarray, legacy_levels: list | None, transit: np.ndarray,
                 cfg: AnalysisConfig, spectral: bool = True, periodicity: bool = True,
                 t: np.ndarray | None = None, dt: float | None = None,
                 timestamp: np.ndarray | None = None, row_index: np.ndarray | None = None) -> dict:
    """
    Run Sections 2-5 for every catalogue feature of one scan.

    Returns a dict with 'timeseries' (one row per spectrum x feature),
    'events', 'temporal' (one row per feature), 'periodicity' (raw test
    output per feature), 'spectral' (summary per feature), 'spectral_stats'
    and 'noise_mc'.
    """
    dt = sd.cadence if dt is None else dt
    t = sd.t_rel if t is None else t
    timestamp = sd.timestamp if timestamp is None else timestamp
    row_index = sd.row_index if row_index is None else row_index
    min_on = max(1, int(round(cfg.min_on_s / dt)))
    max_gap = int(np.floor(cfg.max_gap_s / dt))
    ts_all, ev_all, temp_rows, spec_rows, spec_stats, per_res, mcs = [], [], [], [], [], {}, {}
    ev_spec = []
    for _, ft in features.iterrows():
        a, b = int(ft['start_index']), int(ft['end_index'])
        ts, const = extract_feature_timeseries(residual, sd.freq_khz, ft, exclude, cfg.alpha,
                                               cfg.noise_guard, cfg.noise_flank)
        on = clean_detections(ts['detected_raw'].to_numpy(), min_on, max_gap)
        ts['detected'] = on
        ts.loc[~on, 'peak_freq'] = np.nan
        ts['legacy_level'] = (legacy_level_series(legacy_levels, a, b) if legacy_levels is not None
                              else np.full(len(ts), '', dtype=object))
        ts.insert(0, 'scan', sd.name)
        ts.insert(1, 'feature_id', ft['feature_id'])
        ts.insert(2, 'feature_key', ft['feature_key'])
        ts.insert(3, 'row_index', row_index)
        ts.insert(4, 'timestamp', timestamp)
        ts.insert(5, 't_rel', t)
        ts['f_lo_khz'], ts['f_hi_khz'] = sd.freq_khz[a], sd.freq_khz[b]
        ts['service'] = ft['service']
        ts['catalogue_level'] = ft['detection_level']
        ts['in_transit'] = transit

        tm, ev, off = temporal_metrics(on, ts['int_power'].to_numpy(), t, dt, transit,
                                       ts['snr_int'].to_numpy())
        ev.insert(0, 'feature_key', ft['feature_key'])
        ev.insert(0, 'scan', sd.name)
        ev_all.append(ev)
        tclass = classify_temporal(tm, cfg.continuous_occupancy, cfg.continuous_max_off_s)
        scale = const['stack_null_scale'] if np.isfinite(const['stack_null_scale']) else 1.0
        tm['off_stack_sig'] = tm.get('off_stack_snr', np.nan) / scale
        sub_threshold = bool(tclass in ('intermittent', 'single event') and tm['off_stack_sig'] > 5)
        legacy_occ = float(np.mean(ts['legacy_level'] != ''))

        per = {'best': {'verdict': 'not testable'}}
        if periodicity and tclass != 'not detected':
            per = periodicity_analysis(ts['int_power_signed'].to_numpy(), on, t, ev, cfg.n_sim,
                                       cfg.min_cycles, cfg.min_samples_per_cycle,
                                       cfg.period_tolerance, cfg.fap_threshold, cfg.seed)
        per_res[ft['feature_key']] = per
        bp = per['best']
        is_periodic = str(bp.get('verdict', '')).startswith('periodic')
        P = bp.get('period_s', np.nan) if is_periodic else np.nan
        temp_rows.append({
            'scan': sd.name, 'feature_id': ft['feature_id'], 'feature_key': ft['feature_key'],
            'service': ft['service'], 'catalogue_level': ft['detection_level'],
            'f_ref_khz': ft['f_ref_khz'], 'f_lo_khz': sd.freq_khz[a], 'f_hi_khz': sd.freq_khz[b],
            **const, **tm, 'legacy_occupancy': legacy_occ,
            'temporal_class': tclass,
            'sensitivity_limited': sub_threshold,
            'class_label': (tclass + (' + periodic' if is_periodic else '')
                            + (' [OFF = sub-threshold]' if sub_threshold else '')),
            'periodicity_verdict': bp.get('verdict'), 'periodicity_series': bp.get('series'),
            'candidate_period_s': bp.get('period_s', np.nan), 'period_s': P,
            'mod_freq_hz': 1 / P if np.isfinite(P) else np.nan,
            'periodicity_fap': bp.get('fap', np.nan), 'n_cycles': bp.get('n_cycles', np.nan) if is_periodic else np.nan,
            'period_std_s': bp.get('period_std_s', np.nan) if is_periodic else np.nan,
            'duty_cycle_pct': 100 * tm['on_s_mean'] / P if np.isfinite(P) else np.nan,
            'C1_significant': bp.get('C1_significant'), 'C2_acf': bp.get('C2_acf'),
            'C3_cycles': bp.get('C3_cycles'), 'C4_intervals': bp.get('C4_intervals'),
            'observation_s': t[-1] - t[0] + dt, 'snr_int_median_on': float(ts.loc[on, 'snr_int'].median()) if on.any() else np.nan,
        })

        if spectral:
            centre = const['cont_centre']
            sp = spectral_timeseries(residual, sd.freq_khz, ts, a, b, on, centre, cfg.snr_floor)
            ts = pd.concat([ts, sp], axis=1)
            mc = spectral_noise_mc(residual, baseline, sd.freq_khz, ts, a, b, on, centre,
                                   cfg.n_noise_mc, cfg.snr_floor, cfg.seed)
            mcs[ft['feature_key']] = mc
            sv, sv_rows = spectral_variability(ts, ev, mc)
            stk = stacked_metrics(residual, sd.freq_khz, ts, a, b, np.flatnonzero(on), centre,
                                  const['c_N'], cfg.snr_floor)
            sv.update({f'stacked_{k}': v for k, v in stk.items()})
            for _, e_ in ev.iterrows():                  # spectra of individual bursts
                if e_['n_samples'] >= 5:
                    em = stacked_metrics(residual, sd.freq_khz, ts, a, b,
                                         np.arange(int(e_['i_start']), int(e_['i_end']) + 1), centre,
                                         const['c_N'], cfg.snr_floor)
                    ev_spec.append({'scan': sd.name, 'feature_id': ft['feature_id'],
                                    'feature_key': ft['feature_key'], 'event': int(e_['event']),
                                    't_start': e_['t_start'], 'duration_s': e_['duration_s'], **em})
            spec_rows.append({'scan': sd.name, 'feature_id': ft['feature_id'], 'feature_key': ft['feature_key'],
                              'service': ft['service'], 'catalogue_level': ft['detection_level'],
                              'n_on': int(on.sum()), **sv,
                              'B20_valid_frac': float(ts.loc[on, 'B20_valid'].mean()) if on.any() else np.nan,
                              'B30_valid_frac': float(ts.loc[on, 'B30_valid'].mean()) if on.any() else np.nan,
                              'B99_noise_limited_frac': float(ts.loc[on, 'B99_noise_limited'].mean()) if on.any() else np.nan})
            if len(sv_rows):
                sv_rows.insert(0, 'feature_key', ft['feature_key'])
                sv_rows.insert(0, 'scan', sd.name)
                spec_stats.append(sv_rows)
        ts_all.append(ts)

    return {'timeseries': pd.concat(ts_all, ignore_index=True),
            'events': pd.concat(ev_all, ignore_index=True),
            'temporal': pd.DataFrame(temp_rows), 'periodicity': per_res,
            'spectral': pd.DataFrame(spec_rows),
            'spectral_stats': pd.concat(spec_stats, ignore_index=True) if spec_stats else pd.DataFrame(),
            'event_spectra': pd.DataFrame(ev_spec),
            'noise_mc': mcs}


def threshold_sensitivity(ts: pd.DataFrame, temporal: pd.DataFrame, alphas: list[float],
                          dt: float, min_on: int = 2, max_gap: int = 1) -> pd.DataFrame:
    """Occupancy and event counts of every feature as a function of alpha."""
    rows = []
    t = None
    for key, d in ts.groupby('feature_key', sort=False):
        n_ch = int(temporal.loc[temporal['feature_key'] == key, 'n_channels'].iloc[0])
        t = d['t_rel'].to_numpy()
        for a in alphas:
            raw = detection_at_alpha(d, n_ch, a)
            on = clean_detections(raw, min_on, max_gap)
            ev = detect_events(on, t, dt)
            rows.append({'feature_key': key, 'alpha': a, 'occupancy_raw': raw.mean(),
                         'occupancy': on.mean(), 'n_events': len(ev),
                         'expected_false_raw_samples': a * len(d)})
        rows.append({'feature_key': key, 'alpha': np.nan, 'label': 'legacy MAD+k std',
                     'occupancy_raw': float(np.mean(d['legacy_level'] != '')),
                     'occupancy': clean_detections((d['legacy_level'] != '').to_numpy(), min_on, max_gap).mean(),
                     'n_events': len(detect_events(clean_detections((d['legacy_level'] != '').to_numpy(),
                                                                    min_on, max_gap), t, dt))})
    return pd.DataFrame(rows)


# ─────────────────────────────────────────────────────────────────────────────
# 6. Group comparison
# ─────────────────────────────────────────────────────────────────────────────

def feature_level_table(per_scan: pd.DataFrame, metrics: list[str]) -> pd.DataFrame:
    """
    One row per physical feature (median over the scans it appears in).

    Repeated spectra of one feature are not independent, and the same
    emission seen in several scans is not either; the feature is therefore the
    statistical unit for between-group tests.
    """
    agg = {m: (m, 'median') for m in metrics if m in per_scan}
    return (per_scan.groupby('feature_id')
            .agg(service=('service', 'first'), n_scans=('scan', 'nunique'), **agg)
            .reset_index())


def icc_oneway(per_scan: pd.DataFrame, metric: str, unit: str = 'feature_id',
               log: bool = True) -> tuple[float, int]:
    """
    One-way intraclass correlation ICC(1) of a metric across repeated scans.

    ICC = (MSB - MSW) / (MSB + (k0 - 1) MSW), with k0 the effective number of
    scans per feature (unbalanced design).  Close to 1: a feature keeps its
    value from scan to scan (the metric characterises the emitter); close to
    0: scan-to-scan scatter is as large as the differences between features.
    Only features seen in >= 2 scans enter.  Log-transformed by default
    (bandwidths and powers are positive and right-skewed).
    """
    d = per_scan[[unit, metric]].dropna()
    if log:
        d = d[d[metric] > 0].assign(**{metric: lambda x: np.log10(x[metric])})
    g = d.groupby(unit)[metric]
    d = d[d[unit].map(g.size()) >= 2]
    g = d.groupby(unit)[metric]
    a, n = g.ngroups, len(d)
    if a < 2:
        return np.nan, a
    ni = g.size().to_numpy()
    grand = d[metric].mean()
    msb = np.sum(ni * (g.mean().to_numpy() - grand) ** 2) / (a - 1)
    msw = np.sum((d[metric] - d[unit].map(g.mean())) ** 2) / (n - a)
    k0 = (n - np.sum(ni ** 2) / n) / (a - 1)
    return float((msb - msw) / (msb + (k0 - 1) * msw)), a


def cliffs_delta(a: np.ndarray, b: np.ndarray) -> float:
    """Cliff's delta effect size, P(a > b) - P(a < b)."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    if len(a) == 0 or len(b) == 0:
        return np.nan
    diff = a[:, None] - b[None, :]
    return float((np.sum(diff > 0) - np.sum(diff < 0)) / diff.size)


def bootstrap_median_ci(x: np.ndarray, n_boot: int = 2000, ci: float = 0.95,
                        rng: np.random.Generator | None = None) -> tuple[float, float]:
    rng = rng or np.random.default_rng(0)
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if len(x) < 2:
        return np.nan, np.nan
    meds = np.median(rng.choice(x, (n_boot, len(x))), axis=1)
    return tuple(np.percentile(meds, [50 * (1 - ci), 50 * (1 + ci)]))


def group_tests(features: pd.DataFrame, metrics: list[str], group_col: str = 'service',
                min_n: int = 3) -> pd.DataFrame:
    """
    Kruskal-Wallis test per metric across groups with >= ``min_n`` features,
    with the epsilon-squared effect size  eps2 = H / (n - 1).
    """
    rows = []
    for m in metrics:
        if m not in features:
            continue
        g = {k: v[m].dropna().to_numpy() for k, v in features.groupby(group_col)}
        g = {k: v for k, v in g.items() if len(v) >= min_n}
        if len(g) < 2:
            rows.append({'metric': m, 'n_groups': len(g), 'groups': ', '.join(g)})
            continue
        vals = np.concatenate(list(g.values()))
        if np.ptp(vals) == 0:
            continue
        H, p = stats.kruskal(*g.values())
        n = len(vals)
        rows.append({'metric': m, 'n_groups': len(g), 'n_features': n, 'H': H, 'p_value': p,
                     'epsilon_sq': H / (n - 1), 'groups': ', '.join(g)})
    return pd.DataFrame(rows)


# ─────────────────────────────────────────────────────────────────────────────
# 7. Time-bin sensitivity
# ─────────────────────────────────────────────────────────────────────────────

def block_average(data: np.ndarray, t: np.ndarray, m: int) -> tuple[np.ndarray, np.ndarray]:
    """Average non-overlapping blocks of m spectra in LINEAR power (trailing spectra dropped)."""
    n = (len(data) // m) * m
    return (data[:n].astype(float).reshape(-1, m, data.shape[1]).mean(axis=1),
            t[:n].reshape(-1, m).mean(axis=1))


def timebin_sensitivity(sd: ScanData, features: pd.DataFrame, exclude: np.ndarray,
                        transit: np.ndarray, cfg: AnalysisConfig,
                        bin_sizes=(1, 2, 5, 10, 20, 100), native: dict | None = None) -> pd.DataFrame:
    """
    Repeat Sections 2-5 after averaging m consecutive spectra (supplementary test).

    For every m the raw spectra are block-averaged in linear power, the
    background is re-fitted per averaged spectrum and the full feature
    analysis is run with the cadence m x dt.  The minimum event duration stays
    ``cfg.min_on_s`` in seconds (so >= 1 bin), gap bridging is off once a bin
    exceeds ``cfg.max_gap_s``, and periods are searched only where
    min_samples_per_cycle x m x dt <= P <= T / min_cycles (none for 15.3 s bins).
    ``native`` (the output of process_scan at m = 1) avoids recomputing m = 1.

    The per-channel noise should fall as 1 / sqrt(m) if it is radiometer noise.
    """
    rows = []
    dt = sd.cadence
    for m in bin_sizes:
        if m == 1 and native is not None:
            out = native
        else:
            data, tb = block_average(sd.spectrum, sd.t_rel, m)
            base = detrend_cube(data, sd.freq_khz, cfg.baseline_method, cfg.n_jobs, **cfg.baseline_kwargs)
            res = data - base
            n_b = len(data)
            tr = transit[: n_b * m].reshape(n_b, m).mean(axis=1) > 0.5
            ts0 = sd.timestamp[: n_b * m].reshape(n_b, m).mean(axis=1)
            ri = sd.row_index[: n_b * m].reshape(n_b, m)[:, 0]
            out = process_scan(sd, res, base, features, exclude, None, tr, cfg,
                               spectral=True, periodicity=n_b >= 16, t=tb - tb[0],
                               dt=m * dt, timestamp=ts0, row_index=ri)
        ts, tmp = out['timeseries'], out['temporal']
        for _, r in tmp.iterrows():
            d = ts[ts['feature_key'] == r['feature_key']]
            on = d['detected'].to_numpy(bool)
            row = {'scan': sd.name, 'feature_id': r['feature_id'], 'feature_key': r['feature_key'],
                   'service': r['service'], 'bin_size': m, 'bin_s': m * dt, 'n_bins': len(d),
                   'noise_sigma_median': float(d['noise_sigma'].median()),
                   'snr_int_median': float(d['snr_int'].median()),
                   **{k: r[k] for k in ['occupancy', 'n_events', 'on_s_median', 'off_s_median',
                                        'temporal_class', 'periodicity_verdict', 'candidate_period_s',
                                        'period_s', 'duty_cycle_pct', 'k_int', 'far_empirical']}}
            for c in ['B99', 'FWHM', 'B10', 'B20', 'B30']:
                if c in d:
                    row[f'{c}_median'] = float(d.loc[on, c].median()) if on.any() else np.nan
                    v = d.loc[on, c].dropna()
                    row[f'{c}_cv'] = float(v.std() / v.mean()) if len(v) > 2 else np.nan
                if f'{c}_valid' in d and on.any():
                    row[f'{c}_valid_frac'] = float(d.loc[on, f'{c}_valid'].astype(float).mean())
            if 'B99_noise_limited' in d and on.any():
                row['B99_reliable_frac'] = 1 - float(d.loc[on, 'B99_noise_limited'].astype(float).mean())
            rows.append(row)
    df = pd.DataFrame(rows)
    ref = df[df['bin_size'] == min(bin_sizes)].set_index('feature_key')['noise_sigma_median']
    df['noise_ratio'] = df['noise_sigma_median'] / df['feature_key'].map(ref)
    df['noise_ratio_expected'] = 1 / np.sqrt(df['bin_size'] / min(bin_sizes))
    return df


# ─────────────────────────────────────────────────────────────────────────────
# 8. Validation
# ─────────────────────────────────────────────────────────────────────────────

def b99_validation(channel_width: float = 26.702880859375) -> pd.DataFrame:
    """
    B99 estimators against analytic answers.

    Gaussian: B99 = 2 x 2.5758 sigma = 2.1876 FWHM.  Rectangular (flat-top)
    of width W: B99 = 0.99 W.  Profiles are channel-integrated, noise free.
    """
    rows = []
    f = np.arange(-6000, 6000) * channel_width
    for shape in ['gaussian', 'rect']:
        for width_ch in [1, 2, 4, 8, 16, 64, 256]:
            w = width_ch * channel_width
            if shape == 'gaussian':
                p = gaussian_channel_profile(f, 0.3 * channel_width, w)
                truth = 2 * stats.norm.isf(0.005) * w / (2 * np.sqrt(2 * np.log(2)))
            else:
                lo_e, hi_e = f - channel_width / 2, f + channel_width / 2
                a, b = -w / 2 + 0.3 * channel_width, w / 2 + 0.3 * channel_width
                p = np.clip(np.minimum(hi_e, b) - np.maximum(lo_e, a), 0, None) / channel_width
                truth = 0.99 * w
            nz = np.flatnonzero(p > 1e-12)
            a, b = max(0, nz[0] - 5), min(len(f) - 1, nz[-1] + 5)
            _, _, legacy = _compute_b99(f, p, a, b)
            _, _, itu = b99_itu(f, p, a, b)
            rows.append({'shape': shape, 'width_channels': width_ch, 'truth_khz': truth,
                         'B99_legacy_khz': legacy, 'B99_itu_khz': itu,
                         'legacy_rel_err': legacy / truth - 1, 'itu_rel_err': itu / truth - 1})
    return pd.DataFrame(rows)


@dataclass
class Injection:
    """A synthetic RFI feature: Gaussian line switched by a binary time pattern."""
    name: str
    centre_khz: float
    fwhm_khz: float
    snr: float                 # peak amplitude in units of the off-transit channel sigma
    pattern: np.ndarray        # (n_time,) bool, True = transmitting
    period_s: float = np.nan
    on_s: float = np.nan


def periodic_pattern(n: int, dt: float, period_s: float, on_s: float, phase_s: float = 0.0) -> np.ndarray:
    """Fractional-overlap rectangular pulse train sampled at cadence dt (>= 50 % of a sample ON)."""
    t = np.arange(n) * dt
    return ((t + phase_s) % period_s) < on_s


def telegraph_pattern(n: int, dt: float, mean_on_s: float, mean_off_s: float,
                      rng: np.random.Generator) -> np.ndarray:
    """Random telegraph signal with exponential ON and OFF durations."""
    out = np.zeros(n, bool)
    t, state = 0.0, False
    T = n * dt
    edges = []
    while t < T:
        d = rng.exponential(mean_on_s if state else mean_off_s)
        edges.append((t, t + d, state))
        t += d
        state = not state
    tt = (np.arange(n) + 0.5) * dt
    for a, b, s in edges:
        if s:
            out[(tt >= a) & (tt < b)] = True
    return out


def inject_signals(sd: ScanData, injections: list[Injection], sigma_ref: np.ndarray) -> ScanData:
    """
    Add synthetic features to the RAW spectra (before baseline fitting).

    Amplitude in counts = snr x sigma_ref at the injection channel, where
    ``sigma_ref`` is the median off-transit per-channel noise; the transmitter
    power is therefore constant even while the system noise changes.
    """
    spec = sd.spectrum.astype(float).copy()
    for inj in injections:
        k = int(np.argmin(np.abs(sd.freq_khz - inj.centre_khz)))
        prof = gaussian_channel_profile(sd.freq_khz, inj.centre_khz, inj.fwhm_khz)
        spec += np.outer(inj.pattern.astype(float), inj.snr * sigma_ref[k] * prof)
    out = ScanData(**{**sd.__dict__, 'spectrum': spec.astype(np.float32)})
    return out
