"""
peak_power_timeseries.py
========================
Power time series of every RFI peak (high and low detection level) in every
scan, at the native spectrometer cadence, with each timestamp classified as
ACTIVE or INACTIVE.

Built on ``temporal_variability.py`` (loading, AsLS background, local
continuum, calibrated detection, ON/OFF cleaning); nothing there is changed.

Peak catalogue
--------------
'master'  peaks of ``metrics_per_peak_master.csv`` for the selected
          observation (first-pass window f_ref +/- B99/2), so the peaks are
          exactly the ones already characterised.
'detect'  for files without a master entry: the two-level detector of
          ``rfi_pipeline.detect_peaks`` (high = MAD + 3 std, then low =
          MAD + 5 std on the channels left after masking the high peaks) on
          the time-averaged background-subtracted spectrum of the scan, after
          removing its running median (local background).  B99 is measured
          inside the extent of the emission (down to 1 noise sigma, max
          +/- 15 MHz); first-pass window f_ref +/- B99/2, as for 'master'.

Final window (both catalogues): the actual 99 % occupied band, from the 0.5 %
to the 99.5 % point of the cumulative power of the mean ACTIVE spectrum of the
peak (``refine_windows_b99``), so no part of the emission is left outside
because the strongest channel is off-centre.

Active / inactive
-----------------
For each spectrum t the excess power over the peak window is tested against
the local noise (H0: noise only) with a false-alarm probability ``alpha``
calibrated on RFI-free windows of the same width.  Detections are then cleaned:
OFF gaps of one sample are bridged and ON runs shorter than ``min_on_s`` are
discarded.  ``active`` is the cleaned flag; ``active_raw`` the single-spectrum
decision.
"""

from __future__ import annotations

import glob
import os
import warnings

import numpy as np
import pandas as pd

import temporal_variability as tv
from rfi_pipeline import detect_peaks, _compute_b99

# ── frequency allocations (GHz), as in peak_analysis_by_services.ipynb ──────
RFI_BANDS = {
    "Cellular GSM Uplink": (1.71, 1.785), "Cellular GSM Downlink": (1.805, 1.88),
    "DECT Phones": (1.88, 1.90), "UMTS Uplink": (1.92, 1.98), "UMTS Downlink": (2.11, 2.17),
    "Mobile Satellite": (2.00, 2.20), "Space Research / EESS": (2.20, 2.29),
    "IMT 2300 (4G/5G)": (2.30, 2.40), "Wi-Fi / Bluetooth (ISM)": (2.40, 2.483),
    "LTE / 5G (2600 band)": (2.50, 2.69), "Air Traffic Radar": (2.70, 2.90),
    "Weather Radar": (2.70, 3.00), "Microwave Backhaul": (3.00, 3.30), "5G NR (n78)": (3.30, 3.60),
}
TRANSITION_BANDS = {
    "Gap: GSM DL to GSM UL": (1.785, 1.805), "Gap: DECT to UMTS UL": (1.90, 1.92),
    "Gap: UMTS UL to MSS": (1.98, 2.00), "Gap: EESS to IMT-2300": (2.29, 2.30),
    "Gap: ISM to LTE 2600": (2.483, 2.50), "Gap: LTE 2600 to Radar": (2.69, 2.70),
}
ALL_BANDS = dict(sorted({**RFI_BANDS, **TRANSITION_BANDS}.items(), key=lambda kv: kv[1][0]))


def assign_band(f_khz: float) -> str:
    """Narrowest allocation containing f (overlapping bands resolve to the most specific)."""
    f_ghz = f_khz / 1e6
    hits = [(hi - lo, name) for name, (lo, hi) in ALL_BANDS.items() if lo <= f_ghz < hi]
    return min(hits)[1] if hits else 'Unallocated'


# ─────────────────────────────────────────────────────────────────────────────
# Observation metadata (each observation used a different set-up and target)
# ─────────────────────────────────────────────────────────────────────────────

OBSERVATION_INFO = {
    'EDD_2023-03-11T14_58_01': {'obsid': '22228', 'band': 'S-Band', 'polarisation': 'dual',
                                'scan_mode': 'cross scan', 'source': 'Taurus A', 'scan_notes': ''},
    'EDD_2023-04-18T18_40_20': {'obsid': 'unknown', 'band': 'S-Band', 'polarisation': 'dual',
                                'scan_mode': 'cross scan', 'source': 'SPASS_J054138-015457',
                                'scan_notes': '000 Azimuth-Scan, 001 Elevation-Scan (nod scans 002-004 excluded)',
                                'scans_used': ('000', '001')},
    'EDD_2023-07-14T07_22_49': {'obsid': 'unknown', 'band': 'S-Band', 'polarisation': 'dual',
                                'scan_mode': 'cross scan', 'source': '3C138',
                                'scan_notes': '000 Azimuth-Scan, 001 Elevation-Scan (nod scan 002 excluded)',
                                'scans_used': ('000', '001')},
    'EDD_2023-07-22T16_58_22': {'obsid': '29869', 'band': 'S-Band', 'polarisation': 'dual',
                                'scan_mode': 'survey scan (drift scan)', 'source': 'none (drift scan)', 'scan_notes': ''},
    'EDD_2023-08-07T15_07_54': {'obsid': '31168', 'band': 'S-Band', 'polarisation': 'dual',
                                'scan_mode': 'cross scan', 'source': 'J1939-6342', 'scan_notes': ''},
    'EDD_2023-08-09T19_46_45': {'obsid': '31399', 'band': 'S-Band', 'polarisation': 'dual',
                                'scan_mode': 'nod scan', 'source': 'not specified', 'scan_notes': ''},
}
INFO_COLUMNS = ['obsid', 'band', 'polarisation', 'scan_mode', 'source', 'scan_notes', 'scans_used']

_CURRENT_OBSERVATION: str | None = None


def observation_info(observation: str) -> dict:
    """Metadata of one observation ('unknown' for observations not in OBSERVATION_INFO)."""
    info = OBSERVATION_INFO.get(observation, {})
    out = {c: info.get(c, 'unknown') for c in INFO_COLUMNS}
    out['scans_used'] = ', '.join(info['scans_used']) if info.get('scans_used') else 'all'
    return out


def scan_number(scan: str) -> str:
    """'scan/000/P1_ND0' or 'scan_000_P1_ND0' -> '000'."""
    return str(scan).replace('/', '_').split('_')[1]


def selected_scans(observation: str, scans) -> list:
    """
    Keep only the scans analysed for this observation (``scans_used`` in
    OBSERVATION_INFO, e.g. 000 Azimuth-Scan and 001 Elevation-Scan); observations
    without ``scans_used`` keep every scan.  Accepts 'scan/000/P1_ND0' or 'scan_000_P1_ND0'.
    """
    keep = OBSERVATION_INFO.get(observation, {}).get('scans_used')
    scans = list(scans)
    return [s for s in scans if scan_number(s) in keep] if keep else scans


def observation_label(observation: str) -> str:
    """Short plot label, e.g. 'Taurus A (obsid 22228, cross scan)'."""
    i = observation_info(observation)
    return f"{i['source']} (obsid {i['obsid']}, {i['scan_mode']})"


def set_observation(observation: str | None) -> None:
    """Observation whose source is written in the titles and transit labels of the plots."""
    import temporal_plots as tp
    global _CURRENT_OBSERVATION
    _CURRENT_OBSERVATION = observation
    tp.set_transit_label(_transit_name())


def _scan_title(scan: str) -> str:
    """'<source> (obsid, mode) | <scan>' once set_observation() was called, else the scan name."""
    return f'{observation_label(_CURRENT_OBSERVATION)} | {scan}' if _CURRENT_OBSERVATION else str(scan)


def transit_name(observation: str | None) -> str:
    """
    Label of the 'in_transit' periods of one observation, with the exact source
    observed (e.g. '3C138 transit').  Observations without a named target get a
    label that says so instead of a source name.
    """
    src = observation_info(observation)['source'] if observation else 'unknown'
    if src == 'none (drift scan)':
        return 'broadband power rise (drift scan, no target source)'
    if src in ('unknown', 'not specified'):
        return 'source transit (source not specified)'
    return f'{src} transit'


def _transit_name() -> str:
    return transit_name(_CURRENT_OBSERVATION)


# ─────────────────────────────────────────────────────────────────────────────
# Data selection
# ─────────────────────────────────────────────────────────────────────────────

def observation_name(path: str) -> str:
    """'EDD_2023-03-11T14_58_01.567317UTC_ErQFG.hdf5' -> 'EDD_2023-03-11T14_58_01'."""
    return os.path.basename(path).split('.')[0]


def list_scans(path: str, noise_diode: str | None = 'ND0') -> list[str]:
    """HDF5 groups holding a spectrum, e.g. 'scan/000/P1_ND0' (optionally one noise-diode state)."""
    import h5py
    out = []
    with h5py.File(path, 'r') as f:
        f['scan'].visititems(lambda n, o: out.append(f'scan/{n}')
                             if isinstance(o, h5py.Group) and 'spectrum' in o else None)
    if noise_diode:
        out = [s for s in out if s.endswith(noise_diode)]
    return sorted(out)


def list_data_files(data_dir: str, master: pd.DataFrame | None = None) -> pd.DataFrame:
    """Table of available HDF5 files, with their scans and whether a master catalogue exists."""
    rows = []
    for p in sorted(glob.glob(os.path.join(data_dir, '*.hdf5'))):
        obs = observation_name(p)
        try:
            scans = list_scans(p)
        except Exception as exc:          # unreadable file: still list it
            scans = [f'<error: {exc}>']
        n_master = int((master['observation'] == obs).sum()) if master is not None else 0
        scans = selected_scans(obs, scans) if not scans or not scans[0].startswith('<error') else scans
        rows.append({'file': os.path.basename(p), 'observation': obs, **observation_info(obs),
                     'scans_ND0': ', '.join(scans), 'n_master_peaks': n_master, 'path': p})
    return pd.DataFrame(rows)


def resolve_file(selection, files: pd.DataFrame) -> pd.Series:
    """``selection`` is an index in ``files``, a file name, or an observation name."""
    if isinstance(selection, (int, np.integer)):
        return files.iloc[int(selection)]
    hit = files[(files['file'] == selection) | (files['observation'] == selection)
                | (files['path'] == selection)]
    if hit.empty:
        raise ValueError(f"'{selection}' is not in the file list.")
    return hit.iloc[0]


# ─────────────────────────────────────────────────────────────────────────────
# Peak catalogue (channel window per peak)
# ─────────────────────────────────────────────────────────────────────────────

CATALOGUE_COLUMNS = ['scan', 'feature_id', 'feature_key', 'detection_level', 'service',
                     'f_ref_khz', 'start_index', 'end_index', 'window_source']


def _window(freq: np.ndarray, f_lo: float, f_hi: float, f_ref: float, min_channels: int) -> tuple[int, int]:
    a = int(np.searchsorted(freq, f_lo, 'left'))
    b = int(np.searchsorted(freq, f_hi, 'right')) - 1
    if b - a + 1 < min_channels:
        c = int(np.argmin(np.abs(freq - f_ref)))
        h = min_channels // 2
        a, b = c - h, c - h + min_channels - 1
    return max(0, a), min(len(freq) - 1, b)


def catalogue_from_master(master: pd.DataFrame, observation: str, scan_name: str,
                          freq_khz: np.ndarray, min_channels: int = 3) -> pd.DataFrame:
    """Master peaks of one scan; window = f_ref +/- B99/2 (at least ``min_channels`` wide)."""
    m = master[(master['observation'] == observation) & (master['scan_id'] == scan_name)]
    rows = []
    for r in m.itertuples():
        a, b = _window(freq_khz, r.f_ref_kHz - r.B99 / 2, r.f_ref_kHz + r.B99 / 2, r.f_ref_kHz, min_channels)
        rows.append({'scan': scan_name, 'feature_id': r.peak_uid, 'feature_key': r.master_uid,
                     'detection_level': r.detection_level, 'service': r.band, 'f_ref_khz': r.f_ref_kHz,
                     'start_index': a, 'end_index': b, 'window_source': 'master f_ref +/- B99/2',
                     'B99_master': r.B99, 'n_bins_master': r.n_bins})
    return pd.DataFrame(rows)


DETECT_CONT_WINDOW = 2001     # channels (~53 MHz) of the running median giving the local background
DETECT_EDGE_SIGMA = 1.0       # a window ends where the excess falls to this many noise sigma
DETECT_MAX_HALF_MHZ = 15.0    # cap on the half-width of the support used for B99 (master B99 <= 12.3 MHz)


def catalogue_from_detection(residual: np.ndarray, freq_khz: np.ndarray, scan_name: str,
                             observation: str, sigma: dict | None = None, prominence: float = 0.5,
                             distance: int = 80, edge_sigma: float = DETECT_EDGE_SIGMA,
                             cont_window: int = DETECT_CONT_WINDOW,
                             max_half_mhz: float = DETECT_MAX_HALF_MHZ,
                             min_channels: int = 3) -> pd.DataFrame:
    """
    Two-level detection (high 3 sigma, then low 5 sigma with high masked) on the
    time-mean residual.  The window of each peak is f_ref +/- B99/2, exactly as
    for the master catalogue, so all observations use the same definition.

    The AsLS background (p = 0.02) follows the lower envelope of the spectrum, so
    the time-mean residual sits well above zero (about +20 sigma). An absolute
    edge level (the former edge_threshold = 0.05 counts) was therefore almost
    never reached, and windows ran over tens of thousands of channels (up to the
    whole band). Now:
      q      = mean residual - running median over ``cont_window`` channels
               (background ~ 0, as detect_peaks assumes)
      sigma  = robust (MAD) noise of q
      peaks  = detect_peaks(q, ...)  (MAD + k std threshold, as before)
      support = walk outward from the peak until q <= edge_sigma * sigma, capped
                at +/- max_half_mhz (the extent of the emission)
      B99     = 99 % occupied bandwidth of q inside the support
                (ITU-R SM.328, rfi_pipeline._compute_b99, as for the master metrics)
      f_ref   = frequency of the peak channel
      window  = f_ref +/- B99/2 (at least ``min_channels`` channels)
    Peaks that share the same support are one emission: only the strongest is kept.
    """
    from scipy.ndimage import median_filter
    sigma = sigma or {'high': 3.0, 'low': 5.0}
    p = residual.mean(axis=0).astype(float)
    q = p - median_filter(p, size=cont_window, mode='nearest')
    s = float(tv.robust_sigma(q))
    edge = edge_sigma * s
    hi = detect_peaks(q, sigma_value=sigma['high'], prominence=prominence, distance=distance,
                      edge_threshold=edge)
    mask = np.zeros(len(q), bool)
    for pk in hi:
        mask[pk['start_index']:pk['end_index'] + 1] = True
    lo = detect_peaks(q, sigma_value=sigma['low'], prominence=prominence, distance=distance,
                      edge_threshold=edge, exclude_mask=mask)
    half = int(round(max_half_mhz * 1e3 / np.median(np.diff(freq_khz))))
    rows = []
    for level, peaks in (('high', hi), ('low', lo)):
        for pk in sorted(peaks, key=lambda d: -d['peak_height']):
            c = int(pk['peak_index'])
            a, b = max(int(pk['start_index']), c - half), min(int(pk['end_index']), c + half)
            if any(r['support_start_index'] == a and r['support_end_index'] == b for r in rows):
                continue                       # same emission as a stronger peak
            f_ref = float(freq_khz[c])
            b99 = _compute_b99(freq_khz, q, a, b)[2]          # kHz
            b99 = max(0.0, b99) if np.isfinite(b99) else 0.0      # < 1 channel: 3-channel minimum below
            wa, wb = _window(freq_khz, f_ref - b99 / 2, f_ref + b99 / 2, f_ref, min_channels)
            rows.append({'scan': scan_name, 'feature_id': None, 'feature_key': None,
                         'detection_level': level, 'service': assign_band(f_ref), 'f_ref_khz': f_ref,
                         'start_index': wa, 'end_index': wb,
                         'window_source': 'detect f_ref +/- B99/2',
                         'B99_khz': b99, 'support_start_index': a, 'support_end_index': b,
                         'snr_time_mean': q[c] / s})
    rows.sort(key=lambda r: (r['detection_level'] != 'high', r['f_ref_khz']))
    for i, r in enumerate(rows):
        r['feature_id'] = f"{scan_name}_{r['detection_level']}{i}"
        r['feature_key'] = f"{observation}__{scan_name}_{r['detection_level']}{i}"
    return pd.DataFrame(rows, columns=CATALOGUE_COLUMNS + ['B99_khz', 'support_start_index',
                                                         'support_end_index', 'snr_time_mean'])


def flag_overlaps(cat: pd.DataFrame) -> pd.DataFrame:
    """Number of other peaks of the same scan whose channel window overlaps this one."""
    a, b = cat['start_index'].to_numpy(), cat['end_index'].to_numpy()
    ov = (a[:, None] <= b[None, :]) & (a[None, :] <= b[:, None])
    cat = cat.copy()
    cat['n_overlapping_peaks'] = ov.sum(axis=1) - 1
    return cat


# ─────────────────────────────────────────────────────────────────────────────
# Time series and active / inactive classification
# ─────────────────────────────────────────────────────────────────────────────

def peak_power_timeseries(sd: tv.ScanData, residual: np.ndarray, catalogue: pd.DataFrame,
                          exclude: np.ndarray, in_transit: np.ndarray,
                          cfg: tv.AnalysisConfig) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    One row per (timestamp x peak) and one summary row per peak.

    Columns of the time series
        power          signed integrated excess power over the window [counts kHz]
                       (zero-mean under noise; this is what is tested)
        power_pos      sum of positive excess only [counts kHz]
        peak_power     maximum excess channel [counts]
        threshold      power above which the spectrum is detected by the
                       integrated test at this time (rises with system noise)
        snr_int, snr_peak, noise_sigma
        active_raw     single-spectrum detection (integrated OR peak test)
        active         after bridging 1-sample gaps and dropping ON runs < min_on_s
        state          'active' / 'inactive'
    """
    dt = sd.cadence
    min_on = max(1, int(round(cfg.min_on_s / dt)))
    max_gap = int(np.floor(cfg.max_gap_s / dt))
    utc = pd.to_datetime(sd.timestamp, unit='s', utc=True)
    ts_all, summ, ev_all = [], [], []
    for _, ft in catalogue.iterrows():
        try:
            with warnings.catch_warnings():
                warnings.simplefilter('ignore')
                ts, const = tv.extract_feature_timeseries(residual, sd.freq_khz, ft, exclude, cfg.alpha,
                                                          cfg.noise_guard, cfg.noise_flank)
        except ValueError as exc:
            warnings.warn(f"{ft['feature_id']}: skipped ({exc})")
            continue
        on = tv.clean_detections(ts['detected_raw'].to_numpy(), min_on, max_gap)
        thr = (const['k_int'] + const['snr_int_bias']) * ts['sigma_int'].to_numpy()
        a, b = int(ft['start_index']), int(ft['end_index'])
        out = pd.DataFrame({
            'observation': sd.observation, 'scan': sd.name, 'peak_id': ft['feature_id'],
            'peak_key': ft['feature_key'], 'detection_level': ft['detection_level'],
            'service': ft['service'], 'f_ref_MHz': ft['f_ref_khz'] / 1e3,
            'f_lo_MHz': sd.freq_khz[a] / 1e3, 'f_hi_MHz': sd.freq_khz[b] / 1e3,
            'row_index': sd.row_index, 'timestamp_unix': sd.timestamp, 'time_utc': utc,
            't_rel_s': sd.t_rel, 'azimuth': sd.azimuth, 'elevation': sd.elevation,
            'in_transit': np.asarray(in_transit, bool),
            'power': ts['int_power_signed'].to_numpy(), 'power_pos': ts['int_power'].to_numpy(),
            'peak_power': ts['peak_power'].to_numpy(), 'threshold': thr,
            'noise_sigma': ts['noise_sigma'].to_numpy(),
            'snr_int': ts['snr_int'].to_numpy(), 'snr_peak': ts['snr_peak'].to_numpy(),
            'active_raw': ts['detected_raw'].to_numpy(), 'active': on,
        })
        out['state'] = np.where(on, 'active', 'inactive')
        ts_all.append(out)

        tm, ev, _ = tv.temporal_metrics(on, out['power'].to_numpy(), sd.t_rel, dt, in_transit,
                                        out['snr_int'].to_numpy())
        ev.insert(0, 'peak_id', ft['feature_id'])
        ev.insert(0, 'scan', sd.name)
        ev_all.append(ev)
        p_on, p_off = out.loc[on, 'power'], out.loc[~on, 'power']
        q = p_on.quantile([0.05, 0.95]) if len(p_on) > 1 else pd.Series([np.nan, np.nan], index=[0.05, 0.95])
        scale = const['stack_null_scale'] if np.isfinite(const['stack_null_scale']) else 1.0
        summ.append({
            'observation': sd.observation, 'scan': sd.name, 'peak_id': ft['feature_id'],
            'peak_key': ft['feature_key'], 'detection_level': ft['detection_level'],
            'service': ft['service'], 'f_ref_MHz': ft['f_ref_khz'] / 1e3,
            'f_lo_MHz': sd.freq_khz[a] / 1e3, 'f_hi_MHz': sd.freq_khz[b] / 1e3,
            'n_channels': b - a + 1, 'n_overlapping_peaks': ft.get('n_overlapping_peaks', np.nan),
            'n_samples': len(on), 'n_active': int(on.sum()), 'duty_cycle': float(on.mean()),
            'duty_cycle_raw': float(out['active_raw'].mean()),
            'n_events': tm['n_events'], 'longest_on_s': tm['longest_on_s'], 'longest_off_s': tm['longest_off_s'],
            'median_on_s': tm['on_s_median'], 'median_off_s': tm['off_s_median'],
            'burstiness': tm['burstiness'],
            'duty_cycle_in_transit': tm.get('occupancy_in_transit', np.nan),
            'duty_cycle_off_transit': tm.get('occupancy_off_transit', np.nan),
            'power_active_median': p_on.median() if len(p_on) else np.nan,
            'power_active_cv': p_on.std(ddof=1) / p_on.mean() if len(p_on) > 1 and p_on.mean() > 0 else np.nan,
            'power_active_range_dB': (10 * np.log10(q[0.95] / q[0.05])
                                      if len(p_on) > 1 and q[0.05] > 0 else np.nan),
            'power_inactive_median': p_off.median() if len(p_off) else np.nan,
            'snr_int_median': float(np.median(out['snr_int'])),
            'off_stack_sig': tm.get('off_stack_snr', np.nan) / scale,
            'temporal_class': tv.classify_temporal(tm, cfg.continuous_occupancy, cfg.continuous_max_off_s),
            'k_int': const['k_int'], 'k_peak': const['k_peak'], 'far_empirical': const['far_empirical'],
            'n_blank_windows': const['n_blank_windows'],
        })
    if not ts_all:
        return pd.DataFrame(), pd.DataFrame(), pd.DataFrame()
    summary = pd.DataFrame(summ)
    # OFF intervals with significant stacked power: emission persists below the per-spectrum threshold
    summary['off_is_sub_threshold'] = (summary['temporal_class'].isin(['intermittent', 'single event'])
                                       & (summary['off_stack_sig'] > 5))
    # never active in a single spectrum, but significant when all spectra are stacked
    summary['weak_persistent'] = (summary['temporal_class'] == 'not detected') & (summary['off_stack_sig'] > 5)
    return (pd.concat(ts_all, ignore_index=True), summary,
            pd.concat(ev_all, ignore_index=True) if ev_all else pd.DataFrame())


def b99_edge_indices(q: np.ndarray, a: int, b: int) -> tuple[int, int]:
    """
    Channels of the 0.5 % and 99.5 % points of the cumulative positive power
    of q[a:b+1] (ITU-R SM.328 occupied bandwidth, same rule as rfi_pipeline._compute_b99).
    """
    p = np.maximum(q[a:b + 1], 0.0)
    total = p.sum()
    if total <= 0:
        return a, b
    cum = np.cumsum(p)
    i_lo = int(np.searchsorted(cum, 0.005 * total, side='left'))
    i_hi = int(np.searchsorted(cum, 0.995 * total, side='right')) - 1
    i_lo, i_hi = min(max(i_lo, 0), len(p) - 1), min(max(i_hi, 0), len(p) - 1)
    return a + min(i_lo, i_hi), a + max(i_lo, i_hi)


def refine_windows_b99(cat: pd.DataFrame, residual: np.ndarray, freq_khz: np.ndarray,
                       ts: pd.DataFrame, row_index: np.ndarray, edge_sigma: float = DETECT_EDGE_SIGMA,
                       max_half_mhz: float = DETECT_MAX_HALF_MHZ, cont_window: int = DETECT_CONT_WINDOW,
                       min_channels: int = 3, state_col: str = 'active',
                       min_snr_mean: float = 5.0) -> pd.DataFrame:
    """
    Window of every peak = its actual 99 % occupied band, i.e. the channels from
    the 0.5 % to the 99.5 % point of the cumulative power (not centred on f_ref).

    For each peak:
      1. emission spectrum = mean residual over the spectra in which the peak is
         ACTIVE with its first-pass window (f_ref +/- B99/2), minus a running
         median over ``cont_window`` channels (local background ~ 0).  Using the
         active spectra keeps intermittent peaks visible; most master low-level
         peaks are not visible in the mean over the whole scan.
      2. support = from the strongest channel near f_ref (within a quarter of
         the first-pass window), walk outward while the excess > edge_sigma x
         noise, stopping at the valley that separates it from a neighbouring
         emission, at most one B99 on each side (so a peak at the edge of its
         emission is covered) and at most +/- max_half_mhz.
      3. window = 0.5 %-99.5 % cumulative-power channels inside the support
         (at least ``min_channels``), extended if needed so that it contains f_ref.
    Peaks never active in the first pass use the mean over the whole scan
    instead, if the peak is significant there (> ``min_snr_mean`` sigma);
    otherwise they keep f_ref +/- B99/2.  'window_source' records which case applies.
    """
    from scipy.ndimage import median_filter, uniform_filter1d
    n_t, n_f = residual.shape
    pos = pd.Series(np.arange(len(row_index)), index=row_index)
    act = ts.pivot(index='row_index', columns='peak_id', values=state_col).fillna(False).astype(bool)
    cap = int(round(max_half_mhz * 1e3 / np.median(np.diff(freq_khz))))
    half_cw = cont_window // 2
    out = cat.copy()
    out['window_pass1_start'], out['window_pass1_end'] = cat['start_index'], cat['end_index']
    out['n_active_pass1'] = 0
    for k, r in cat.iterrows():
        a1, b1 = int(r['start_index']), int(r['end_index'])
        on = act[r['feature_id']] if r['feature_id'] in act.columns else pd.Series(dtype=bool)
        rows = pos.loc[on[on].index].to_numpy() if on.any() else np.array([], int)
        out.at[k, 'n_active_pass1'] = len(rows)
        reach = min(cap, max(b1 - a1 + 1, min_channels))           # one B99 on each side
        lo = max(0, a1 - reach - half_cw)
        hi = min(n_f, b1 + reach + half_cw + 1)
        source = 'B99 edges (0.5-99.5 % power) of the mean active spectrum'
        if len(rows) == 0:
            rows, source = slice(None), 'B99 edges (0.5-99.5 % power) of the mean spectrum of the scan'
        p = residual[rows, lo:hi].mean(axis=0).astype(float)
        q = p - median_filter(p, size=min(cont_window, len(p)), mode='nearest')
        sig = float(tv.robust_sigma(q))
        # strongest channel close to f_ref (not anywhere in the first-pass window,
        # which can reach into a stronger neighbouring emission)
        cref = int(np.argmin(np.abs(freq_khz - r['f_ref_khz']))) - lo
        rad = max(min_channels, (b1 - a1 + 1) // 4)
        s0, s1 = max(0, cref - rad), min(len(q), cref + rad + 1)
        c = s0 + int(np.argmax(q[s0:s1]))
        if out.at[k, 'n_active_pass1'] == 0 and not q[c] > min_snr_mean * sig:
            out.at[k, 'window_source'] = f"{r['window_source']} (never active, not visible in the scan mean: kept)"
            continue
        # walk outward while the excess > edge_sigma x noise; stop at the valley
        # separating this emission from a neighbouring one (smoothed excess rises
        # again after falling below half of the peak)
        qs = uniform_filter1d(q, 5)
        sig_s = float(tv.robust_sigma(qs))

        def valley(i_cur, i_next):
            return qs[i_cur] < 0.5 * qs[c] and qs[i_next] > qs[i_cur] + sig_s

        lim_lo, lim_hi = max(0, c - reach), min(len(q) - 1, c + reach)
        sa = c
        while sa > lim_lo and q[sa - 1] > edge_sigma * sig and not valley(sa, sa - 1):
            sa -= 1
        sb = c
        while sb < lim_hi and q[sb + 1] > edge_sigma * sig and not valley(sb, sb + 1):
            sb += 1
        wa, wb = b99_edge_indices(q, sa, sb)
        if wb - wa + 1 < min_channels:
            h = min_channels // 2
            wa, wb = c - h, c - h + min_channels - 1
        wa, wb = min(wa, cref), max(wb, cref)                      # the window always contains f_ref
        wa, wb = max(0, wa + lo), min(n_f - 1, wb + lo)
        out.at[k, 'start_index'], out.at[k, 'end_index'] = wa, wb
        out.at[k, 'window_source'] = source
    out['B99_edges_khz'] = (freq_khz[out['end_index'].to_numpy()] - freq_khz[out['start_index'].to_numpy()]
                            + np.median(np.diff(freq_khz)))
    return out


def process_scan(path: str, scan: str, cfg: tv.AnalysisConfig, master: pd.DataFrame | None,
                 source: str = 'auto', waterfall_dir: str | None = None, b99_edges: bool = True) -> dict:
    """
    Load, detrend, build the catalogue and the time series of every peak of one scan.

    Pass 1 uses the window f_ref +/- B99/2.  With ``b99_edges`` (default) the
    window of every peak is then replaced by its actual 0.5 %-99.5 % power edges
    (``refine_windows_b99``) and the time series are recomputed (pass 2).
    With ``waterfall_dir`` the detrended spectra are also saved for the waterfall plot.
    """
    sd = tv.load_scan(path, scan, row_start=cfg.row_start, chan_start=cfg.chan_start,
                      chan_stop=cfg.chan_stop, nominal_cadence_s=cfg.nominal_cadence_s)
    bg = tv.background_level(sd, cfg.transit_threshold)
    baseline = tv.detrend_cube(sd.spectrum, sd.freq_khz, cfg.baseline_method, cfg.n_jobs, **cfg.baseline_kwargs)
    residual = sd.spectrum - baseline
    frac = residual.mean(0) / baseline.mean(0)
    del baseline
    if waterfall_dir is not None:
        save_waterfall(waterfall_dir, sd, residual, bg['in_transit'].to_numpy())

    use_master = (source == 'master' or
                  (source == 'auto' and master is not None
                   and ((master['observation'] == sd.observation) & (master['scan_id'] == sd.name)).any()))
    if use_master:
        cat = catalogue_from_master(master, sd.observation, sd.name, sd.freq_khz)
    else:
        cat = catalogue_from_detection(residual, sd.freq_khz, sd.name, sd.observation,
                                       cfg.legacy_sigma, cfg.legacy_prominence, cfg.legacy_distance)
    cat = flag_overlaps(cat)
    exclude = tv.build_exclusion_mask(len(sd.freq_khz), cat, cfg.exclusion_pad, frac)
    ts, summary, events = peak_power_timeseries(sd, residual, cat, exclude,
                                                bg['in_transit'].to_numpy(), cfg)
    if b99_edges:
        cat = flag_overlaps(refine_windows_b99(cat, residual, sd.freq_khz, ts, sd.row_index))
        exclude = tv.build_exclusion_mask(len(sd.freq_khz), cat, cfg.exclusion_pad, frac)
        ts, summary, events = peak_power_timeseries(sd, residual, cat, exclude,
                                                    bg['in_transit'].to_numpy(), cfg)
    return {'scan_data': sd, 'background': bg, 'catalogue': cat, 'timeseries': ts,
            'summary': summary, 'events': events, 'exclude_fraction': float(exclude.mean())}


# ─────────────────────────────────────────────────────────────────────────────
# Detrended waterfall (frequency x time)
# ─────────────────────────────────────────────────────────────────────────────

WATERFALL_BLOCK = 1024     # channels per block used to estimate the local noise of each spectrum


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
        sigma[:, b] = tv.robust_sigma(blk, axis=1)
    sigma[~(sigma > 0)] = np.nan
    z = (residual - np.repeat(mu, block, axis=1)[:, :n_f]) / np.repeat(sigma, block, axis=1)[:, :n_f]
    return z.astype(np.float32), sigma, mu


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


def waterfall_path(wf_dir: str, scan: str) -> str:
    return os.path.join(wf_dir, f"waterfall_{scan.replace('/', '_')}.npz")


def save_waterfall(wf_dir: str, sd: tv.ScanData, residual: np.ndarray, in_transit: np.ndarray) -> str:
    """Store z = (residual - local median) / local noise as float16 (about 80 MB per scan) with its axes."""
    os.makedirs(wf_dir, exist_ok=True)
    z, sigma, mu = waterfall_snr(residual)
    p = waterfall_path(wf_dir, sd.scan)
    np.savez(p, z=np.clip(np.nan_to_num(z, nan=0.0), -6e4, 6e4).astype(np.float16),
             sigma=sigma, mu=mu, centred=True, block=WATERFALL_BLOCK, freq_khz=sd.freq_khz, t_rel=sd.t_rel,
             timestamp=sd.timestamp, row_index=sd.row_index, in_transit=np.asarray(in_transit, bool))
    return p


def load_waterfall(path: str, scan: str, cfg: tv.AnalysisConfig, wf_dir: str,
                   recompute: bool = False) -> dict:
    """
    Detrended waterfall of one scan: reloaded from ``wf_dir`` if it was saved,
    else the scan is loaded and every spectrum detrended with the same AsLS
    background as the time-series analysis (about 1-3 min per scan).
    """
    p = waterfall_path(wf_dir, scan)
    if recompute or not os.path.exists(p):
        sd = tv.load_scan(path, scan, row_start=cfg.row_start, chan_start=cfg.chan_start,
                          chan_stop=cfg.chan_stop, nominal_cadence_s=cfg.nominal_cadence_s)
        bg = tv.background_level(sd, cfg.transit_threshold)
        baseline = tv.detrend_cube(sd.spectrum, sd.freq_khz, cfg.baseline_method, cfg.n_jobs,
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
    for a, b in zip(*tv.find_runs(pct >= min_pct)):
        x = on[:, a:b + 1].any(axis=1)
        r0, r1 = tv.find_runs(x)
        dur = (r1 - r0 + 1) * dt
        f_lo, f_hi = edges[a], edges[b + 1]
        rows.append({'scan': wf['scan'], 'f_lo_MHz': f_lo, 'f_hi_MHz': f_hi, 'width_MHz': f_hi - f_lo,
                     'service': channel_services(np.array([0.5 * (f_lo + f_hi) * 1e3]))[0],
                     'pct_time': 100 * x.mean(), 'n_runs': len(r0),
                     'longest_run_s': dur.max() if len(dur) else 0.0,
                     'median_run_s': float(np.median(dur)) if len(dur) else 0.0,
                     'max_z': float(zp[:, a:b + 1].max())})
    return pd.DataFrame(rows)


def plot_detrended_waterfall(wf: dict, peaks: pd.DataFrame | None = None, f_range_mhz=None,
                             max_bins: int = 1400, stat: str = 'max', vmin: float = 0.0,
                             vmax: float = 10.0, z_thresh: float = 5.0, show_services: bool = True,
                             cmap: str = 'inferno', fs: float = 10):
    """
    Waterfall of the detrended spectra (frequency x time) in units of the local noise.

    Top panel: percentage of spectra in which the bin exceeds ``z_thresh``
    (how long each frequency is occupied).  Right strip: source transit.
    Ticks on the top panel: catalogued peaks (colour = detection level).
    """
    import matplotlib.pyplot as plt
    import temporal_plots as tp

    zp, edges, k = pool_waterfall(wf['z'], wf['freq_khz'], f_range_mhz, max_bins, stat)
    t = wf['t_rel']
    dt = float(np.median(np.diff(t)))
    occ = 100 * (zp > z_thresh).mean(axis=0)
    centres = 0.5 * (edges[:-1] + edges[1:])
    bin_khz = (edges[1] - edges[0]) * 1e3

    fig = plt.figure(figsize=(15, 8.5))
    gs = fig.add_gridspec(2, 3, width_ratios=[60, 0.8, 1.0], height_ratios=[1, 4.2],
                          wspace=0.03, hspace=0.06)
    ax_o = fig.add_subplot(gs[0, 0])
    ax = fig.add_subplot(gs[1, 0], sharex=ax_o)
    ax_t = fig.add_subplot(gs[1, 1], sharey=ax)
    cax = fig.add_subplot(gs[1, 2])

    im = ax.imshow(zp, aspect='auto', origin='lower', interpolation='nearest', cmap=cmap,
                   vmin=vmin, vmax=vmax, extent=[edges[0], edges[-1], t[0] - dt / 2, t[-1] + dt / 2])
    ax.set_xlabel('Frequency [MHz]', fontsize=fs)
    ax.set_ylabel('Time since first spectrum [s]', fontsize=fs)
    cb = fig.colorbar(im, cax=cax, extend='both')
    cb.set_label(f"{stat} detrended power per bin / local noise σ", fontsize=fs)
    cb.ax.tick_params(labelsize=fs - 1)

    ax_o.fill_between(centres, occ, step='mid', color=tp.CAT[0], alpha=0.35, lw=0)
    ax_o.step(centres, occ, where='mid', color=tp.CAT[0], lw=0.8)
    ax_o.set_ylim(0, 115)
    ax_o.set_yticks([0, 50, 100])
    ax_o.set_ylabel(f'% of time\nz > {z_thresh:g}', fontsize=fs)
    ax_o.tick_params(labelbottom=False)
    ax_o.grid(axis='y', color=tp.GRID, lw=0.5)

    lo, hi = edges[0], edges[-1]
    if show_services:
        for name, (a, b) in RFI_BANDS.items():
            a, b = a * 1e3, b * 1e3
            if b <= lo or a >= hi:
                continue
            for x in (a, b):
                if lo < x < hi:
                    ax.axvline(x, color='white', lw=0.5, ls=':', alpha=0.6)
                    ax_o.axvline(x, color=tp.INK_MUTED, lw=0.5, ls=':')
            ax_o.text(0.5 * (max(a, lo) + min(b, hi)), 112, name, rotation=90, ha='center', va='bottom',
                      fontsize=fs - 3, color=tp.INK_2, clip_on=False)
    if peaks is not None and len(peaks):
        for lv, g in peaks.groupby('detection_level'):
            g = g[(g['f_ref_MHz'] >= lo) & (g['f_ref_MHz'] <= hi)]
            ax_o.plot(g['f_ref_MHz'], np.full(len(g), 106), 'v', ms=4, ls='none',
                      color=tp.LEVEL_COLOURS.get(lv, tp.INK), label=f'{lv}-level peak')
        ax_o.legend(loc='upper right', bbox_to_anchor=(1, 0.93), fontsize=fs - 2, ncol=2,
                    frameon=True, framealpha=0.85, handletextpad=0.2)

    tr = np.asarray(wf['in_transit'], float)[:, None]
    ax_t.imshow(tr, aspect='auto', origin='lower', interpolation='nearest', cmap='Greys', vmin=0, vmax=1.4,
                extent=[0, 1, t[0] - dt / 2, t[-1] + dt / 2])
    ax_t.set_xticks([])
    ax_t.tick_params(labelleft=False)
    ax_t.set_xlabel(_transit_name(), fontsize=fs - 2, rotation=90, va='top')
    ax.tick_params(labelsize=fs - 1)
    ax_o.tick_params(labelsize=fs - 1)

    # title just above the highest element (the rotated service names)
    fig.canvas.draw()
    inv = fig.transFigure.inverted()
    top = max([inv.transform(ax_o.get_window_extent())[1, 1]] +
              [inv.transform(tx.get_window_extent())[1, 1] for tx in ax_o.texts])
    fig.suptitle(f"{_scan_title(wf['scan'])} | detrended spectrum (AsLS), "
                 f"{k} channels = {bin_khz / 1e3:.2f} MHz per bin; dark strip = {_transit_name()}",
                 fontsize=fs, y=top + 0.01, va='bottom')
    return fig


# ─────────────────────────────────────────────────────────────────────────────
# Figures
# ─────────────────────────────────────────────────────────────────────────────

LEVEL_ORDER = ['high', 'low']


def _peak_label(r) -> str:
    return f"{r.f_ref_MHz:.2f} MHz | {r.service}"


def plot_activity_raster(ts: pd.DataFrame, summary: pd.DataFrame, scan: str, max_labels: int = 45):
    """
    Peaks (rows, by level then frequency) x time: coloured where ACTIVE.
    Grey band on top: transit of the observed continuum source, when system noise is higher.
    """
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap
    import temporal_plots as tp

    s = summary[summary['scan'] == scan]
    d = ts[ts['scan'] == scan]
    t = d.drop_duplicates('row_index')['t_rel_s'].to_numpy()
    transit = d.drop_duplicates('row_index')['in_transit'].to_numpy()
    levels = [lv for lv in LEVEL_ORDER if (s['detection_level'] == lv).any()]
    heights = [max(3, (s['detection_level'] == lv).sum()) for lv in levels]
    fig, axes = plt.subplots(len(levels), 1, figsize=(10, 1.2 + 0.13 * sum(heights) + 0.6 * len(levels)),
                             sharex=True, gridspec_kw={'height_ratios': heights}, squeeze=False)
    dt = np.median(np.diff(t))
    for ax, lv in zip(axes[:, 0], levels):
        ss = s[s['detection_level'] == lv].sort_values('f_ref_MHz')
        piv = (d[d['detection_level'] == lv].pivot(index='peak_id', columns='row_index', values='active')
               .reindex(ss['peak_id']).astype(float).to_numpy())
        cmap = ListedColormap(['#f2f1ec', tp.LEVEL_COLOURS[lv]])
        ax.imshow(piv, aspect='auto', interpolation='nearest', cmap=cmap, vmin=0, vmax=1,
                  extent=[t[0] - dt / 2, t[-1] + dt / 2, len(ss) - 0.5, -0.5])
        step = max(1, int(np.ceil(len(ss) / max_labels)))
        ax.set_yticks(np.arange(0, len(ss), step))
        ax.set_yticklabels([f"{_peak_label(r)}  [{r.duty_cycle:.0%}]"
                            for r in ss.iloc[::step].itertuples()], fontsize=6)
        ax.set_ylabel(f'{lv}-level peaks (n = {len(ss)})', fontsize=8)
        # transit marker drawn as a strip above the raster
        for a, b in zip(*tv.find_runs(transit)):
            ax.plot([t[a], t[b]], [-0.5, -0.5], color=tp.INK_MUTED, lw=4, solid_capstyle='butt',
                    clip_on=False, zorder=5)
        ax.tick_params(axis='y', length=0)
    axes[0, 0].set_title(f'{_scan_title(scan)} | active (coloured) / inactive (light) per spectrum, '
                         f'[duty cycle]; dark strip on top = {_transit_name()}', fontsize=8.5)
    axes[-1, 0].set_xlabel('Time since first spectrum [s]')
    fig.tight_layout()
    return fig


def plot_peak_power(ax, d: pd.DataFrame, level: str, show_threshold: bool = True, legend: bool = False):
    """Power time series of one peak; ACTIVE samples marked, detection threshold dashed."""
    import temporal_plots as tp
    t, p, on = d['t_rel_s'].to_numpy(), d['power'].to_numpy(), d['active'].to_numpy()
    tp.shade_transit(ax, t, d['in_transit'].to_numpy(), label=legend)
    ax.plot(t, p, color=tp.INK_MUTED, lw=0.6, zorder=2, label='power (inactive)')
    pa = np.where(on, p, np.nan)
    ax.plot(t, pa, color=tp.LEVEL_COLOURS[level], lw=1.0, zorder=3, label='active')
    ax.scatter(t[on], p[on], s=4, color=tp.LEVEL_COLOURS[level], zorder=4, lw=0)
    if show_threshold:
        ax.plot(t, d['threshold'].to_numpy(), color=tp.INK, lw=0.6, ls='--', zorder=3,
                label='detection threshold')
    ax.axhline(0, color=tp.GRID, lw=0.6, zorder=1)
    ax.grid(True, color=tp.GRID, lw=0.4)


def plot_power_grid(ts: pd.DataFrame, summary: pd.DataFrame, scan: str, level: str,
                    peak_ids: list | None = None, ncols: int = 4, nrows: int = 5):
    """Small multiples (pages of ncols x nrows) of the power time series of every peak of one scan/level."""
    import matplotlib.pyplot as plt
    s = summary[(summary['scan'] == scan) & (summary['detection_level'] == level)].sort_values('f_ref_MHz')
    if peak_ids is not None:
        s = s[s['peak_id'].isin(peak_ids)]
    d = ts[ts['scan'] == scan]
    per_page = ncols * nrows
    figs = []
    for page, k0 in enumerate(range(0, len(s), per_page)):
        chunk = s.iloc[k0:k0 + per_page]
        nr = int(np.ceil(len(chunk) / ncols))
        fig, axes = plt.subplots(nr, ncols, figsize=(3.2 * ncols, 1.9 * nr + 0.6), sharex=True, squeeze=False)
        for ax, r in zip(axes.ravel(), chunk.itertuples()):
            plot_peak_power(ax, d[d['peak_id'] == r.peak_id], level, legend=(ax is axes[0, 0]))
            ax.set_title(f"{_peak_label(r)}\n{r.temporal_class}, duty {r.duty_cycle:.0%}, "
                         f"{r.n_events} ev.", fontsize=7)
            ax.tick_params(labelsize=6)
            ax.yaxis.get_offset_text().set_fontsize(6)
        for ax in axes.ravel()[len(chunk):]:
            ax.axis('off')
        for ax in axes[-1]:
            ax.set_xlabel('Time [s]', fontsize=7)
        for ax in axes[:, 0]:
            ax.set_ylabel('Excess power\n[counts kHz]', fontsize=7)
        axes[0, 0].legend(fontsize=6, loc='upper left', ncol=1)
        fig.suptitle(f'{_scan_title(scan)} | {level}-level peaks | page {page + 1}/{int(np.ceil(len(s) / per_page))}',
                     fontsize=9)
        fig.tight_layout()
        figs.append(fig)
    return figs


def plot_single_peak(ts: pd.DataFrame, peak_id: str, scan: str | None = None):
    """Detailed view of one peak: power with active/inactive, and integrated SNR."""
    import matplotlib.pyplot as plt
    import temporal_plots as tp
    d = ts[ts['peak_id'] == peak_id]
    if scan is not None:
        d = d[d['scan'] == scan]
    if d.empty:
        raise KeyError(peak_id)
    r = d.iloc[0]
    fig, axes = plt.subplots(2, 1, figsize=(10, 4.6), sharex=True, gridspec_kw={'height_ratios': [2, 1]})
    plot_peak_power(axes[0], d, r['detection_level'], legend=True)
    axes[0].set_ylabel('Integrated excess power\n[counts kHz]')
    axes[0].legend(fontsize=7, loc='upper right', ncol=4)
    axes[1].plot(d['t_rel_s'], d['snr_int'], color=tp.INK_2, lw=0.7)
    axes[1].fill_between(d['t_rel_s'], 0, 1, where=d['active'].to_numpy(), transform=axes[1].get_xaxis_transform(),
                         color=tp.LEVEL_COLOURS[r['detection_level']], alpha=0.18, lw=0, label='active')
    axes[1].set_ylabel('Integrated SNR')
    axes[1].set_xlabel('Time since first spectrum [s]')
    axes[1].grid(True, color=tp.GRID, lw=0.4)
    axes[1].legend(fontsize=7, loc='upper right')
    fig.suptitle(f"{_scan_title(r['scan'])} | {peak_id} | {r['detection_level']} level | {r['f_lo_MHz']:.2f}-{r['f_hi_MHz']:.2f} MHz "
                 f"| {r['service']} | duty cycle {d['active'].mean():.0%}", fontsize=9)
    fig.tight_layout()
    return fig


def plot_duty_cycle(summary: pd.DataFrame):
    """Duty cycle of every peak against frequency, one panel per scan, coloured by level."""
    import matplotlib.pyplot as plt
    import temporal_plots as tp
    scans = list(dict.fromkeys(summary['scan']))
    fig, axes = plt.subplots(len(scans), 1, figsize=(10, 1.9 * len(scans) + 0.5), sharex=True, squeeze=False)
    for ax, sc in zip(axes[:, 0], scans):
        s = summary[summary['scan'] == sc]
        for lv in LEVEL_ORDER:
            x = s[s['detection_level'] == lv]
            ax.scatter(x['f_ref_MHz'], x['duty_cycle'] * 100, s=14, color=tp.LEVEL_COLOURS[lv],
                       edgecolor='white', lw=0.6, label=f'{lv} level (n = {len(x)})', zorder=3)
        ax.set_ylabel('Active [%]')
        ax.set_ylim(-5, 105)
        ax.set_title(_scan_title(sc), fontsize=8, loc='left')
        ax.grid(True, color=tp.GRID, lw=0.4)
        ax.legend(fontsize=7, loc='center right')
    axes[-1, 0].set_xlabel('Peak frequency [MHz]')
    fig.tight_layout()
    return fig


# ─────────────────────────────────────────────────────────────────────────────
# Temporal occupancy
# ─────────────────────────────────────────────────────────────────────────────

def sample_durations(t: np.ndarray, gap_factor: float = 1.5) -> np.ndarray:
    """
    Observation time represented by each spectrum [s].

    Spectrum i covers t[i+1] - t[i]; the last one gets the median cadence.
    A step longer than ``gap_factor`` x median is a data gap: only one median
    cadence is counted, because the gap itself was not observed.
    """
    t = np.asarray(t, float)
    if len(t) < 2:
        return np.full(len(t), tv.NATIVE_CADENCE_S)
    dt = np.diff(t)
    med = float(np.median(dt))
    dt = np.where(dt > gap_factor * med, med, dt)
    return np.r_[dt, med]



def temporal_occupancy(ts: pd.DataFrame, state_col: str = 'active') -> pd.DataFrame:
    """
    Temporal occupancy of every peak in every scan.

        O = 100 * T_detected / T_observed   [%]

    T_observed = sum of the durations of all spectra of the scan,
    T_detected = sum of the durations of the spectra where ``state_col`` is True.
    Also given: the same from the single-spectrum decision (``active_raw``) and
    separately inside / outside the transit of the observed continuum source.
    """
    rows = []
    keys = ['observation', 'scan', 'peak_id', 'peak_key', 'detection_level', 'service', 'f_ref_MHz']
    for k, d in ts.groupby(['scan', 'peak_id'], sort=False):
        d = d.sort_values('t_rel_s')
        w = sample_durations(d['t_rel_s'].to_numpy())
        on = d[state_col].to_numpy(bool)
        raw = d['active_raw'].to_numpy(bool)
        it = d['in_transit'].to_numpy(bool)
        T = w.sum()

        def occ(mask):
            tot = w[mask].sum()
            return 100 * w[mask & on].sum() / tot if tot > 0 else np.nan

        r = d.iloc[0]
        rows.append({**{c: r[c] for c in keys},
                     'T_observed_s': T, 'T_detected_s': w[on].sum(),
                     'occupancy_pct': 100 * w[on].sum() / T,
                     'occupancy_raw_pct': 100 * w[raw].sum() / T,
                     'T_transit_s': w[it].sum(),
                     'occupancy_in_transit_pct': occ(it), 'occupancy_off_transit_pct': occ(~it)})
    return pd.DataFrame(rows)


def group_occupancy(ts: pd.DataFrame, by: list[str], state_col: str = 'active') -> pd.DataFrame:
    """
    Occupancy of a group of peaks (e.g. one service in one scan): the share of
    observation time during which AT LEAST ONE peak of the group is detected.
    'scan' is always added to ``by``; occupancy is never pooled across scans.
    """
    by = ['scan'] + [c for c in by if c != 'scan']
    rows = []
    for k, d in ts.groupby(by, sort=False):
        per_t = d.groupby('row_index').agg(t=('t_rel_s', 'first'), on=(state_col, 'any')).sort_values('t')
        w = sample_durations(per_t['t'].to_numpy())
        on = per_t['on'].to_numpy(bool)
        rows.append({**dict(zip(by, k)), 'n_peaks': d['peak_id'].nunique(),
                     'T_observed_s': w.sum(), 'T_detected_s': w[on].sum(),
                     'occupancy_pct': 100 * w[on].sum() / w.sum()})
    return pd.DataFrame(rows)


def plot_occupancy_by_service(occ: pd.DataFrame):
    """Occupancy of every peak, one row per service, coloured by detection level; one panel per scan."""
    import matplotlib.pyplot as plt
    import temporal_plots as tp
    scans = list(dict.fromkeys(occ['scan']))
    order = [b for b in [*ALL_BANDS, 'Unallocated'] if b in set(occ['service'])]
    fig, axes = plt.subplots(1, len(scans), figsize=(3.6 * len(scans) + 2.2, 0.32 * len(order) + 1.2),
                             sharey=True, squeeze=False)
    rng = np.random.default_rng(0)
    for ax, sc in zip(axes[0], scans):
        o = occ[occ['scan'] == sc]
        for k, lv in enumerate(LEVEL_ORDER):
            x = o[o['detection_level'] == lv]
            y = x['service'].map({s: i for i, s in enumerate(order)}).to_numpy(float)
            y = y + (-0.17 if lv == 'high' else 0.17) + rng.uniform(-0.08, 0.08, len(y))
            ax.scatter(x['occupancy_pct'], y, s=16, color=tp.LEVEL_COLOURS[lv], edgecolor='white',
                       lw=0.6, zorder=3, label=f'{lv} level')
        ax.set_yticks(range(len(order)))
        ax.set_yticklabels(order, fontsize=7)
        ax.set_xlim(-4, 104)
        ax.set_ylim(len(order) - 0.5, -0.5)
        ax.set_xlabel('Temporal occupancy [%]')
        ax.set_title(_scan_title(sc), fontsize=8)
        ax.grid(True, axis='x', color=tp.GRID, lw=0.4)
    axes[0, 0].legend(fontsize=7, loc='lower right')
    fig.tight_layout()
    return fig


def plot_occupancy_barh(occ: pd.DataFrame, scan: str, only_detected: bool = True,
                        value: str = 'occupancy_pct'):
    """
    Horizontal bars (plt.barh) of the temporal occupancy of every peak of one scan.

    One bar per peak, sorted by frequency (lowest at the top), coloured by
    detection level, labelled 'frequency | service' with the occupancy at the
    bar end.  ``only_detected`` hides peaks with zero occupancy.
    """
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch
    import temporal_plots as tp
    o = occ[occ['scan'] == scan].sort_values('f_ref_MHz')
    n_hidden = 0
    if only_detected:
        n_hidden = int((o[value] <= 0).sum())
        o = o[o[value] > 0]
    fig, ax = plt.subplots(figsize=(8, 0.22 * len(o) + 1.3))
    y = np.arange(len(o))
    ax.barh(y, o[value], height=0.7, color=o['detection_level'].map(tp.LEVEL_COLOURS), zorder=3)
    for yi, v in zip(y, o[value]):
        ax.text(v + 1, yi, f'{v:.1f}', va='center', fontsize=6, color=tp.INK_2)
    ax.set_yticks(y)
    ax.set_yticklabels([f'{r.f_ref_MHz:.2f} MHz | {r.service}' for r in o.itertuples()], fontsize=6.5)
    ax.invert_yaxis()
    ax.set_xlim(0, 108)
    ax.set_xlabel('Temporal occupancy [%]')
    ax.tick_params(axis='y', length=0)
    ax.grid(True, axis='x', color=tp.GRID, lw=0.4, zorder=0)
    ax.legend(handles=[Patch(color=tp.LEVEL_COLOURS[lv], label=f'{lv} level') for lv in LEVEL_ORDER],
              fontsize=7, loc='lower right')
    ax.set_title(f'{_scan_title(scan)} | temporal occupancy per peak'
                 + (f'  ({n_hidden} peaks with 0 % not shown)' if n_hidden else ''), fontsize=8.5)
    fig.tight_layout()
    return fig


# ─────────────────────────────────────────────────────────────────────────────
# Spectral occupancy
# ─────────────────────────────────────────────────────────────────────────────

def load_frequency(path: str, scan: str, cfg: tv.AnalysisConfig) -> np.ndarray:
    """Frequency axis [kHz] of a scan, with the same channel slicing as the analysis."""
    import h5py
    with h5py.File(path, 'r') as f:
        return np.asarray(f[scan]['frequency'][cfg.chan_start:cfg.chan_stop]) / 1e3


def channel_services(freq_khz: np.ndarray) -> np.ndarray:
    """
    Allocation of every channel: the narrowest band containing it (same rule as
    ``assign_band``), so overlapping allocations become a partition and no
    channel is counted twice.  Channels in no allocation are 'Unallocated'.
    """
    f = np.asarray(freq_khz) / 1e6
    label = np.full(len(f), 'Unallocated', dtype=object)
    width = np.full(len(f), np.inf)
    for name, (lo, hi) in ALL_BANDS.items():
        m = (f >= lo) & (f < hi) & ((hi - lo) < width)
        label[m], width[m] = name, hi - lo
    return label


def corruption_mask(ts: pd.DataFrame, catalogue: pd.DataFrame, scan: str, n_chan: int,
                    state_col: str = 'active') -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Time x channel mask of corrupted cells for one scan.

    A channel is corrupted in spectrum t when it lies in the window
    [start_index, end_index] of a peak that is ``state_col`` at t.  Overlapping
    windows are merged (logical OR).  Returns (mask, t_rel_s, row_index,
    footprint) where footprint marks the channels of all catalogue windows.
    """
    d = ts[ts['scan'] == scan]
    act = d.pivot(index='row_index', columns='peak_id', values=state_col).fillna(False).astype(bool)
    t = d.groupby('row_index')['t_rel_s'].first().loc[act.index].to_numpy()
    cat = catalogue[catalogue['scan'] == scan].set_index('feature_id')
    mask = np.zeros((len(act), n_chan), bool)
    footprint = np.zeros(n_chan, bool)
    for pid in act.columns:
        if pid not in cat.index:
            continue
        a, b = int(cat.at[pid, 'start_index']), int(cat.at[pid, 'end_index'])
        footprint[a:b + 1] = True
        on = act[pid].to_numpy()
        if on.any():
            mask[on, a:b + 1] = True
    return mask, t, act.index.to_numpy(), footprint


def spectral_occupancy(ts: pd.DataFrame, catalogue: pd.DataFrame, freq_khz: np.ndarray, scan: str,
                       state_col: str = 'active', level: str | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Spectral occupancy of every allocation (service) in one scan.

    For service s with channel set C_s (bandwidth B_s = |C_s| x channel width):

        instantaneous   S_s(t) = 100 x |corrupted channels of C_s at t| / |C_s|
        time-averaged   <S_s>  = sum_t S_s(t) dt_t / sum_t dt_t
                               = share of the time-frequency cells of s that are corrupted
        ever corrupted         = 100 x |channels of C_s corrupted at least once| / |C_s|
        footprint              = 100 x |channels of C_s inside any peak window| / |C_s|

    ``level`` ('high' / 'low') keeps only the peaks of that detection level;
    None uses all peaks.  The result has a 'detection_level' column
    ('high', 'low' or 'all').

    Returns (summary per service, instantaneous occupancy per spectrum and service).
    """
    if level is not None:
        catalogue = catalogue[catalogue['detection_level'] == level]
    dch = float(np.median(np.diff(freq_khz)))
    serv = channel_services(freq_khz)
    mask, t, rows, footprint = corruption_mask(ts, catalogue, scan, len(freq_khz), state_col)
    w = sample_durations(t)
    ever = mask.any(axis=0)
    out, inst = [], {'row_index': rows, 't_rel_s': t}
    groups = [(s, serv == s) for s in [*ALL_BANDS, 'Unallocated'] if (serv == s).any()]
    groups.append(('All observed band', np.ones(len(freq_khz), bool)))
    for s, cs in groups:
        n = int(cs.sum())
        st = 100 * mask[:, cs].sum(axis=1) / n
        inst[s] = st
        mean = float(np.sum(st * w) / w.sum())
        out.append({
            'scan': scan, 'detection_level': level or 'all', 'service': s,
            'f_lo_MHz': freq_khz[cs].min() / 1e3, 'f_hi_MHz': freq_khz[cs].max() / 1e3 + dch / 1e3,
            'bandwidth_MHz': n * dch / 1e3, 'n_channels': n,
            'footprint_pct': 100 * footprint[cs].mean(),
            'ever_corrupted_pct': 100 * ever[cs].mean(),
            'ever_corrupted_MHz': ever[cs].sum() * dch / 1e3,
            'spectral_occupancy_pct': mean,
            'corrupted_bandwidth_mean_MHz': mean / 100 * n * dch / 1e3,
            'spectral_occupancy_median_pct': float(np.median(st)),
            'spectral_occupancy_max_pct': float(st.max()),
            'spectral_occupancy_min_pct': float(st.min()),
            'time_any_corruption_pct': 100 * float(np.sum(w[(mask[:, cs]).any(axis=1)]) / w.sum()),
        })
    return pd.DataFrame(out), pd.DataFrame(inst)


def plot_spectral_occupancy_barh(socc: pd.DataFrame, scan: str, only_corrupted: bool = True):
    """
    plt.barh per service: time-averaged spectral occupancy (dark) on top of the
    share of bandwidth corrupted at least once (light).  Same unit, one axis.

    ``only_corrupted`` hides services with no corrupted channel during the scan
    (time-averaged spectral occupancy = 0).  'All observed band' is always kept.
    """
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch
    import temporal_plots as tp
    o = socc[(socc['scan'] == scan)]
    if only_corrupted:
        o = o[(o['spectral_occupancy_pct'] > 0) | (o['service'] == 'All observed band')]
    o = o.reset_index(drop=True)
    y = np.arange(len(o))
    fig, ax = plt.subplots(figsize=(8.5, 0.32 * len(o) + 1.4))
    ax.barh(y, o['ever_corrupted_pct'], height=0.72, color='#a9c8ee', zorder=2)
    ax.barh(y, o['spectral_occupancy_pct'], height=0.72, color=tp.CAT[0], zorder=3)
    for yi, r in zip(y, o.itertuples()):
        ax.text(max(r.ever_corrupted_pct, r.spectral_occupancy_pct) + 1, yi,
                f'{r.spectral_occupancy_pct:.1f} % ({r.corrupted_bandwidth_mean_MHz:.1f} of {r.bandwidth_MHz:.0f} MHz)',
                va='center', fontsize=6, color=tp.INK_2)
    ax.set_yticks(y)
    ax.set_yticklabels(o['service'], fontsize=7)
    for lab in ax.get_yticklabels():
        if lab.get_text() == 'All observed band':
            lab.set_fontweight('bold')
    ax.invert_yaxis()
    ax.set_xlim(0, 118)
    ax.set_xlabel('Share of the service bandwidth [%]')
    ax.tick_params(axis='y', length=0)
    ax.grid(True, axis='x', color=tp.GRID, lw=0.4, zorder=0)
    ax.legend(handles=[Patch(color=tp.CAT[0], label='time-averaged spectral occupancy'),
                       Patch(color='#a9c8ee', label='corrupted at least once')],
              fontsize=7, loc='lower right')
    ax.set_title(f'{_scan_title(scan)} | spectral occupancy per service', fontsize=8.5)
    fig.tight_layout()
    return fig


def plot_spectral_occupancy_barh_by_level(socc_levels: pd.DataFrame, scan: str, only_corrupted: bool = True):
    """
    Spectral occupancy per service, high-level and low-level peaks side by side.

    ``socc_levels`` is the output of ``spectral_occupancy(..., level='high')``
    and ``(..., level='low')`` concatenated.  Each panel: time-averaged
    occupancy (dark, level colour) on top of the share corrupted at least once
    (light).  Both panels share the service axis; ``only_corrupted`` keeps the
    services corrupted by at least one of the two levels.
    """
    import matplotlib.pyplot as plt
    from matplotlib.colors import to_rgb
    from matplotlib.patches import Patch
    import temporal_plots as tp
    o = socc_levels[socc_levels['scan'] == scan]
    services = list(dict.fromkeys(o['service']))
    if only_corrupted:
        hit = set(o.loc[o['spectral_occupancy_pct'] > 0, 'service'])
        services = [s for s in services if s in hit or s == 'All observed band']
    y = np.arange(len(services))
    fig, axes = plt.subplots(1, 2, figsize=(12, 0.32 * len(services) + 1.5), sharey=True)
    for ax, lv in zip(axes, LEVEL_ORDER):
        d = o[o['detection_level'] == lv].set_index('service').reindex(services).fillna(0)
        dark = tp.LEVEL_COLOURS[lv]
        light = tuple(0.6 + 0.4 * c for c in to_rgb(dark))
        ax.barh(y, d['ever_corrupted_pct'], height=0.72, color=light, zorder=2)
        ax.barh(y, d['spectral_occupancy_pct'], height=0.72, color=dark, zorder=3)
        for yi, r in zip(y, d.itertuples()):
            ax.text(max(r.ever_corrupted_pct, r.spectral_occupancy_pct) + 1, yi,
                    f'{r.spectral_occupancy_pct:.1f} % ({r.corrupted_bandwidth_mean_MHz:.1f} MHz)',
                    va='center', fontsize=6, color=tp.INK_2)
        ax.set_xlim(0, 118)
        ax.set_xlabel('Share of the service bandwidth [%]')
        ax.tick_params(axis='y', length=0)
        ax.grid(True, axis='x', color=tp.GRID, lw=0.4, zorder=0)
        ax.legend(handles=[Patch(color=dark, label='time-averaged spectral occupancy'),
                           Patch(color=light, label='corrupted at least once')],
                  fontsize=7, loc='lower right')
        ax.set_title(f'{lv} level peaks', fontsize=8.5)
    axes[0].set_yticks(y)
    axes[0].set_yticklabels(services, fontsize=7)
    for lab in axes[0].get_yticklabels():
        if lab.get_text() == 'All observed band':
            lab.set_fontweight('bold')
    axes[0].invert_yaxis()
    fig.suptitle(f'{_scan_title(scan)} | spectral occupancy per service by detection level', fontsize=9)
    fig.tight_layout()
    return fig


def plot_spectral_occupancy_time(inst: pd.DataFrame, socc: pd.DataFrame, scan: str, min_pct: float = 0.5):
    """Instantaneous spectral occupancy vs time, one small panel per service with <S> >= min_pct."""
    import matplotlib.pyplot as plt
    import temporal_plots as tp
    o = socc[(socc['scan'] == scan) & (socc['spectral_occupancy_pct'] >= min_pct)]
    n = len(o)
    ncols = 3
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(11, 1.7 * nrows + 0.5), sharex=True, squeeze=False)
    for ax, r in zip(axes.ravel(), o.itertuples()):
        ax.plot(inst['t_rel_s'], inst[r.service], color=tp.CAT[0], lw=0.8)
        ax.axhline(r.spectral_occupancy_pct, color=tp.INK_MUTED, lw=0.6, ls='--')
        ax.set_title(f'{r.service} (mean {r.spectral_occupancy_pct:.1f} %)', fontsize=7.5)
        ax.set_ylim(bottom=0)
        ax.grid(True, color=tp.GRID, lw=0.4)
        ax.tick_params(labelsize=6.5)
    for ax in axes.ravel()[n:]:
        ax.axis('off')
    for ax in axes[:, 0]:
        ax.set_ylabel('Occupied [%]', fontsize=7)
    for ax in axes[-1]:
        ax.set_xlabel('Time [s]', fontsize=7)
    fig.suptitle(f'{_scan_title(scan)} | instantaneous spectral occupancy (dashed: time average)', fontsize=9)
    fig.tight_layout()
    return fig
