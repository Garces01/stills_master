"""
unified_catalogue.py
====================
One RFI peak catalogue, built the same way for every observation, at the native
spectrometer cadence (no time bins).  It replaces both the master catalogue
(6-spectrum bins + grouping, ``peak_analyses_t6.ipynb``) and the 'detect'
fallback of ``peak_power_timeseries.py``.

Observations : EDD_2023-03-11, EDD_2023-04-18, EDD_2023-07-14, EDD_2023-08-07
Scans        : 000 (azimuth) and 001 (elevation), polarisations P0 and P1, ND0

Steps per scan
--------------
1  Detrend    every spectrum with AsLS (lam = 1e8, p = 0.02): residual r(t, f).
2  Scales     r_broad = running median of r over SCALE_CH (61) channels
              (1.6 MHz) along frequency; r_narrow = r - r_broad.  A median
              keeps the edges of wideband emissions (UMTS, LTE, DECT...) and
              drops narrow carriers, so a carrier on top of a wideband
              emission is detected and measured on its own.
3  Noise      per spectrum and block: z = (x - median) / (1.4826 MAD)
              (narrow: blocks of 1024 channels; broad: the time-median of
              each channel is removed first and blocks are 4096 channels).
4  Route M    persistent RFI: the time-averaged spectrum of each component,
              in units of its own robust noise; candidates > K_MEAN.
5  Route O    intermittent RFI: runs of >= MIN_RUN consecutive spectra
              (0.30 s, as the ON/OFF cleaning) above Z_HIT, on the narrow
              component at 1 and 7 channels (matched filters) and on the broad
              component.  The noise rate of runs comes from the NEGATIVE tail
              (z < -Z_HIT) of the same block; a channel is a candidate when its
              number of runs is improbable under that rate (Poisson, family-wise
              false-alarm ALPHA_OCC over all channels and tests).
6  Features   candidates -> contiguous runs -> support (profile > EDGE_SIGMA,
              <= +/- MAX_HALF_MHZ) -> split at valleys >= PROM_SIGMA deep and
              below half the weaker maximum -> f_ref = strongest channel,
              window = B99 edges (0.5-99.5 % power, ITU-R SM.328).
              An O feature whose f_ref is inside an M window of the same scale
              is the same emitter (M feature marked route 'both').
7  ON/OFF     calibrated test of ``peak_power_timeseries`` (alpha = 1e-3 per
              spectrum), on the component of the feature; final window = B99
              edges of the mean ACTIVE spectrum; test repeated.
8  Metrics    fc, B99, FWHM, B10/20/30, RBW, A, S on the excess over the local
              continuum (the same excess that the ON/OFF test uses):
              - in every active spectrum -> per peak the median and the CV
                (variability in time);
              - once on the mean of the active spectra (<metric>_mean_active,
                the shape of the emission at high S/N; no time bins).
              Peaks never active: one measurement on the time-mean spectrum.
              'unresolved' = FWHM of the mean active spectrum < 2 channels.
              'low_reliability' peaks (band roll-off, noise < 20 % of the band
              median) stay in the catalogue but are excluded from occupancy
              statistics.  Stable broad humps that are not significant above
              the bandpass structure of the broad component are not catalogued.

detection_level (kept for the downstream notebooks)
    'high'  detected in the time-averaged spectrum (route M or both)
    'low'   detected only in individual spectra (route O)
"""

from __future__ import annotations

import glob
import multiprocessing as mp
import os
import warnings
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from scipy import stats
from scipy.ndimage import median_filter, uniform_filter1d
from scipy.signal import find_peaks, peak_widths

import peak_power_timeseries as ppt
import temporal_variability as tv
from rfi_pipeline import _compute_b99, characterise_peak

# ── parameters (in noise units, identical for every observation) ────────────
OBSERVATIONS = ['EDD_2023-03-11T14_58_01', 'EDD_2023-04-18T18_40_20',
                'EDD_2023-07-14T07_22_49', 'EDD_2023-08-07T15_07_54']
SCANS_USED = ('000', '001')          # azimuth + elevation; nod scans excluded
SCALE_CH = 61                        # narrow/broad separation: running median of 61 channels (1.6 MHz)
NARROW_BLOCK = 1024                  # noise blocks of the narrow component [channels]
BROAD_BLOCK = 4096                   # noise blocks of the broad component (wider: robust to wide emissions)
CONT_WINDOW = 2001                   # running median removing the baseline of the broad time mean
K_MEAN = 5.0                         # route M threshold [sigma of the time mean]
Z_HIT = 5.0                          # route O per-spectrum threshold [sigma]
MIN_RUN = 2                          # route O: consecutive spectra (0.30 s = min_on_s)
NARROW_FILTERS = (1, 7)              # route O matched filters on the narrow component [channels]
ALPHA_OCC = 0.01                     # route O: family-wise false-alarm over all channels and tests
EDGE_SIGMA = 1.0                     # support ends where the profile drops to 1 sigma
PROM_SIGMA = 3.0                     # separate emitters: valley >= 3 sigma deep ...
VALLEY_FRAC = 0.5                    # ... and below half of the weaker maximum
GAP_MERGE = 3                        # candidate runs closer than this [channels] are one run
MAX_HALF_MHZ = 15.0                  # cap on the half-width of a support
MIN_CHANNELS = 3                     # minimum window width
EDGE_GUARD = SCALE_CH // 2           # channels ignored at each band edge (end effects)
UNRESOLVED_CH = 2                    # FWHM of the mean active spectrum < 2 channels: line not resolved
LOW_NOISE_RATIO = 0.2                # system noise < 20 % of the band median (roll-off): low reliability
METRIC_COLS = ['B99', 'FWHM', 'B10', 'B20', 'B30', 'RBW', 'A', 'S', 'B99_legacy']


def observation_path(observation: str, data_dir: str) -> str:
    hits = [f for f in os.listdir(data_dir) if f.startswith(observation) and f.endswith('.hdf5')]
    if len(hits) != 1:
        raise FileNotFoundError(f'{observation}: {len(hits)} files in {data_dir}')
    return os.path.join(data_dir, hits[0])


def scans_for(path: str) -> list[str]:
    """ND0 scans 000 and 001 (both polarisations)."""
    return [s for s in ppt.list_scans(path) if ppt.scan_number(s) in SCANS_USED]


# ─────────────────────────────────────────────────────────────────────────────
# Step 2  Scale decomposition
# ─────────────────────────────────────────────────────────────────────────────

def _medfilt_rows(x: np.ndarray) -> np.ndarray:
    return median_filter(x, size=(1, SCALE_CH), mode='nearest')


def split_scales(residual: np.ndarray, n_jobs: int = 12) -> tuple[np.ndarray, np.ndarray]:
    """r_broad = running median over SCALE_CH channels of every spectrum; r_narrow = r - r_broad."""
    r = residual.astype(np.float32)
    chunks = np.array_split(r, max(1, n_jobs * 2), axis=0)
    with ProcessPoolExecutor(n_jobs, mp_context=mp.get_context('fork')) as ex:
        rb = np.vstack(list(ex.map(_medfilt_rows, chunks)))
    return r - rb, rb


# ─────────────────────────────────────────────────────────────────────────────
# Steps 3-5  Noise units and detection statistics
# ─────────────────────────────────────────────────────────────────────────────

def _block_sigma(x: np.ndarray, block: int) -> np.ndarray:
    """Robust sigma of a 1-D profile (about its block median), per block, for every channel."""
    s = np.empty(len(x))
    for a in range(0, len(x), block):
        s[a:a + block] = tv.robust_sigma(x[a:a + block])
    s[~(s > 0)] = np.nan
    return s


def _block_centre(x: np.ndarray, block: int) -> np.ndarray:
    out = np.empty(len(x))
    for a in range(0, len(x), block):
        out[a:a + block] = x[a:a + block] - np.nanmedian(x[a:a + block])
    return out


def broad_z(r_broad: np.ndarray) -> np.ndarray:
    """
    Broad component in noise units for the per-spectrum test: the time median of
    every channel (bandpass ripple, AsLS offset and persistent emission, which
    route M handles) is removed, then each spectrum is scaled per BROAD_BLOCK.
    """
    d = r_broad - np.median(r_broad, axis=0, keepdims=True)
    z, _, _ = ppt.waterfall_snr(d, BROAD_BLOCK)
    return z


def mean_significance_narrow(z_n: np.ndarray) -> np.ndarray:
    m = np.nanmean(z_n, axis=0).astype(float)
    m = _block_centre(m, NARROW_BLOCK)
    return m / _block_sigma(m, NARROW_BLOCK)


def mean_significance_broad(r_broad: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Time mean of the broad component minus its 2001-channel running median, in its own noise units."""
    m = r_broad.mean(axis=0).astype(float)
    q = m - median_filter(m, size=CONT_WINDOW, mode='nearest')
    return q / _block_sigma(q, BROAD_BLOCK), q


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


def occupancy_test(z: np.ndarray, block: int, alpha_ch: float) -> dict:
    """
    Route O on one array of z: runs of >= MIN_RUN spectra with z > Z_HIT,
    against the rate of runs with z < -Z_HIT in the same block (noise reference).
    """
    n_t, n_f = z.shape
    n_pos, in_run = _runs_at_least(z > Z_HIT, MIN_RUN)
    n_neg, _ = _runs_at_least(z < -Z_HIT, MIN_RUN)
    lam_floor = (n_t - MIN_RUN + 1) * stats.norm.sf(Z_HIT) ** MIN_RUN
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


# ─────────────────────────────────────────────────────────────────────────────
# Step 6  Features
# ─────────────────────────────────────────────────────────────────────────────

def _merged_runs(flag: np.ndarray, gap: int = GAP_MERGE) -> list[tuple[int, int]]:
    s, e = tv.find_runs(flag)
    runs = []
    for a, b in zip(s, e):
        if runs and a - runs[-1][1] - 1 <= gap:
            runs[-1] = (runs[-1][0], int(b))
        else:
            runs.append((int(a), int(b)))
    return runs


def _support(s: np.ndarray, a0: int, b0: int, cap: int) -> tuple[int, int]:
    """Walk out from the run [a0, b0] while the significance profile s > EDGE_SIGMA."""
    c = a0 + int(np.nanargmax(s[a0:b0 + 1]))
    lo, hi = a0, b0
    while lo > 0 and c - lo < cap and s[lo - 1] > EDGE_SIGMA:
        lo -= 1
    while hi < len(s) - 1 and hi - c < cap and s[hi + 1] > EDGE_SIGMA:
        hi += 1
    return lo, hi


def _merge_overlapping(spans: list[tuple[int, int]]) -> list[tuple[int, int]]:
    out = []
    for lo, hi in sorted(spans):
        if out and lo <= out[-1][1] + 1:
            out[-1] = (out[-1][0], max(out[-1][1], hi))
        else:
            out.append((lo, hi))
    return out


def _split(s: np.ndarray, lo: int, hi: int, min_height: float) -> list[tuple[int, int]]:
    """
    Separate emitters inside a support: maxima >= min_height with a valley at
    least PROM_SIGMA deep and below VALLEY_FRAC of the weaker maximum.
    """
    seg = np.nan_to_num(s[lo:hi + 1], nan=0.0)
    pad = float(seg.min()) - 1.0                             # a maximum at the support edge still counts
    pk, _ = find_peaks(np.r_[pad, seg, pad], height=min_height, prominence=PROM_SIGMA)
    pk = pk - 1
    if len(pk) <= 1:
        return [(lo, hi)]
    keep, cuts = [pk[0]], []
    for p in pk[1:]:
        v = keep[-1] + int(np.argmin(seg[keep[-1]:p + 1]))
        weaker = min(seg[keep[-1]], seg[p])
        if weaker - seg[v] >= PROM_SIGMA and seg[v] < VALLEY_FRAC * weaker:
            cuts.append(v)
            keep.append(p)
        elif seg[p] > seg[keep[-1]]:
            keep[-1] = p                                     # same emitter: follow the stronger maximum
    edges = [lo - 1] + [lo + c for c in cuts] + [hi + 1]     # valley channels belong to no segment
    return [(edges[i] + 1, edges[i + 1] - 1) for i in range(len(edges) - 1)]


def _feature(freq: np.ndarray, power: np.ndarray, sig: np.ndarray, a: int, b: int,
             route: str, scale: str, extra: dict) -> dict | None:
    if b < a:
        return None
    c = a + int(np.nanargmax(power[a:b + 1]))
    f_ref = float(freq[c])
    lo, hi, b99 = _compute_b99(freq, power, a, b)
    if np.isfinite(lo) and np.isfinite(hi):
        wa, wb = ppt._window(freq, min(lo, f_ref), max(hi, f_ref), f_ref, MIN_CHANNELS)
    else:
        wa, wb = ppt._window(freq, f_ref, f_ref, f_ref, MIN_CHANNELS)
    return {'f_ref_khz': f_ref, 'start_index': wa, 'end_index': wb,
            'B99_khz': max(0.0, b99) if np.isfinite(b99) else 0.0,
            'support_start_index': a, 'support_end_index': b, 'peak_sigma': float(np.nanmax(sig[a:b + 1])),
            'detection_route': route, 'scale': scale, **extra}


def _mean_features(sM: np.ndarray, power: np.ndarray, freq: np.ndarray, cap: int, scale: str,
                   n_t: int) -> list[dict]:
    spans = _merge_overlapping([_support(sM, a, b, cap) for a, b in _merged_runs(sM > K_MEAN)])
    rows = []
    for lo, hi in spans:
        for a, b in _split(sM, lo, hi, K_MEAN):
            r = _feature(freq, power, sM, a, b, 'mean', scale,
                         {'snr_time_mean': float(np.nanmax(sM[a:b + 1])), 'occ_runs': 0,
                          'occ_pct_time': np.nan, 'n_profile_spectra': n_t, 'occ_filter_ch': 0})
            if r:
                rows.append(r)
    return rows


def _occupancy_features(occ: dict, z: np.ndarray, x: np.ndarray, sM: np.ndarray, freq: np.ndarray,
                        cap: int, block: int, scale: str, filt: int) -> list[dict]:
    """Route O features of one test; profile = mean over the spectra in which the feature fires."""
    n_f = z.shape[1]
    rows = []
    for a0, b0 in _merged_runs(occ['flag']):
        on = occ['in_run'][:, a0:b0 + 1].any(axis=1)
        la, lb = max(0, a0 - cap - block // 2), min(n_f, b0 + cap + block // 2 + 1)
        pz = _block_centre(z[on, la:lb].mean(axis=0).astype(float), block)
        s = np.full(n_f, np.nan)
        s[la:lb] = pz / _block_sigma(pz, block)
        lo, hi = _support(s, a0, b0, cap)
        p_on = np.zeros(n_f)
        p_on[lo:hi + 1] = x[on, lo:hi + 1].mean(axis=0)
        for a, b in _split(s, lo, hi, K_MEAN):
            r = _feature(freq, p_on, s, a, b, 'occupancy', scale,
                         {'snr_time_mean': float(np.nanmax(sM[a:b + 1])),
                          'occ_runs': int(occ['n_runs'][a:b + 1].max()),
                          'occ_pct_time': 100 * occ['in_run'][:, a:b + 1].any(axis=1).mean(),
                          'n_profile_spectra': int(on.sum()), 'occ_filter_ch': filt})
            if r:
                rows.append(r)
    return rows


def _merge_routes(m_rows: list[dict], o_rows: list[dict], freq: np.ndarray) -> list[dict]:
    """O feature with f_ref inside an M window (same scale) = same emitter; O duplicates: keep the strongest."""
    kept = []
    for r in sorted(o_rows, key=lambda d: -d['peak_sigma']):
        c = int(np.searchsorted(freq, r['f_ref_khz']))
        # same emitter: f_ref inside the extent (support) of an M emission
        hit = [m for m in m_rows if m['support_start_index'] <= c <= m['support_end_index']]
        for m in hit:
            m['detection_route'] = 'both'
            m['occ_runs'] = max(m['occ_runs'], r['occ_runs'])
            m['occ_pct_time'] = np.nanmax([m['occ_pct_time'], r['occ_pct_time']])
            m['occ_filter_ch'] = m['occ_filter_ch'] or r['occ_filter_ch']
        if hit or any(k['support_start_index'] <= c <= k['support_end_index'] for k in kept):
            continue
        kept.append(r)
    return m_rows + kept


def _edge_guard(rows: list[dict], n_f: int) -> list[dict]:
    """Drop features within EDGE_GUARD channels of the band edges (AsLS and running-median end effects)."""
    return [r for r in rows if r['support_start_index'] >= EDGE_GUARD and r['support_end_index'] < n_f - EDGE_GUARD]


def build_catalogue(r_n: np.ndarray, r_b: np.ndarray, freq_khz: np.ndarray, scan_name: str,
                    observation: str, noise_ratio: np.ndarray, return_stats: bool = False):
    """Unified catalogue of one scan (steps 3-6).  Window = B99 edges of the detection profile."""
    n_t, n_f = r_n.shape
    cap = int(round(MAX_HALF_MHZ * 1e3 / np.median(np.diff(freq_khz))))
    n_tests = len(NARROW_FILTERS) + 1
    alpha_ch = ALPHA_OCC / (n_f * n_tests)

    # narrow component ---------------------------------------------------------
    z_n, _, _ = ppt.waterfall_snr(r_n, NARROW_BLOCK)
    sMn = mean_significance_narrow(z_n)
    rows_n = _mean_features(sMn, r_n.mean(axis=0), freq_khz, cap, 'narrow', n_t)
    o_n, occ_stats = [], {}
    for k in NARROW_FILTERS:
        zk = z_n if k == 1 else (uniform_filter1d(z_n, k, axis=1) * np.sqrt(k)).astype(np.float32)
        occ = occupancy_test(zk, NARROW_BLOCK, alpha_ch)
        o_n += _occupancy_features(occ, z_n, r_n, sMn, freq_khz, cap, NARROW_BLOCK, 'narrow', k)
        occ_stats[f'narrow_k{k}'] = occ
        del zk
    rows_n = _merge_routes(rows_n, o_n, freq_khz)
    del z_n

    # broad component ----------------------------------------------------------
    sMb, q_b = mean_significance_broad(r_b)
    pow_b = np.zeros(n_f)
    rows_b = _mean_features(sMb, q_b, freq_khz, cap, 'broad', n_t)
    z_b = broad_z(r_b)
    occ = occupancy_test(z_b, BROAD_BLOCK, alpha_ch)
    x_b = r_b - np.median(r_b, axis=0, keepdims=True)
    o_b = _occupancy_features(occ, z_b, x_b, sMb, freq_khz, cap, BROAD_BLOCK, 'broad', SCALE_CH)
    occ_stats['broad'] = occ
    rows_b = _merge_routes(rows_b, o_b, freq_khz)
    del z_b, x_b, pow_b

    rows = sorted(_edge_guard(rows_n + rows_b, n_f), key=lambda r: (r['f_ref_khz'], r['scale']))
    for i, r in enumerate(rows):
        c = int(np.searchsorted(freq_khz, r['f_ref_khz']))
        r.update({'scan': scan_name, 'feature_id': f'{scan_name}_peak{i}',
                  'feature_key': f'{observation}__{scan_name}_peak{i}',
                  'detection_level': 'low' if r['detection_route'] == 'occupancy' else 'high',
                  'service': ppt.assign_band(r['f_ref_khz']),
                  'window_source': 'unified: B99 edges of the detection profile',
                  'noise_ratio': float(noise_ratio[min(c, n_f - 1)]),
                  'low_reliability': bool(noise_ratio[min(c, n_f - 1)] < LOW_NOISE_RATIO)})
    cols = ppt.CATALOGUE_COLUMNS + ['scale', 'detection_route', 'B99_khz', 'support_start_index',
                                    'support_end_index', 'peak_sigma', 'snr_time_mean', 'occ_runs',
                                    'occ_pct_time', 'occ_filter_ch', 'n_profile_spectra', 'noise_ratio',
                                    'low_reliability']
    cat = pd.DataFrame(rows, columns=cols)
    if return_stats:
        st = {'sM_narrow': sMn, 'sM_broad': sMb}
        for k, o in occ_stats.items():
            st[f'n_runs_{k}'], st[f'm_crit_{k}'], st[f'lambda0_{k}'] = o['n_runs'], o['m_crit'], o['lambda0']
        return cat, st
    return cat


# ─────────────────────────────────────────────────────────────────────────────
# Step 8  Metrics at native cadence
# ─────────────────────────────────────────────────────────────────────────────

def _metrics_one(freq: np.ndarray, e: np.ndarray, a: int, b: int, mask: np.ndarray) -> dict:
    seg = e[a:b + 1]
    k = int(np.argmax(seg))
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')                      # zero width when the maximum is at the window edge
        w = peak_widths(seg, [k], rel_height=0.5)[0][0] if b > a else 1.0
    fwhm = float(max(w, 1.0) * np.median(np.diff(freq)))
    m = characterise_peak(freq, e, a + k, a, b, fwhm=fwhm, exclude_mask=mask)
    m['FWHM'] = fwhm
    # B99 with the interpolated ITU-R SM.328 estimator (bin edges, interpolation
    # inside the crossing channel; bandwidth_characterisation_notes.md, sec. 5/7):
    # the legacy estimator is ~1 channel too small and gives 0 for 1-channel lines
    m['B99_legacy'] = m['B99']
    m['B99'] = float(tv.b99_itu(freq, e, a, b)[2])
    m['RBW'] = m['B99'] / fwhm if fwhm > 0 else np.nan
    return m


def _cv(x: pd.Series) -> float:
    x = x.dropna()
    return float(x.std() / abs(x.mean())) if len(x) > 1 and x.mean() != 0 else np.nan


def spectrum_metrics(comp: np.ndarray, freq_khz: np.ndarray, cat: pd.DataFrame, ts: pd.DataFrame,
                     exclude: np.ndarray, cfg: tv.AnalysisConfig) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Metrics of every peak of one scale in every ACTIVE spectrum.  The spectrum
    used is the excess over the local continuum (the line through the flank
    medians), exactly as in the ON/OFF test.
    """
    mask = np.zeros(comp.shape[1], bool)
    for a, b in zip(cat['start_index'], cat['end_index']):
        mask[a:b + 1] = True
    ch = np.arange(comp.shape[1])
    per_t, per_peak = [], []
    for r in cat.itertuples():
        a, b = int(r.start_index), int(r.end_index)
        cont = tv.local_continuum(comp, a, b, exclude, cfg.noise_guard, cfg.noise_flank)
        lo, hi = max(0, a - 200), min(comp.shape[1], b + 201)          # local piece: metrics + SNR noise windows
        line = cont['level'][:, None] + cont['slope'][:, None] * (ch[None, lo:hi] - cont['centre'])
        e_loc = comp[:, lo:hi] - line
        f_loc, m_loc = freq_khz[lo:hi], mask[lo:hi]
        d = ts[ts['peak_id'] == r.feature_id]
        act = d['active'].to_numpy(bool)
        recs = []
        for t in np.flatnonzero(act):
            m = _metrics_one(f_loc, e_loc[t], a - lo, b - lo, m_loc)
            m.update({'peak_id': r.feature_id, 't_rel_s': float(d['t_rel_s'].iloc[t]),
                      'row_index': int(d['row_index'].iloc[t]), 'snr_int': float(d['snr_int'].iloc[t])})
            recs.append(m)
        # shape of the emission: one measurement on the mean of the active spectra
        # (high S/N; no time bins), or on the time mean when the peak is never active
        prof = e_loc[act].mean(axis=0) if act.any() else e_loc.mean(axis=0)
        mp = _metrics_one(f_loc, prof, a - lo, b - lo, m_loc)
        shape = {f'{c}_mean_active': float(mp[c]) for c in METRIC_COLS}
        if recs:
            mt = pd.DataFrame(recs)
            per_t.append(mt)
            src = 'active spectra'
            agg = {c: float(mt[c].median()) for c in METRIC_COLS}
            cvs = {f'{c}_cv': _cv(mt[c]) for c in METRIC_COLS}
            fc_std = float(mt['fc'].std()) if len(mt) > 1 else np.nan
            fc = float(mt['fc'].median())
        else:
            src = 'time mean (never active)'
            agg = {c: shape[f'{c}_mean_active'] for c in METRIC_COLS}
            cvs = {f'{c}_cv': np.nan for c in METRIC_COLS}
            fc_std, fc = np.nan, float(mp['fc'])
        dch = float(np.median(np.diff(freq_khz)))
        per_peak.append({'feature_id': r.feature_id, 'n_active': int(act.sum()), 'fc': fc, 'fc_std': fc_std,
                         **agg, **cvs, **shape,
                         'unresolved': bool(shape['FWHM_mean_active'] < UNRESOLVED_CH * dch),
                         'metric_source': src,
                         'snr_int_active_median': float(d.loc[act, 'snr_int'].median()) if act.any() else np.nan})
    return (pd.concat(per_t, ignore_index=True) if per_t else pd.DataFrame()), pd.DataFrame(per_peak)


# ─────────────────────────────────────────────────────────────────────────────
# Per-peak table in the format of metrics_per_peak_master.csv
# ─────────────────────────────────────────────────────────────────────────────

SCAN_TYPES = {'000': 'Azimuth-Scan', '001': 'Elevation-Scan'}
POLARIZATIONS = {'P0': 'Horizontal', 'P1': 'Vertical'}


def master_rows(observation: str, scan: str, cat: pd.DataFrame, summary: pd.DataFrame,
                pk: pd.DataFrame) -> pd.DataFrame:
    name = scan.replace('/', '_')
    num, pol = ppt.scan_number(scan), name.split('_')[2]
    df = cat.merge(pk, on='feature_id').merge(
        summary[['peak_id', 'duty_cycle', 'temporal_class', 'f_lo_MHz', 'f_hi_MHz', 'n_channels']]
        .rename(columns={'peak_id': 'feature_id'}), on='feature_id', how='left')
    dt = pd.to_datetime(observation, format='EDD_%Y-%m-%dT%H_%M_%S')
    out = pd.DataFrame({
        'master_uid': observation + '__' + df['feature_id'], 'obs_datetime': dt,
        'obs_date': dt.date(), 'obs_hour': dt.hour,
        'observation': observation, 'scan_id': name, 'scan_number': int(num), 'pol_code': pol,
        'noise_diode': 0, 'peak_uid': df['feature_id'], 'peak_group': np.arange(len(df)), 'scan': scan,
        'scan_type': SCAN_TYPES.get(num, num), 'polarization': POLARIZATIONS.get(pol, pol),
        'f_ref_kHz': df['f_ref_khz'], 'f_ref_MHz': df['f_ref_khz'] / 1e3, 'band': df['service'],
        'is_gap': df['service'].str.startswith('Gap:'), 'detection_level': df['detection_level'],
        'n_bins': df['n_active'], 'has_variability': df['n_active'] > 1, 'fc_std': df['fc_std'],
        **{c: df[c] for c in METRIC_COLS}, **{f'{c}_cv': df[f'{c}_cv'] for c in METRIC_COLS},
        # extras of the unified catalogue
        **{f'{c}_mean_active': df[f'{c}_mean_active'] for c in METRIC_COLS},
        'unresolved': df['unresolved'],
        'scale': df['scale'], 'detection_route': df['detection_route'], 'n_active': df['n_active'],
        'metric_source': df['metric_source'], 'duty_cycle': df['duty_cycle'],
        'temporal_class': df['temporal_class'], 'window_lo_MHz': df['f_lo_MHz'],
        'window_hi_MHz': df['f_hi_MHz'], 'window_channels': df['n_channels'],
        'snr_time_mean': df['snr_time_mean'], 'occ_runs': df['occ_runs'], 'occ_pct_time': df['occ_pct_time'],
        'snr_int_active_median': df['snr_int_active_median'], 'noise_ratio': df['noise_ratio'],
        'low_reliability': df['low_reliability'],
    })
    return out


# ─────────────────────────────────────────────────────────────────────────────
# Driver
# ─────────────────────────────────────────────────────────────────────────────

def _timeseries_one_scale(sd, comp, cat, frac, in_transit, cfg):
    """ON/OFF pass 1, B99-edge windows, pass 2 - for the peaks of one scale on its component."""
    if cat.empty:
        return cat, pd.DataFrame(), pd.DataFrame(), pd.DataFrame(), np.zeros(comp.shape[1], bool)
    cat = ppt.flag_overlaps(cat)
    exclude = tv.build_exclusion_mask(comp.shape[1], cat, cfg.exclusion_pad, frac)
    ts, summary, events = ppt.peak_power_timeseries(sd, comp, cat, exclude, in_transit, cfg)
    cat = ppt.flag_overlaps(ppt.refine_windows_b99(cat, comp, sd.freq_khz, ts, sd.row_index))
    exclude = tv.build_exclusion_mask(comp.shape[1], cat, cfg.exclusion_pad, frac)
    ts, summary, events = ppt.peak_power_timeseries(sd, comp, cat, exclude, in_transit, cfg)
    return cat, ts, summary, events, exclude


def run_scan(path: str, scan: str, cfg: tv.AnalysisConfig, out_dir: str, save_waterfall: bool = True) -> dict:
    """Steps 1-8 for one scan; tables written to ``out_dir``/tables."""
    tab = os.path.join(out_dir, 'tables')
    os.makedirs(tab, exist_ok=True)
    sd = tv.load_scan(path, scan, row_start=cfg.row_start, chan_start=cfg.chan_start,
                      chan_stop=cfg.chan_stop, nominal_cadence_s=cfg.nominal_cadence_s)
    bg = tv.background_level(sd, cfg.transit_threshold)
    in_transit = bg['in_transit'].to_numpy()
    baseline = tv.detrend_cube(sd.spectrum, sd.freq_khz, cfg.baseline_method, cfg.n_jobs, **cfg.baseline_kwargs)
    residual = sd.spectrum - baseline
    base_mean = baseline.mean(0)
    del baseline
    if save_waterfall:
        ppt.save_waterfall(os.path.join(out_dir, 'waterfall'), sd, residual, in_transit)

    # system-noise level per channel relative to the band (band roll-off flag)
    _, sig, _ = ppt.waterfall_snr(residual, NARROW_BLOCK)
    nr_blk = np.nanmedian(sig, axis=0) / np.nanmedian(sig)
    noise_ratio = np.repeat(nr_blk, NARROW_BLOCK)[:residual.shape[1]]

    r_n, r_b = split_scales(residual, cfg.n_jobs)
    del residual
    cat, st = build_catalogue(r_n, r_b, sd.freq_khz, sd.name, sd.observation, noise_ratio, return_stats=True)
    np.savez_compressed(os.path.join(tab, f'detection_stats_{sd.name}.npz'), freq_khz=sd.freq_khz,
                        noise_ratio=noise_ratio.astype(np.float32),
                        **{k: (v.astype(np.float32) if v.dtype.kind == 'f' else v) for k, v in st.items()})

    out = {'catalogue': [], 'timeseries': [], 'summary': [], 'events': [], 'metrics_per_spectrum': [],
           'metrics_per_peak': []}
    for scale, comp in (('narrow', r_n), ('broad', r_b)):
        sub = cat[cat['scale'] == scale].reset_index(drop=True)
        frac = comp.mean(0) / base_mean
        sub, ts, summary, events, exclude = _timeseries_one_scale(sd, comp, sub, frac, in_transit, cfg)
        if sub.empty:
            continue
        per_t, per_peak = spectrum_metrics(comp, sd.freq_khz, sub, ts, exclude, cfg)
        for k, v in (('catalogue', sub), ('timeseries', ts), ('summary', summary), ('events', events),
                     ('metrics_per_spectrum', per_t),
                     ('metrics_per_peak', master_rows(sd.observation, scan, sub, summary, per_peak))):
            out[k].append(v)
    out = {k: pd.concat(v, ignore_index=True) if v else pd.DataFrame() for k, v in out.items()}
    # scale label on the time-series tables (downstream notebooks group by peak)
    sc = out['catalogue'].set_index('feature_id')['scale']
    for k in ('timeseries', 'summary'):
        out[k].insert(out[k].columns.get_loc('detection_level') + 1, 'scale', out[k]['peak_id'].map(sc))
    names = {'timeseries': 'power_timeseries', 'summary': 'summary', 'events': 'events', 'catalogue': 'catalogue',
             'metrics_per_spectrum': 'metrics_per_spectrum', 'metrics_per_peak': 'metrics_per_peak'}
    for k, fname in names.items():
        out[k].to_csv(os.path.join(tab, f'{fname}_{sd.name}.csv'), index=False)
    out.update({'n_spectra': r_n.shape[0], 'cadence': sd.cadence})
    return out


def run_observation(observation: str, data_dir: str, base_dir: str = '.', n_jobs: int | None = None,
                    scans: list[str] | None = None) -> pd.DataFrame:
    """All selected scans of one observation -> <obs>/unified_catalogue/ ; returns the per-peak table."""
    path = observation_path(observation, data_dir)
    cfg = tv.AnalysisConfig(n_jobs=n_jobs or min(24, os.cpu_count()))
    out_dir = os.path.join(base_dir, observation, 'unified_catalogue')
    os.makedirs(out_dir, exist_ok=True)
    cfg.to_json(os.path.join(out_dir, 'analysis_config.json'))
    frames = []
    for scan in scans or scans_for(path):
        r = run_scan(path, scan, cfg, out_dir)
        c = r['catalogue']
        print(f"{scan}: {len(c)} peaks  narrow {(c['scale'] == 'narrow').sum()} / broad {(c['scale'] == 'broad').sum()}"
              f"  routes {c['detection_route'].value_counts().to_dict()}  "
              f"{r['n_spectra']} spectra at {r['cadence']:.3f} s", flush=True)
        frames.append(r['metrics_per_peak'])
    out = pd.concat(frames, ignore_index=True)
    out.to_csv(os.path.join(out_dir, f'metrics_per_peak_unified_{observation}.csv'), index=False)
    return out


def build_master(base_dir: str = '.', observations=OBSERVATIONS,
                 out_name: str = 'metrics_per_peak_master_v2.csv') -> pd.DataFrame:
    """
    The v2 master table, read by the bandwidth / service notebooks.

    Column meaning (same names as the v1 master, so the notebooks run unchanged):
      B99, FWHM, B10, B20, B30, RBW, A, S
              shape of the emission = one measurement on the mean of its active
              spectra (<metric>_mean_active); B99 = interpolated ITU estimator
      <m>_cv  variability in time = CV over the individual active spectra
      fc_std, S_std   std over the active spectra
      n_bins  number of active spectra (v1: number of 6-spectrum time bins)
      <m>_spec_median median over the individual active spectra
      B99_legacy      B99 with the v1 (legacy) estimator, for comparison
      resolved        FWHM >= 2 channels;  low_reliability  band roll-off (excluded from statistics)
    """
    frames = []
    for o in observations:
        d = pd.read_csv(os.path.join(base_dir, o, 'unified_catalogue', f'metrics_per_peak_unified_{o}.csv'))
        sp = pd.concat([pd.read_csv(f, usecols=['peak_id', 'S'])
                        for f in sorted(glob.glob(os.path.join(base_dir, o, 'unified_catalogue', 'tables',
                                                                'metrics_per_spectrum_scan_*.csv')))])
        s_std = sp.groupby('peak_id')['S'].std()
        d['S_std'] = d['peak_uid'].map(s_std)
        frames.append(d)
    m = pd.concat(frames, ignore_index=True)
    assert m['master_uid'].is_unique
    for c in METRIC_COLS:
        m[f'{c}_spec_median'] = m[c]
        m[c] = m[f'{c}_mean_active']
    m['resolved'] = ~m['unresolved'].astype(bool)
    m = m.drop(columns=[f'{c}_mean_active' for c in METRIC_COLS])
    m.to_csv(os.path.join(base_dir, out_name), index=False)
    return m


def load_master_v2(path: str = 'metrics_per_peak_master_v2.csv', reliable_only: bool = True) -> pd.DataFrame:
    """
    v2 master with the dtypes of master_dataframe.ipynb (ordered categories) and,
    by default, without the low-reliability peaks of the band roll-off.
    """
    m = pd.read_csv(path, parse_dates=['obs_datetime'])
    if reliable_only:
        m = m[~m['low_reliability'].astype(bool)].reset_index(drop=True)
    band_order = m.groupby('band')['f_ref_MHz'].median().sort_values().index.tolist()
    obs_order = (m[['observation', 'obs_datetime']].drop_duplicates()
                 .sort_values('obs_datetime')['observation'].tolist())
    m['band'] = pd.Categorical(m['band'], categories=band_order, ordered=True)
    m['observation'] = pd.Categorical(m['observation'], categories=obs_order, ordered=True)
    m['detection_level'] = pd.Categorical(m['detection_level'], categories=['low', 'high'], ordered=True)
    for col in ['scan_id', 'scan_type', 'polarization', 'pol_code']:
        m[col] = m[col].astype('category')
    m['obs_date'] = m['obs_datetime'].dt.strftime('%Y-%m-%d')
    return m


if __name__ == '__main__':
    import sys
    obs = sys.argv[1]
    data_dir = sys.argv[2] if len(sys.argv) > 2 else '/home/chavango/Master/DATA/SKAMPI_data'
    n_jobs = int(sys.argv[3]) if len(sys.argv) > 3 else None
    run_observation(obs, data_dir, n_jobs=n_jobs)
