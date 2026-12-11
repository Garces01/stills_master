"""
rfi.isolation
=============
Step 4 - Spectral peak isolation and boundary estimation (methodology Section 4).

Support of each candidate, separation of blended emitters at valleys, f_ref,
B99 windows, reconciliation of the two routes, and the refinement of every
window on the mean of its active spectra.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.signal import find_peaks

from .noise import _block_centre, _block_sigma, robust_sigma
from .metrics import _compute_b99
from .detection import _merged_runs


# from peak_power_timeseries.py
CATALOGUE_COLUMNS = ['scan', 'feature_id', 'feature_key', 'detection_level', 'service',
                     'f_ref_khz', 'start_index', 'end_index', 'window_source']


# from peak_power_timeseries.py
def _window(freq: np.ndarray, f_lo: float, f_hi: float, f_ref: float, min_channels: int) -> tuple[int, int]:
    a = int(np.searchsorted(freq, f_lo, 'left'))
    b = int(np.searchsorted(freq, f_hi, 'right')) - 1
    if b - a + 1 < min_channels:
        c = int(np.argmin(np.abs(freq - f_ref)))
        h = min_channels // 2
        a, b = c - h, c - h + min_channels - 1
    return max(0, a), min(len(freq) - 1, b)


# from peak_power_timeseries.py
DETECT_CONT_WINDOW = 2001     # channels (~53 MHz) of the running median giving the local background


# from peak_power_timeseries.py
DETECT_EDGE_SIGMA = 1.0       # a window ends where the excess falls to this many noise sigma


# from peak_power_timeseries.py
DETECT_MAX_HALF_MHZ = 15.0    # cap on the half-width of the support used for B99 (master B99 <= 12.3 MHz)


# from peak_power_timeseries.py
def flag_overlaps(cat: pd.DataFrame) -> pd.DataFrame:
    """Number of other peaks of the same scan whose channel window overlaps this one."""
    a, b = cat['start_index'].to_numpy(), cat['end_index'].to_numpy()
    ov = (a[:, None] <= b[None, :]) & (a[None, :] <= b[:, None])
    cat = cat.copy()
    cat['n_overlapping_peaks'] = ov.sum(axis=1) - 1
    return cat


# from peak_power_timeseries.py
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


# from peak_power_timeseries.py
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
        sig = float(robust_sigma(q))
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
        sig_s = float(robust_sigma(qs))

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


# ── Step 4 on the detection profile (from unified_catalogue.py) ────────────

def support(s: np.ndarray, a0: int, b0: int, cap: int, edge_sigma: float = 1.0) -> tuple[int, int]:
    """
    Support of a candidate run [a0, b0] (Section 4.2): walk outward from the run
    while the significance profile s > ``edge_sigma``, at most ``cap`` channels
    from the strongest channel.
    """
    c = a0 + int(np.nanargmax(s[a0:b0 + 1]))
    lo, hi = a0, b0
    while lo > 0 and c - lo < cap and s[lo - 1] > edge_sigma:
        lo -= 1
    while hi < len(s) - 1 and hi - c < cap and s[hi + 1] > edge_sigma:
        hi += 1
    return lo, hi


def merge_overlapping(spans: list[tuple[int, int]]) -> list[tuple[int, int]]:
    """Supports that overlap or touch become one."""
    out = []
    for lo, hi in sorted(spans):
        if out and lo <= out[-1][1] + 1:
            out[-1] = (out[-1][0], max(out[-1][1], hi))
        else:
            out.append((lo, hi))
    return out


def split_emitters(s: np.ndarray, lo: int, hi: int, min_height: float, prom_sigma: float = 3.0,
                   valley_frac: float = 0.5) -> list[tuple[int, int]]:
    """
    Separate emitters inside a support (Section 4.3): maxima >= ``min_height``
    with a valley at least ``prom_sigma`` deep and below ``valley_frac`` of the
    weaker maximum.  The valley channel belongs to no segment.
    """
    seg = np.nan_to_num(s[lo:hi + 1], nan=0.0)
    pad = float(seg.min()) - 1.0                             # a maximum at the support edge still counts
    pk, _ = find_peaks(np.r_[pad, seg, pad], height=min_height, prominence=prom_sigma)
    pk = pk - 1
    if len(pk) <= 1:
        return [(lo, hi)]
    keep, cuts = [pk[0]], []
    for p in pk[1:]:
        v = keep[-1] + int(np.argmin(seg[keep[-1]:p + 1]))
        weaker = min(seg[keep[-1]], seg[p])
        if weaker - seg[v] >= prom_sigma and seg[v] < valley_frac * weaker:
            cuts.append(v)
            keep.append(p)
        elif seg[p] > seg[keep[-1]]:
            keep[-1] = p                                     # same emitter: follow the stronger maximum
    edges = [lo - 1] + [lo + c for c in cuts] + [hi + 1]     # valley channels belong to no segment
    return [(edges[i] + 1, edges[i + 1] - 1) for i in range(len(edges) - 1)]


def make_feature(freq: np.ndarray, power: np.ndarray, sig: np.ndarray, a: int, b: int,
                 route: str, scale: str, extra: dict, min_channels: int = 3) -> dict | None:
    """
    One catalogue row for the segment [a, b] (Section 4.4): f_ref = strongest
    channel of ``power``; first window = B99 edges of ``power`` in the segment,
    at least ``min_channels`` wide and containing f_ref.
    """
    if b < a:
        return None
    c = a + int(np.nanargmax(power[a:b + 1]))
    f_ref = float(freq[c])
    lo, hi, b99 = _compute_b99(freq, power, a, b)
    if np.isfinite(lo) and np.isfinite(hi):
        wa, wb = _window(freq, min(lo, f_ref), max(hi, f_ref), f_ref, min_channels)
    else:
        wa, wb = _window(freq, f_ref, f_ref, f_ref, min_channels)
    return {'f_ref_khz': f_ref, 'start_index': wa, 'end_index': wb,
            'B99_khz': max(0.0, b99) if np.isfinite(b99) else 0.0,
            'support_start_index': a, 'support_end_index': b, 'peak_sigma': float(np.nanmax(sig[a:b + 1])),
            'detection_route': route, 'scale': scale, **extra}


def mean_features(sM: np.ndarray, power: np.ndarray, freq: np.ndarray, cap: int, scale: str,
                  n_t: int, cfg) -> list[dict]:
    """Route M features of one component: candidates s_M > k_mean -> support -> split -> rows."""
    runs = _merged_runs(sM > cfg.k_mean, cfg.gap_merge)
    spans = merge_overlapping([support(sM, a, b, cap, cfg.edge_sigma) for a, b in runs])
    rows = []
    for lo, hi in spans:
        for a, b in split_emitters(sM, lo, hi, cfg.k_mean, cfg.prom_sigma, cfg.valley_frac):
            r = make_feature(freq, power, sM, a, b, 'mean', scale,
                             {'snr_time_mean': float(np.nanmax(sM[a:b + 1])), 'occ_runs': 0,
                              'occ_pct_time': np.nan, 'n_profile_spectra': n_t, 'occ_filter_ch': 0},
                             cfg.min_channels)
            if r:
                rows.append(r)
    return rows


def occupancy_features(occ: dict, z: np.ndarray, x: np.ndarray, sM: np.ndarray, freq: np.ndarray,
                       cap: int, block: int, scale: str, filt: int, cfg) -> list[dict]:
    """
    Route O features of one test (Section 4.1): the profile is the mean of z over
    the spectra in which the feature fires, in its own noise units per block.
    """
    n_f = z.shape[1]
    rows = []
    for a0, b0 in _merged_runs(occ['flag'], cfg.gap_merge):
        on = occ['in_run'][:, a0:b0 + 1].any(axis=1)
        la, lb = max(0, a0 - cap - block // 2), min(n_f, b0 + cap + block // 2 + 1)
        pz = _block_centre(z[on, la:lb].mean(axis=0).astype(float), block)
        s = np.full(n_f, np.nan)
        s[la:lb] = pz / _block_sigma(pz, block)
        lo, hi = support(s, a0, b0, cap, cfg.edge_sigma)
        p_on = np.zeros(n_f)
        p_on[lo:hi + 1] = x[on, lo:hi + 1].mean(axis=0)
        for a, b in split_emitters(s, lo, hi, cfg.k_mean, cfg.prom_sigma, cfg.valley_frac):
            r = make_feature(freq, p_on, s, a, b, 'occupancy', scale,
                             {'snr_time_mean': float(np.nanmax(sM[a:b + 1])),
                              'occ_runs': int(occ['n_runs'][a:b + 1].max()),
                              'occ_pct_time': 100 * occ['in_run'][:, a:b + 1].any(axis=1).mean(),
                              'n_profile_spectra': int(on.sum()), 'occ_filter_ch': filt},
                             cfg.min_channels)
            if r:
                rows.append(r)
    return rows


def merge_routes(m_rows: list[dict], o_rows: list[dict], freq: np.ndarray) -> list[dict]:
    """
    Reconcile the routes (Section 3.4): an O feature with f_ref inside the support
    of an M feature (same component) is the same emitter -> route 'both';
    overlapping O features: keep the strongest.
    """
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


def edge_guard(rows: list[dict], n_f: int, guard: int = 30) -> list[dict]:
    """Drop features within ``guard`` channels of the band edges (AsLS and running-median end effects)."""
    return [r for r in rows if r['support_start_index'] >= guard and r['support_end_index'] < n_f - guard]
