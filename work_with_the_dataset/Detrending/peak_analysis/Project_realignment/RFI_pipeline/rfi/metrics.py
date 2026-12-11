"""
rfi.metrics
===========
Spectral metrics of a peak (methodology Sections 4.5 and 4.7): B99 (ITU-R SM.328),
FWHM, B10/B20/B30, RBW, A, centroid and skewness, per active spectrum and on
the mean of the active spectra.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .config import Config

import numpy as np
import pandas as pd
import warnings
from scipy.signal import peak_widths

from .onoff import local_continuum


# from rfi_pipeline.py
def _compute_b99(freq, power_detrended, start_index, end_index):
    """
    99 % occupied bandwidth (ITU-R SM.328-12 §3.2).

    The occupied bandwidth is the band within which 99 % of the total
    mean power of the emission is contained; 0.5 % is excluded on each
    side by integrating the cumulative power distribution.
    """
    f   = freq [start_index : end_index + 1]
    p   = np.maximum(power_detrended[start_index : end_index + 1], 0.0)
    total = p.sum()
    if total <= 0 or len(p) < 3:
        return np.nan, np.nan, np.nan

    cum   = np.cumsum(p)
    lo_thr = 0.005 * total
    hi_thr = 0.995 * total

    i_lo = np.searchsorted(cum, lo_thr, side="left")
    i_hi = np.searchsorted(cum, hi_thr, side="right") - 1

    i_lo = max(0, min(i_lo, len(f) - 1))
    i_hi = max(0, min(i_hi, len(f) - 1))

    f_lo = float(f[i_lo])
    f_hi = float(f[i_hi])
    return f_lo, f_hi, float(f_hi - f_lo)


# from rfi_pipeline.py
def _compute_xdb(freq, power_detrended, peak_index, start_index, end_index,
                 levels=(10, 20, 30)):
    """
    x-dB bandwidths on the LINEAR power spectrum.

    Threshold at level N:  target = peak × 10^(−N/10)
    (Same physical crossing as the dB scale without any conversion.)
    """
    p         = np.asarray(power_detrended, dtype=float)
    peak_val  = float(p[peak_index])
    f         = np.asarray(freq, dtype=float)
    results   = {}

    if peak_val <= 0:
        for N in levels:
            results[f"B{N}_start"] = np.nan
            results[f"B{N}_end"]   = np.nan
            results[f"B{N}"]       = np.nan
        return results

    for N in levels:
        target = peak_val * 10.0 ** (-N / 10.0)

        # Walk left
        left = peak_index
        while left > 0 and p[left] > target:
            left -= 1

        # Walk right
        right = peak_index
        while right < len(p) - 1 and p[right] > target:
            right += 1

        left_reached  = p[left]  <= target
        right_reached = p[right] <= target

        if not left_reached or not right_reached:
            f_lo = f_hi = bw = np.nan
        else:
            p0, p1 = p[left],     p[left + 1]
            f0, f1 = f[left],     f[left + 1]
            f_lo   = f0 + (target - p0) * (f1 - f0) / (p1 - p0) if p1 != p0 else (f0 + f1) / 2

            p0, p1 = p[right - 1], p[right]
            f0, f1 = f[right - 1], f[right]
            f_hi   = f0 + (target - p0) * (f1 - f0) / (p1 - p0) if p1 != p0 else (f0 + f1) / 2

            bw = float(f_hi - f_lo)

        results[f"B{N}_start"] = f_lo
        results[f"B{N}_end"]   = f_hi
        results[f"B{N}"]       = bw

    return results


# from rfi_pipeline.py
def _compute_moment_metrics(freq, power_detrended, peak_index,
                            start_index, end_index):
    """
    Power-weighted moment metrics: centroid (fc), skewness (S).
    """
    f  = np.asarray(freq, dtype=float)[start_index : end_index + 1]
    p  = np.maximum(power_detrended[start_index : end_index + 1], 0.0)
    total = p.sum()

    if total <= 0:
        return dict(fc=np.nan, S=np.nan,
                    moment_variance=np.nan, moment_std=np.nan)

    w          = p / total
    fc         = float(np.sum(w * f))
    delta      = f - fc
    mu2        = float(np.sum(w * delta ** 2))
    mu3        = float(np.sum(w * delta ** 3))
    gamma1     = float(mu3 / mu2 ** 1.5) if mu2 > 0 else np.nan
    sigma_spec = float(np.sqrt(mu2))     if mu2 > 0 else np.nan

    return dict(fc=fc, S=gamma1,
                moment_variance=mu2, moment_std=sigma_spec)


# from rfi_pipeline.py
def _compute_local_snr(power_detrended, peak_index, start_index, end_index,
                       noise_window=50, guard=5, exclude_mask=None):
    """
    Local signal-to-noise ratio of one peak.

    The noise is estimated from two flanking windows of ``noise_window``
    channels on each side of the feature, separated from the feature edges
    by ``guard`` channels.  Channels flagged in ``exclude_mask`` (e.g. other
    detected peaks) are dropped.  Noise level and local offset are robust:

        local_median = median(noise channels)
        local_sigma  = 1.4826 × MAD(noise channels)

    Returns
    -------
    dict with
        snr_local       — (peak − local_median) / local_sigma
        snr_integrated  — Σ(p − local_median) over the feature
                          / (local_sigma × √N_feature)
        local_noise_sigma, local_noise_median, n_noise_channels
    """
    p = np.asarray(power_detrended, dtype=float)
    n = len(p)

    lo_a = max(0, start_index - guard - noise_window)
    lo_b = max(0, start_index - guard)
    hi_a = min(n, end_index + guard + 1)
    hi_b = min(n, end_index + guard + 1 + noise_window)
    idx  = np.r_[lo_a:lo_b, hi_a:hi_b]

    if exclude_mask is not None and len(idx):
        idx = idx[~exclude_mask[idx]]

    nan_out = dict(snr_local=np.nan, snr_integrated=np.nan,
                   local_noise_sigma=np.nan, local_noise_median=np.nan,
                   n_noise_channels=int(len(idx)))
    if len(idx) < 10:
        return nan_out

    noise  = p[idx]
    median = float(np.median(noise))
    sigma  = float(1.4826 * np.median(np.abs(noise - median)))
    if sigma <= 0:
        return nan_out

    feature = p[start_index : end_index + 1] - median
    snr_pk  = float((p[peak_index] - median) / sigma)
    snr_int = float(feature.sum() / (sigma * np.sqrt(len(feature))))

    return dict(snr_local=snr_pk, snr_integrated=snr_int,
                local_noise_sigma=sigma, local_noise_median=median,
                n_noise_channels=int(len(idx)))


# from rfi_pipeline.py
def characterise_peak(freq, power_detrended, peak_index,
                      start_index, end_index,
                      levels=(10, 20, 30),
                      noise_window=50, guard=5, exclude_mask=None,
                      fwhm=np.nan):
    """
    Compute the full metric set for one RFI peak.

    Returns a flat dict with keys:
        fc, B99, B99_start, B99_end,
        B10, B20, B30  (and *_start/*_end variants),
        RBW, channel_spacing, A, S,
        snr_local, snr_integrated, local_noise_sigma, local_noise_median,
        n_noise_channels
    """
    freq = np.asarray(freq, dtype=float)
    p    = np.asarray(power_detrended, dtype=float)

    channel_spacing = float(freq[1] - freq[0]) if len(freq) > 1 else np.nan

    # Integrated power (clipped to ≥ 0)
    A = float(np.maximum(p[start_index : end_index + 1], 0.0).sum())

    # B99
    b99_lo, b99_hi, b99 = _compute_b99(freq, p, start_index, end_index)

    # x-dB bandwidths
    xdb = _compute_xdb(freq, p, peak_index, start_index, end_index, levels)

    # Moment metrics (fc, S)
    mom = _compute_moment_metrics(freq, p, peak_index, start_index, end_index)

    # Local SNR
    snr = _compute_local_snr(p, peak_index, start_index, end_index,
                             noise_window=noise_window, guard=guard,
                             exclude_mask=exclude_mask)

    row = {
        "f_peak":     float(freq[peak_index]),
        "fc":         mom["fc"],
        "B99_start":  b99_lo,
        "B99_end":    b99_hi,
        "B99":        b99,
        "RBW":        b99 / fwhm if np.isfinite(fwhm) and fwhm > 0 else np.nan,
        "channel_spacing": channel_spacing,
        "A":          A,
        "S":          mom["S"],
        "moment_std": mom["moment_std"],
    }
    row.update(xdb)   # adds B10_*, B20_*, B30_*
    row.update(snr)   # adds snr_local, snr_integrated, local_noise_*

    return row


# from temporal_variability.py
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


# from unified_catalogue.py
METRIC_COLS = ['B99', 'FWHM', 'B10', 'B20', 'B30', 'RBW', 'A', 'S', 'B99_legacy']


# from unified_catalogue.py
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
    m['B99'] = float(b99_itu(freq, e, a, b)[2])
    m['RBW'] = m['B99'] / fwhm if fwhm > 0 else np.nan
    return m


# from unified_catalogue.py
def _cv(x: pd.Series) -> float:
    x = x.dropna()
    return float(x.std() / abs(x.mean())) if len(x) > 1 and x.mean() != 0 else np.nan


# from unified_catalogue.py
def spectrum_metrics(comp: np.ndarray, freq_khz: np.ndarray, cat: pd.DataFrame, ts: pd.DataFrame,
                     exclude: np.ndarray, cfg: Config) -> tuple[pd.DataFrame, pd.DataFrame]:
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
        cont = local_continuum(comp, a, b, exclude, cfg.noise_guard, cfg.noise_flank)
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
                         'unresolved': bool(shape['FWHM_mean_active'] < cfg.unresolved_channels * dch),
                         'metric_source': src,
                         'snr_int_active_median': float(d.loc[act, 'snr_int'].median()) if act.any() else np.nan})
    return (pd.concat(per_t, ignore_index=True) if per_t else pd.DataFrame()), pd.DataFrame(per_peak)
