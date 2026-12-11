"""
rfi.onoff
=========
Step 5a - Per-spectrum ON/OFF test of every peak (methodology Sections 5.1-5.4).

Local continuum from the noise flanks, integrated and peak SNR, thresholds
calibrated on blank windows, cleaning of the ON/OFF sequence, events and the
temporal class of each peak.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .config import Config

import numpy as np
import pandas as pd
import warnings
from scipy import stats
from scipy.ndimage import binary_dilation

from .noise import find_runs, robust_sigma
from .data import ScanData


# from temporal_variability.py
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


# from temporal_variability.py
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


# from temporal_variability.py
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


# from temporal_variability.py
def continuum_at(cont: dict, channels: np.ndarray) -> np.ndarray:
    """Local continuum (n_t, len(channels)) evaluated at the given channels."""
    return cont['level'][:, None] + cont['slope'][:, None] * (np.asarray(channels)[None, :] - cont['centre'])


# from temporal_variability.py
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


# from temporal_variability.py
def detection_thresholds(alpha: float, n_channels: int) -> tuple[float, float]:
    """
    Gaussian thresholds for the combined detector at total false-alarm ``alpha``.

    Half of alpha goes to each statistic (Bonferroni):
        integrated statistic: one test per spectrum  -> k_int  = Q^-1(alpha / 2)
        peak statistic: maximum of N channels        -> k_peak = Q^-1(alpha / 2N)
    """
    return float(stats.norm.isf(alpha / 2)), float(stats.norm.isf(alpha / (2 * n_channels)))


# from temporal_variability.py
def _window_stats(residual: np.ndarray, start: int, end: int, exclude: np.ndarray,
                  guard: int, flank: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    """Continuum-subtracted excess of a window, plus its sum and max statistics."""
    cont = local_continuum(residual, start, end, exclude, guard, flank)
    ch = np.arange(start, end + 1)
    e = residual[:, start:end + 1].astype(float) - continuum_at(cont, ch)
    return e, e.sum(axis=1), e.max(axis=1), cont


# from temporal_variability.py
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


# from temporal_variability.py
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


# from temporal_variability.py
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


# from temporal_variability.py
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


# from temporal_variability.py
def _stats(x: np.ndarray, prefix: str) -> dict:
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if len(x) == 0:
        return {f'{prefix}_{k}': np.nan for k in ['mean', 'median', 'std', 'cv']}
    mean = x.mean()
    return {f'{prefix}_mean': mean, f'{prefix}_median': float(np.median(x)),
            f'{prefix}_std': x.std(ddof=1) if len(x) > 1 else np.nan,
            f'{prefix}_cv': (x.std(ddof=1) / abs(mean)) if len(x) > 1 and mean != 0 else np.nan}


# from temporal_variability.py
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


# from temporal_variability.py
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


# from peak_power_timeseries.py
def peak_power_timeseries(sd: ScanData, residual: np.ndarray, catalogue: pd.DataFrame,
                          exclude: np.ndarray, in_transit: np.ndarray,
                          cfg: Config) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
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
                ts, const = extract_feature_timeseries(residual, sd.freq_khz, ft, exclude, cfg.alpha,
                                                          cfg.noise_guard, cfg.noise_flank)
        except ValueError as exc:
            warnings.warn(f"{ft['feature_id']}: skipped ({exc})")
            continue
        on = clean_detections(ts['detected_raw'].to_numpy(), min_on, max_gap)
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

        tm, ev, _ = temporal_metrics(on, out['power'].to_numpy(), sd.t_rel, dt, in_transit,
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
            'temporal_class': classify_temporal(tm, cfg.continuous_occupancy, cfg.continuous_max_off_s),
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
