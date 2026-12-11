"""
rfi.occupancy
=============
Step 5b - Temporal occupancy (methodology Sections 5.5-5.6).

Occupancy of a single peak (detected time / observed time) and of a frequency
interval (logical OR over its peaks, valid spectra only), plus the spectral
occupancy (corrupted channels).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .services import ALL_BANDS, channel_services
from .data import NATIVE_CADENCE_S


# from peak_power_timeseries.py
def sample_durations(t: np.ndarray, gap_factor: float = 1.5) -> np.ndarray:
    """
    Observation time represented by each spectrum [s].

    Spectrum i covers t[i+1] - t[i]; the last one gets the median cadence.
    A step longer than ``gap_factor`` x median is a data gap: only one median
    cadence is counted, because the gap itself was not observed.
    """
    t = np.asarray(t, float)
    if len(t) < 2:
        return np.full(len(t), NATIVE_CADENCE_S)
    dt = np.diff(t)
    med = float(np.median(dt))
    dt = np.where(dt > gap_factor * med, med, dt)
    return np.r_[dt, med]


# from peak_power_timeseries.py
def peak_occupancy(ts: pd.DataFrame, state_col: str = 'active') -> pd.DataFrame:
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


# from peak_power_timeseries.py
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


# from peak_power_timeseries.py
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


# from peak_power_timeseries.py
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


# from rfi_temporal_occupancy.py
def peak_table(ts: pd.DataFrame) -> pd.DataFrame:
    """One row per peak of one scan: level, service and frequency window."""
    cols = ['peak_id', 'detection_level', 'service', 'f_ref_MHz', 'f_lo_MHz', 'f_hi_MHz']
    return ts[cols].drop_duplicates('peak_id').set_index('peak_id')


# from rfi_temporal_occupancy.py
def detection_matrix(ts_scan: pd.DataFrame, state_col: str = 'active') -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    D[t, p] for one scan: rows = spectra (row_index), columns = peaks, True = detected.

    Also returns one row per spectrum with t_rel_s, in_transit and
    ``finite`` (every peak has a finite power and noise estimate there).
    """
    D = ts_scan.pivot(index='row_index', columns='peak_id', values=state_col)
    ok = (np.isfinite(ts_scan['power']) & np.isfinite(ts_scan['noise_sigma'])
          & (ts_scan['noise_sigma'] > 0) & ts_scan[state_col].notna())
    finite = (ts_scan.assign(_ok=ok).pivot(index='row_index', columns='peak_id', values='_ok')
              .reindex(index=D.index, columns=D.columns, fill_value=False).astype(bool).all(axis=1))
    spectra = (ts_scan.groupby('row_index')[['t_rel_s', 'in_transit']].first()
               .reindex(D.index).assign(finite=finite))
    return D.astype('boolean').fillna(False).astype(bool), spectra


# from rfi_temporal_occupancy.py
def make_time_bins(D: pd.DataFrame, spectra: pd.DataFrame, bin_s: float | None = None,
                   min_valid_frac: float = 0.5, exclude_transit: bool = False,
                   gap_factor: float = 1.5) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Group spectra into time bins and decide which bins are valid.

    A spectrum is valid when it is ``finite`` (and outside the transit if
    ``exclude_transit``).  With ``bin_s=None`` every spectrum is its own bin
    (native cadence).  Otherwise bins are consecutive, non-overlapping windows
    of ``bin_s`` seconds on t_rel_s; a bin is valid when it holds at least
    ``min_valid_frac`` of the spectra expected from the median cadence, and a
    peak is detected in the bin when it is detected in any valid spectrum of it.

    Returns (D_bin[bins x peaks] bool, bins table with n_spectra, n_valid,
    in_transit, valid).  Missing spectra (data gaps) are never invented: they
    simply reduce n_valid.
    """
    t = spectra['t_rel_s'].to_numpy(float)
    dt = float(np.median(np.diff(t))) if len(t) > 1 else np.nan
    gaps = int((np.diff(t) > gap_factor * dt).sum()) if len(t) > 1 else 0

    v = np.array(spectra['finite'], dtype=bool)               # own copy (to_numpy may be read-only)
    if exclude_transit:
        v = v & ~spectra['in_transit'].to_numpy(bool)

    if bin_s is None:
        bin_id = np.arange(len(t))
        expected = 1.0
    else:
        bin_id = np.floor((t - t[0]) / bin_s).astype(int)
        expected = bin_s / dt

    Dv = D.to_numpy(bool) & v[:, None]                       # detections in valid spectra only
    g = pd.Series(bin_id, index=D.index)
    D_bin = pd.DataFrame(Dv, index=D.index, columns=D.columns).groupby(g.values).any()
    bins = pd.DataFrame({
        't_start_s': pd.Series(t).groupby(bin_id).min().to_numpy(),
        't_end_s': pd.Series(t).groupby(bin_id).max().to_numpy(),
        'n_spectra': pd.Series(1, index=range(len(t))).groupby(bin_id).sum().to_numpy(),
        'n_valid': pd.Series(v.astype(int)).groupby(bin_id).sum().to_numpy(),
        'in_transit': pd.Series(spectra['in_transit'].to_numpy(float)).groupby(bin_id).mean().to_numpy() >= 0.5,
    }, index=D_bin.index)
    bins['valid'] = bins['n_valid'] >= (1 if bin_s is None else min_valid_frac * expected)
    bins.attrs.update(cadence_s=dt, n_gaps=gaps, bin_s=bin_s if bin_s else dt)
    return D_bin, bins


# from rfi_temporal_occupancy.py
def service_intervals(freq_khz: np.ndarray | None, peaks: pd.DataFrame) -> pd.DataFrame:
    """
    One interval per frequency allocation (service or transition gap).

    With the observed frequency axis, each allocation is restricted to the
    channels actually observed (narrowest-band rule of peak_power_timeseries,
    so allocations do not overlap and every channel belongs to one interval).
    Without it, nominal allocation limits are used for the services that hold
    at least one peak.
    """
    rows = []
    if freq_khz is not None:
        lab = channel_services(freq_khz)
        f = np.asarray(freq_khz) / 1e3
        for name in pd.unique(lab):
            m = lab == name
            rows.append({'interval': name, 'f_lo_MHz': f[m].min(), 'f_hi_MHz': f[m].max(),
                         'n_channels': int(m.sum())})
    else:
        for name in sorted(peaks['service'].unique()):
            lo, hi = ALL_BANDS.get(name, (np.nan, np.nan))
            rows.append({'interval': name, 'f_lo_MHz': lo * 1e3, 'f_hi_MHz': hi * 1e3, 'n_channels': np.nan})
    out = pd.DataFrame(rows).sort_values('f_lo_MHz').reset_index(drop=True)
    if freq_khz is not None:
        # observed bandwidth = channels x channel width (an allocation can be split by a
        # narrower one nested inside it, e.g. UMTS Downlink inside Mobile Satellite)
        out['bandwidth_MHz'] = out['n_channels'] * float(np.median(np.diff(freq_khz))) / 1e3
    else:
        out['bandwidth_MHz'] = out['f_hi_MHz'] - out['f_lo_MHz']
    out['is_gap'] = out['interval'].str.startswith('Gap')
    return out


# from rfi_temporal_occupancy.py
def grid_intervals(f_min_MHz: float, f_max_MHz: float, width_MHz: float) -> pd.DataFrame:
    """Uniform, contiguous intervals of ``width_MHz`` covering [f_min, f_max]."""
    edges = np.arange(np.floor(f_min_MHz / width_MHz) * width_MHz, f_max_MHz + width_MHz, width_MHz)
    lo, hi = edges[:-1], edges[1:]
    return pd.DataFrame({'interval': [f'{a:.0f}-{b:.0f} MHz' for a, b in zip(lo, hi)],
                         'f_lo_MHz': lo, 'f_hi_MHz': hi, 'bandwidth_MHz': hi - lo})


# from rfi_temporal_occupancy.py
def membership(peaks: pd.DataFrame, intervals: pd.DataFrame, rule: str = 'f_ref',
               by_label: bool = False) -> pd.DataFrame:
    """
    M[p, k] = True when peak p lies within interval k.

    rule='f_ref'   the peak's reference (centre) frequency is in [lo, hi)
                   - each peak belongs to exactly one interval.
    rule='window'  the peak's window (its 0.5 %-99.5 % power edges) overlaps [lo, hi]
                   - a wide peak can occupy several intervals.
    by_label=True  (service intervals, rule 'f_ref') use the peak's service
                   label directly, identical to the f_ref rule but robust to
                   rounding at allocation edges.
    """
    if by_label and rule == 'f_ref':
        M = np.equal.outer(peaks['service'].to_numpy(), intervals['interval'].to_numpy())
    elif rule == 'f_ref':
        f = peaks['f_ref_MHz'].to_numpy()[:, None]
        M = (f >= intervals['f_lo_MHz'].to_numpy()) & (f < intervals['f_hi_MHz'].to_numpy())
    elif rule == 'window':
        M = ((peaks['f_lo_MHz'].to_numpy()[:, None] <= intervals['f_hi_MHz'].to_numpy())
             & (peaks['f_hi_MHz'].to_numpy()[:, None] >= intervals['f_lo_MHz'].to_numpy()))
    else:
        raise ValueError("rule must be 'f_ref' or 'window'")
    return pd.DataFrame(M, index=peaks.index, columns=intervals['interval'])


# from rfi_temporal_occupancy.py
def occupied_bins(D_bin: pd.DataFrame, M: pd.DataFrame) -> pd.DataFrame:
    """
    X[t, k] = 1 when at least one peak of interval k is detected in bin t
    (logical OR over the peaks of the interval: overlapping or simultaneous
    peaks count once).
    """
    M = M.reindex(D_bin.columns, fill_value=False).astype(bool)
    X = D_bin.to_numpy(int) @ M.to_numpy(int) > 0
    return pd.DataFrame(X, index=D_bin.index, columns=M.columns)


# from rfi_temporal_occupancy.py
def interval_occupancy(X: pd.DataFrame, bins: pd.DataFrame, M: pd.DataFrame,
                       intervals: pd.DataFrame) -> pd.DataFrame:
    """O_k = N_occ,k / N_valid, with the in-/off-transit split of the same ratio."""
    v = bins['valid'].to_numpy(bool)
    it = bins['in_transit'].to_numpy(bool)
    Xv = X.to_numpy(bool)

    def frac(mask):
        n = mask.sum()
        return (Xv[mask].sum(axis=0) / n * 100) if n else np.full(Xv.shape[1], np.nan)

    out = intervals.set_index('interval').reindex(X.columns).reset_index()
    out['n_peaks'] = M.sum(axis=0).reindex(X.columns).to_numpy()
    out['N_valid'] = int(v.sum())
    out['N_occupied'] = Xv[v].sum(axis=0)
    out['occupancy_pct'] = frac(v)
    out['N_valid_in_transit'] = int((v & it).sum())
    out['occupancy_in_transit_pct'] = frac(v & it)
    out['occupancy_off_transit_pct'] = frac(v & ~it)
    out['bin_s'] = bins.attrs.get('bin_s', np.nan)
    return out


# from rfi_temporal_occupancy.py
def scan_occupancy(ts_scan: pd.DataFrame, intervals: pd.DataFrame, level: str = 'all',
                   rule: str = 'f_ref', by_label: bool = False, state_col: str = 'active',
                   **bin_kwargs) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Steps 2-7 for one scan and one detection level ('all' | 'high' | 'low')."""
    D, spectra = detection_matrix(ts_scan, state_col)
    D_bin, bins = make_time_bins(D, spectra, **bin_kwargs)
    peaks = peak_table(ts_scan)
    if level != 'all':
        peaks = peaks[peaks['detection_level'] == level]
    M = membership(peaks, intervals, rule, by_label)
    X = occupied_bins(D_bin, M)
    occ = interval_occupancy(X, bins, M, intervals)
    occ.insert(0, 'detection_level', level)
    return occ, X, bins
