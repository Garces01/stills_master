"""
rfi_temporal_occupancy.py
=========================
Temporal occupancy of RFI per frequency interval.

Definition
----------
Temporal occupancy is the fraction of valid time bins containing at least one
detected RFI peak within the corresponding frequency interval:

    O_k = N_occ,k / N_valid

    N_valid  = number of valid time bins t                 (v_t = 1)
    N_occ,k  = number of valid time bins in which at least one peak p
               assigned to interval k is detected           (max_p d_{p,t} = 1)

``d_{p,t}`` is the per-spectrum detection flag of peak p (column ``active`` of
the ``power_timeseries_<scan>.csv`` tables written by unified_catalogue.py, v2).
Low-reliability peaks (band roll-off) are excluded.
Occupancy is computed per scan and never pooled across scans.

Built on peak_power_timeseries.py; nothing there is changed.
"""

from __future__ import annotations

import glob
import os

import numpy as np
import pandas as pd

import peak_power_timeseries as ppt

# v2: tables of the unified catalogue (unified_catalogue.py), identical method for every observation
TABLE_DIR = os.path.join('{obs}', 'unified_catalogue', 'tables')
TS_GLOB = os.path.join(TABLE_DIR, 'power_timeseries_scan_*.csv')
CAT_GLOB = os.path.join(TABLE_DIR, 'catalogue_scan_*.csv')
OUT_SUBDIR = 'temporal_occupancy_v2'      # <obs>/temporal_occupancy_v2/{tables,figures}; v1 results stay in temporal_occupancy/


# ─────────────────────────────────────────────────────────────────────────────
# Step 1  Load the per-spectrum detections
# ─────────────────────────────────────────────────────────────────────────────

def available_observations(base_dir: str = '.') -> list[str]:
    """Observations for which unified_catalogue.py has written per-scan time series."""
    hits = glob.glob(os.path.join(base_dir, TS_GLOB.format(obs='EDD_*')))
    return sorted({os.path.relpath(h, base_dir).split(os.sep)[0] for h in hits})


def low_reliability_peaks(observation: str, base_dir: str = '.') -> set:
    """Peaks in the band roll-off (system noise < 20 % of the band median): excluded from occupancy."""
    files = glob.glob(os.path.join(base_dir, CAT_GLOB.format(obs=observation)))
    cat = pd.concat([pd.read_csv(f, usecols=['feature_id', 'low_reliability']) for f in files])
    return set(cat.loc[cat['low_reliability'].astype(bool), 'feature_id'])


def load_timeseries(observation: str, base_dir: str = '.', reliable_only: bool = True) -> pd.DataFrame:
    """
    All per-spectrum, per-peak rows of one observation (scans selected by
    ppt.selected_scans).  ``reliable_only`` drops the low-reliability peaks of
    the band roll-off.
    """
    files = sorted(glob.glob(os.path.join(base_dir, TS_GLOB.format(obs=observation))))
    # only the scans analysed for this observation (e.g. 000 Azimuth / 001 Elevation; nod scans excluded)
    keep = set(ppt.selected_scans(observation, [os.path.basename(f)[len('power_timeseries_'):-4] for f in files]))
    files = [f for f in files if os.path.basename(f)[len('power_timeseries_'):-4] in keep]
    if not files:
        raise FileNotFoundError(f'No power_timeseries tables for {observation}; '
                                f'run unified_catalogue.py for it first.')
    ts = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    if reliable_only:
        ts = ts[~ts['peak_id'].isin(low_reliability_peaks(observation, base_dir))].reset_index(drop=True)
    return ts


def peak_table(ts: pd.DataFrame) -> pd.DataFrame:
    """One row per peak of one scan: level, service and frequency window."""
    cols = ['peak_id', 'detection_level', 'service', 'f_ref_MHz', 'f_lo_MHz', 'f_hi_MHz']
    return ts[cols].drop_duplicates('peak_id').set_index('peak_id')


# ─────────────────────────────────────────────────────────────────────────────
# Step 2  Detection matrix  D[t, p]
# ─────────────────────────────────────────────────────────────────────────────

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


# ─────────────────────────────────────────────────────────────────────────────
# Step 3  Valid time bins
# ─────────────────────────────────────────────────────────────────────────────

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


# ─────────────────────────────────────────────────────────────────────────────
# Step 4  Frequency intervals
# ─────────────────────────────────────────────────────────────────────────────

def find_hdf5(observation: str, data_dir: str) -> str | None:
    hits = glob.glob(os.path.join(data_dir, f'{observation}*.hdf5'))
    return hits[0] if hits else None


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
        lab = ppt.channel_services(freq_khz)
        f = np.asarray(freq_khz) / 1e3
        for name in pd.unique(lab):
            m = lab == name
            rows.append({'interval': name, 'f_lo_MHz': f[m].min(), 'f_hi_MHz': f[m].max(),
                         'n_channels': int(m.sum())})
    else:
        for name in sorted(peaks['service'].unique()):
            lo, hi = ppt.ALL_BANDS.get(name, (np.nan, np.nan))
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


def grid_intervals(f_min_MHz: float, f_max_MHz: float, width_MHz: float) -> pd.DataFrame:
    """Uniform, contiguous intervals of ``width_MHz`` covering [f_min, f_max]."""
    edges = np.arange(np.floor(f_min_MHz / width_MHz) * width_MHz, f_max_MHz + width_MHz, width_MHz)
    lo, hi = edges[:-1], edges[1:]
    return pd.DataFrame({'interval': [f'{a:.0f}-{b:.0f} MHz' for a, b in zip(lo, hi)],
                         'f_lo_MHz': lo, 'f_hi_MHz': hi, 'bandwidth_MHz': hi - lo})


# ─────────────────────────────────────────────────────────────────────────────
# Step 5  Peak -> interval membership  M[p, k]
# ─────────────────────────────────────────────────────────────────────────────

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


# ─────────────────────────────────────────────────────────────────────────────
# Step 6 + 7  Occupied bins and temporal occupancy
# ─────────────────────────────────────────────────────────────────────────────

def occupied_bins(D_bin: pd.DataFrame, M: pd.DataFrame) -> pd.DataFrame:
    """
    X[t, k] = 1 when at least one peak of interval k is detected in bin t
    (logical OR over the peaks of the interval: overlapping or simultaneous
    peaks count once).
    """
    M = M.reindex(D_bin.columns, fill_value=False).astype(bool)
    X = D_bin.to_numpy(int) @ M.to_numpy(int) > 0
    return pd.DataFrame(X, index=D_bin.index, columns=M.columns)


def temporal_occupancy(X: pd.DataFrame, bins: pd.DataFrame, M: pd.DataFrame,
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
    occ = temporal_occupancy(X, bins, M, intervals)
    occ.insert(0, 'detection_level', level)
    return occ, X, bins
