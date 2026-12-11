"""
rfi.pipeline
============
Steps 1-5 chained for one scan (``run_scan``), for a whole observation
(``run_observation``), and the master table of all observations
(``build_master``).  Every setting comes from the Config (config.yaml).

    Step 1  data.load_scan, data.background_level          (Section 1)
    Step 2  baseline.detrend_cube, baseline.split_scales    (Section 2)
    Step 3  detection.*  route M and route O                (Section 3)
    Step 4  isolation.*  support, split, B99, refinement    (Section 4)
    Step 5  onoff.peak_power_timeseries, metrics, occupancy (Section 5)
"""

from __future__ import annotations

import os

import numpy as np
import pandas as pd
from scipy.ndimage import uniform_filter1d

from .config import Config, load_config
from .noise import waterfall_snr
from .services import assign_band
from .data import POLARIZATIONS, SCAN_TYPES, background_level, load_scan, observation_path, scan_number, scans_for
from .baseline import detrend_cube, noise_ratio as band_noise_ratio, split_scales
from .onoff import build_exclusion_mask, peak_power_timeseries
from .metrics import METRIC_COLS, spectrum_metrics
from .detection import broad_z, mean_significance_broad, mean_significance_narrow, occupancy_test
from .isolation import (CATALOGUE_COLUMNS, edge_guard, flag_overlaps, mean_features, merge_routes,
                        occupancy_features, refine_windows_b99)
from .waterfall import save_waterfall
from . import results

CATALOGUE_EXTRA = ['scale', 'detection_route', 'B99_khz', 'support_start_index', 'support_end_index', 'peak_sigma',
                   'snr_time_mean', 'occ_runs', 'occ_pct_time', 'occ_filter_ch', 'n_profile_spectra', 'noise_ratio',
                   'low_reliability']


# ─────────────────────────────────────────────────────────────────────────────
# Steps 3-4 on the detection profile: the catalogue of one scan
# ─────────────────────────────────────────────────────────────────────────────

def build_catalogue(r_n: np.ndarray, r_b: np.ndarray, freq_khz: np.ndarray, scan_name: str,
                    observation: str, noise_ratio: np.ndarray, cfg: Config, return_stats: bool = False):
    """
    Peaks of one scan from its narrow (r_n) and broad (r_b) components.
    Step 3 finds candidate channels (route M and route O); step 4 grows them
    into supports, splits blended emitters and sets the first window (B99
    edges of the detection profile).
    """
    n_t, n_f = r_n.shape
    cap = int(round(cfg.max_half_mhz * 1e3 / np.median(np.diff(freq_khz))))
    n_tests = len(cfg.narrow_filters) + 1
    alpha_ch = cfg.alpha_occ / (n_f * n_tests)              # Bonferroni over channels and tests

    # narrow component ---------------------------------------------------------
    z_n, _, _ = waterfall_snr(r_n, cfg.narrow_block)
    sMn = mean_significance_narrow(z_n, cfg.narrow_block)                       # route M
    rows_n = mean_features(sMn, r_n.mean(axis=0), freq_khz, cap, 'narrow', n_t, cfg)
    o_n, occ_stats = [], {}
    for k in cfg.narrow_filters:                                                 # route O, matched filters
        zk = z_n if k == 1 else (uniform_filter1d(z_n, k, axis=1) * np.sqrt(k)).astype(np.float32)
        occ = occupancy_test(zk, cfg.narrow_block, alpha_ch, cfg.z_hit, cfg.min_run)
        o_n += occupancy_features(occ, z_n, r_n, sMn, freq_khz, cap, cfg.narrow_block, 'narrow', k, cfg)
        occ_stats[f'narrow_k{k}'] = occ
        del zk
    rows_n = merge_routes(rows_n, o_n, freq_khz)
    del z_n

    # broad component ----------------------------------------------------------
    sMb, q_b = mean_significance_broad(r_b, cfg.cont_window, cfg.broad_block)    # route M
    rows_b = mean_features(sMb, q_b, freq_khz, cap, 'broad', n_t, cfg)
    z_b = broad_z(r_b, cfg.broad_block)                                          # route O
    occ = occupancy_test(z_b, cfg.broad_block, alpha_ch, cfg.z_hit, cfg.min_run)
    x_b = r_b - np.median(r_b, axis=0, keepdims=True)
    o_b = occupancy_features(occ, z_b, x_b, sMb, freq_khz, cap, cfg.broad_block, 'broad',
                             cfg.scale_channels, cfg)
    occ_stats['broad'] = occ
    rows_b = merge_routes(rows_b, o_b, freq_khz)
    del z_b, x_b

    rows = sorted(edge_guard(rows_n + rows_b, n_f, cfg.edge_guard), key=lambda r: (r['f_ref_khz'], r['scale']))
    for i, r in enumerate(rows):
        c = int(np.searchsorted(freq_khz, r['f_ref_khz']))
        r.update({'scan': scan_name, 'feature_id': f'{scan_name}_peak{i}',
                  'feature_key': f'{observation}__{scan_name}_peak{i}',
                  'detection_level': 'low' if r['detection_route'] == 'occupancy' else 'high',
                  'service': assign_band(r['f_ref_khz']),
                  'window_source': 'unified: B99 edges of the detection profile',
                  'noise_ratio': float(noise_ratio[min(c, n_f - 1)]),
                  'low_reliability': bool(noise_ratio[min(c, n_f - 1)] < cfg.low_noise_ratio)})
    cat = pd.DataFrame(rows, columns=CATALOGUE_COLUMNS + CATALOGUE_EXTRA)
    if return_stats:
        st = {'sM_narrow': sMn, 'sM_broad': sMb}
        for k, o in occ_stats.items():
            st[f'n_runs_{k}'], st[f'm_crit_{k}'], st[f'lambda0_{k}'] = o['n_runs'], o['m_crit'], o['lambda0']
        return cat, st
    return cat


# ─────────────────────────────────────────────────────────────────────────────
# Steps 4-5 on the active spectra: refined windows and the ON/OFF series
# ─────────────────────────────────────────────────────────────────────────────

def timeseries_one_scale(sd, comp, cat, frac, in_transit, cfg: Config):
    """
    ON/OFF pass 1 with the first windows, refinement of every window on its mean
    ACTIVE spectrum (B99 edges), ON/OFF pass 2 with the final windows - for the
    peaks of one component, on that component.
    """
    if cat.empty:
        return cat, pd.DataFrame(), pd.DataFrame(), pd.DataFrame(), np.zeros(comp.shape[1], bool)
    cat = flag_overlaps(cat)
    exclude = build_exclusion_mask(comp.shape[1], cat, cfg.exclusion_pad, frac)
    ts, summary, events = peak_power_timeseries(sd, comp, cat, exclude, in_transit, cfg)
    cat = flag_overlaps(refine_windows_b99(cat, comp, sd.freq_khz, ts, sd.row_index,
                                           edge_sigma=cfg.edge_sigma, max_half_mhz=cfg.max_half_mhz,
                                           cont_window=cfg.cont_window, min_channels=cfg.min_channels,
                                           min_snr_mean=cfg.refine_min_snr_mean))
    exclude = build_exclusion_mask(comp.shape[1], cat, cfg.exclusion_pad, frac)
    ts, summary, events = peak_power_timeseries(sd, comp, cat, exclude, in_transit, cfg)
    return cat, ts, summary, events, exclude


def master_rows(observation: str, scan: str, cat: pd.DataFrame, summary: pd.DataFrame,
                pk: pd.DataFrame) -> pd.DataFrame:
    """Per-peak rows in the column layout of the master table."""
    name = scan.replace('/', '_')
    num, pol = scan_number(scan), name.split('_')[2]
    df = cat.merge(pk, on='feature_id').merge(
        summary[['peak_id', 'duty_cycle', 'temporal_class', 'f_lo_MHz', 'f_hi_MHz', 'n_channels']]
        .rename(columns={'peak_id': 'feature_id'}), on='feature_id', how='left')
    dt = pd.to_datetime(observation, format='EDD_%Y-%m-%dT%H_%M_%S')
    return pd.DataFrame({
        'master_uid': observation + '__' + df['feature_id'], 'obs_datetime': dt,
        'obs_date': dt.date(), 'obs_hour': dt.hour,
        'observation': observation, 'scan_id': name, 'scan_number': int(num), 'pol_code': pol,
        'noise_diode': 0, 'peak_uid': df['feature_id'], 'peak_group': np.arange(len(df)), 'scan': scan,
        'scan_type': SCAN_TYPES.get(num, num), 'polarization': POLARIZATIONS.get(pol, pol),
        'f_ref_kHz': df['f_ref_khz'], 'f_ref_MHz': df['f_ref_khz'] / 1e3, 'band': df['service'],
        'is_gap': df['service'].str.startswith('Gap:'), 'detection_level': df['detection_level'],
        'n_bins': df['n_active'], 'has_variability': df['n_active'] > 1, 'fc_std': df['fc_std'],
        **{c: df[c] for c in METRIC_COLS}, **{f'{c}_cv': df[f'{c}_cv'] for c in METRIC_COLS},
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


# ─────────────────────────────────────────────────────────────────────────────
# Drivers
# ─────────────────────────────────────────────────────────────────────────────

def run_scan(path: str, scan: str, cfg: Config, out_dir: str) -> dict:
    """Steps 1-5 for one scan; tables written to ``out_dir``/tables (and the waterfall to ``out_dir``/waterfall)."""
    tab = os.path.join(out_dir, 'tables')
    os.makedirs(tab, exist_ok=True)

    # step 1: data selection
    sd = load_scan(path, scan, row_start=cfg.row_start, chan_start=cfg.chan_start,
                   chan_stop=cfg.chan_stop, nominal_cadence_s=cfg.nominal_cadence_s)
    in_transit = background_level(sd, cfg.transit_threshold)['in_transit'].to_numpy()

    # step 2: baseline and detrending
    baseline = detrend_cube(sd.spectrum, sd.freq_khz, cfg.baseline_method, cfg.n_jobs, **cfg.baseline_kwargs)
    residual = sd.spectrum - baseline
    base_mean = baseline.mean(0)
    del baseline
    if cfg.save_waterfall:
        save_waterfall(os.path.join(out_dir, 'waterfall'), sd, residual, in_transit)
    noise_ratio = band_noise_ratio(residual, cfg.narrow_block)
    r_n, r_b = split_scales(residual, cfg.n_jobs, cfg.scale_channels)
    del residual

    # steps 3-4: catalogue on the detection profile
    cat, st = build_catalogue(r_n, r_b, sd.freq_khz, sd.name, sd.observation, noise_ratio, cfg, return_stats=True)
    np.savez_compressed(os.path.join(tab, f'detection_stats_{sd.name}.npz'), freq_khz=sd.freq_khz,
                        noise_ratio=noise_ratio.astype(np.float32),
                        **{k: (v.astype(np.float32) if v.dtype.kind == 'f' else v) for k, v in st.items()})

    # steps 4-5 per component: refined windows, ON/OFF series, metrics
    out = {k: [] for k in results.TABLES}
    for scale, comp in (('narrow', r_n), ('broad', r_b)):
        sub = cat[cat['scale'] == scale].reset_index(drop=True)
        frac = comp.mean(0) / base_mean
        sub, ts, summary, events, exclude = timeseries_one_scale(sd, comp, sub, frac, in_transit, cfg)
        if sub.empty:
            continue
        per_t, per_peak = spectrum_metrics(comp, sd.freq_khz, sub, ts, exclude, cfg)
        for k, v in (('catalogue', sub), ('power_timeseries', ts), ('summary', summary), ('events', events),
                     ('metrics_per_spectrum', per_t),
                     ('metrics_per_peak', master_rows(sd.observation, scan, sub, summary, per_peak))):
            out[k].append(v)
    out = {k: pd.concat(v, ignore_index=True) if v else pd.DataFrame() for k, v in out.items()}
    # scale label on the time-series tables (the analyses group by peak)
    sc = out['catalogue'].set_index('feature_id')['scale']
    for k in ('power_timeseries', 'summary'):
        out[k].insert(out[k].columns.get_loc('detection_level') + 1, 'scale', out[k]['peak_id'].map(sc))
    for k in results.TABLES:
        out[k].to_csv(os.path.join(tab, f'{k}_{sd.name}.csv'), index=False)
    out.update({'n_spectra': r_n.shape[0], 'cadence': sd.cadence})
    return out


def example_scan(observation: str, scan: str, cfg: Config, cache: bool = True) -> dict:
    """
    Steps 1-2 for one scan, as run_scan does them, for the step notebooks.

    Returns the ScanData ``sd``, the transit flag, the residual (spectrum - AsLS
    baseline), the mean baseline, the narrow / broad components and the noise
    ratio.  The residual and mean baseline are cached in
    results/examples/<observation>__<scan>/ (about 160 MB), so the notebooks
    03-05 do not repeat the AsLS fit; the cache is ignored when the baseline
    settings in config.yaml change.
    """
    path = observation_path(observation, cfg.data_dir)
    sd = load_scan(path, scan, row_start=cfg.row_start, chan_start=cfg.chan_start,
                   chan_stop=cfg.chan_stop, nominal_cadence_s=cfg.nominal_cadence_s)
    in_transit = background_level(sd, cfg.transit_threshold)['in_transit'].to_numpy()
    key = f"{cfg.baseline_method}_" + '_'.join(f'{k}{v:g}' for k, v in sorted(cfg.baseline_kwargs.items()))
    cdir = os.path.join(cfg.results_dir, 'examples', f'{observation}__{sd.name}', key)
    f_res, f_base = os.path.join(cdir, 'residual.npy'), os.path.join(cdir, 'baseline_mean.npy')
    if cache and os.path.exists(f_res) and os.path.exists(f_base):
        residual, base_mean = np.load(f_res), np.load(f_base)
    else:
        baseline = detrend_cube(sd.spectrum, sd.freq_khz, cfg.baseline_method, cfg.n_jobs, **cfg.baseline_kwargs)
        residual = (sd.spectrum - baseline).astype(np.float32)
        base_mean = baseline.mean(0)
        del baseline
        if cache:
            os.makedirs(cdir, exist_ok=True)
            np.save(f_res, residual)
            np.save(f_base, base_mean)
    r_n, r_b = split_scales(residual, cfg.n_jobs, cfg.scale_channels)
    return {'sd': sd, 'path': path, 'in_transit': in_transit, 'residual': residual, 'base_mean': base_mean,
            'r_n': r_n, 'r_b': r_b, 'noise_ratio': band_noise_ratio(residual, cfg.narrow_block)}


def run_observation(observation: str, cfg: Config | None = None, scans: list[str] | None = None) -> pd.DataFrame:
    """All selected scans of one observation -> results/<observation>/ ; returns the per-peak table."""
    cfg = cfg or load_config()
    path = observation_path(observation, cfg.data_dir)
    out_dir = results.observation_dir(observation, cfg)
    os.makedirs(out_dir, exist_ok=True)
    cfg.save(os.path.join(out_dir, 'config_used.yaml'))
    frames = []
    for scan in scans or scans_for(path, cfg.scans, cfg.noise_diode):
        r = run_scan(path, scan, cfg, out_dir)
        c = r['catalogue']
        print(f"{observation} {scan}: {len(c)} peaks  narrow {(c['scale'] == 'narrow').sum()} / "
              f"broad {(c['scale'] == 'broad').sum()}  routes {c['detection_route'].value_counts().to_dict()}  "
              f"{r['n_spectra']} spectra at {r['cadence']:.3f} s", flush=True)
        frames.append(r['metrics_per_peak'])
    out = pd.concat(frames, ignore_index=True)
    out.to_csv(os.path.join(out_dir, f'metrics_per_peak_{observation}.csv'), index=False)
    return out


def build_master(cfg: Config | None = None, observations=None) -> pd.DataFrame:
    """
    The master table of all observations (results/master/metrics_per_peak_master.csv).

    Columns:
      B99, FWHM, B10, B20, B30, RBW, A, S
              shape of the emission = one measurement on the mean of its active
              spectra; B99 = interpolated ITU estimator
      <m>_cv  variability in time = CV over the individual active spectra
      fc_std, S_std   std over the active spectra
      n_bins  number of active spectra
      <m>_spec_median median over the individual active spectra
      B99_legacy      B99 with the legacy (whole-channel) estimator, for comparison
      resolved        FWHM >= unresolved_channels;  low_reliability  band roll-off
    """
    cfg = cfg or load_config()
    frames = []
    for o in observations or cfg.observations:
        d = pd.read_csv(os.path.join(results.observation_dir(o, cfg), f'metrics_per_peak_{o}.csv'))
        sp = results.load_table(o, 'metrics_per_spectrum', cfg=cfg, usecols=['peak_id', 'S'])
        d['S_std'] = d['peak_uid'].map(sp.groupby('peak_id')['S'].std())
        frames.append(d)
    m = pd.concat(frames, ignore_index=True)
    assert m['master_uid'].is_unique
    for c in METRIC_COLS:
        m[f'{c}_spec_median'] = m[c]
        m[c] = m[f'{c}_mean_active']
    m['resolved'] = ~m['unresolved'].astype(bool)
    m = m.drop(columns=[f'{c}_mean_active' for c in METRIC_COLS])
    path = results.master_path(cfg)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    m.to_csv(path, index=False)
    return m
