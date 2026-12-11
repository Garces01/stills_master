"""
rfi.results
===========
Where every output is written, and how it is read back.  Notebooks never
build paths themselves: they call these functions.

    results/
      <observation>/
        config_used.yaml                 settings of the run that wrote this folder
        metrics_per_peak_<obs>.csv       one row per peak (all scans)
        tables/<table>_<scan>.csv        catalogue, power_timeseries, summary, events,
                                         metrics_per_spectrum, metrics_per_peak
        tables/detection_stats_<scan>.npz   route M / route O statistics per channel
        waterfall/waterfall_<scan>.npz   detrended spectra in noise units (quick look)
      master/
        metrics_per_peak_master.csv      all observations (built by build_master)
      figures/<notebook>/                figures saved by the notebooks
      analysis/<notebook>/               tables written by the analysis notebooks
"""

from __future__ import annotations

import glob
import os

import pandas as pd

from .config import Config, load_config

TABLES = ('catalogue', 'power_timeseries', 'summary', 'events', 'metrics_per_spectrum', 'metrics_per_peak')
MASTER_NAME = 'metrics_per_peak_master.csv'


def _cfg(cfg: Config | None) -> Config:
    return cfg or load_config()


# ── paths ────────────────────────────────────────────────────────────────────

def observation_dir(observation: str, cfg: Config | None = None) -> str:
    return os.path.join(_cfg(cfg).results_dir, observation)


def table_dir(observation: str, cfg: Config | None = None) -> str:
    return os.path.join(observation_dir(observation, cfg), 'tables')


def waterfall_dir(observation: str, cfg: Config | None = None) -> str:
    return os.path.join(observation_dir(observation, cfg), 'waterfall')


def table_path(observation: str, table: str, scan_name: str, cfg: Config | None = None) -> str:
    """e.g. table_path('EDD_2023-08-07T15_07_54', 'catalogue', 'scan_000_P0_ND0')."""
    return os.path.join(table_dir(observation, cfg), f'{table}_{scan_name}.csv')


def master_path(cfg: Config | None = None) -> str:
    return os.path.join(_cfg(cfg).results_dir, 'master', MASTER_NAME)


def figure_dir(name: str, cfg: Config | None = None) -> str:
    """Folder for the figures of one notebook (created if needed)."""
    d = os.path.join(_cfg(cfg).results_dir, 'figures', name)
    os.makedirs(d, exist_ok=True)
    return d


def analysis_dir(name: str, cfg: Config | None = None) -> str:
    """Folder for the tables written by one analysis notebook (created if needed)."""
    d = os.path.join(_cfg(cfg).results_dir, 'analysis', name)
    os.makedirs(d, exist_ok=True)
    return d


# ── reading results back ─────────────────────────────────────────────────────

def available_observations(cfg: Config | None = None) -> list[str]:
    """Observations of config.yaml that have results."""
    cfg = _cfg(cfg)
    return [o for o in cfg.observations if glob.glob(table_path(o, 'catalogue', 'scan_*', cfg))]


def scan_names(observation: str, cfg: Config | None = None) -> list[str]:
    """Scans with results, e.g. ['scan_000_P0_ND0', ...]."""
    files = sorted(glob.glob(table_path(observation, 'catalogue', 'scan_*', cfg)))
    return [os.path.basename(f)[len('catalogue_'):-len('.csv')] for f in files]


def load_table(observation: str, table: str, scan_name: str | None = None, cfg: Config | None = None,
               **read_kw) -> pd.DataFrame:
    """One table of one scan, or of every scan of the observation (scan_name=None)."""
    if table not in TABLES:
        raise ValueError(f'table must be one of {TABLES}')
    names = [scan_name] if scan_name else scan_names(observation, cfg)
    frames = [pd.read_csv(table_path(observation, table, n, cfg), **read_kw) for n in names]
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def low_reliability_peaks(observation: str, cfg: Config | None = None) -> set:
    """Peaks in the band roll-off (noise < low_noise_ratio of the band median): excluded from statistics."""
    cat = load_table(observation, 'catalogue', cfg=cfg, usecols=['feature_id', 'low_reliability'])
    return set(cat.loc[cat['low_reliability'].astype(bool), 'feature_id'])


def load_timeseries(observation: str, cfg: Config | None = None, reliable_only: bool | None = None) -> pd.DataFrame:
    """
    Per-spectrum ON/OFF table of every peak of every scan (power_timeseries_*.csv).
    reliable_only (default: config occupancy.exclude_low_reliability) drops the
    peaks of the band roll-off.
    """
    cfg = _cfg(cfg)
    if reliable_only is None:
        reliable_only = cfg.exclude_low_reliability
    ts = load_table(observation, 'power_timeseries', cfg=cfg, parse_dates=['time_utc'])
    if reliable_only and len(ts):
        ts = ts[~ts['peak_id'].isin(low_reliability_peaks(observation, cfg))].reset_index(drop=True)
    return ts


def load_master(cfg: Config | None = None, reliable_only: bool | None = None,
                path: str | None = None) -> pd.DataFrame:
    """
    The master table (all observations) with ordered categories, and by default
    without the low-reliability peaks of the band roll-off.
    """
    cfg = _cfg(cfg)
    if reliable_only is None:
        reliable_only = cfg.exclude_low_reliability
    m = pd.read_csv(path or master_path(cfg), parse_dates=['obs_datetime'])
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
