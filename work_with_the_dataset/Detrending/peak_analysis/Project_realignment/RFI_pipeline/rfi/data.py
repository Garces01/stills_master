"""
rfi.data
========
Step 1 - Data selection (methodology Section 1).

Observation and scan selection, reading one scan without averaging (first
spectra and band edges dropped), integrity checks and the continuum-source
transit flag.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .config import Config

import glob
import numpy as np
import os
import pandas as pd
import warnings
from dataclasses import dataclass



# from temporal_variability.py
NATIVE_CADENCE_S = 0.153


# from temporal_variability.py
SCAN_TYPES = {'000': 'Azimuth-Scan', '001': 'Elevation-Scan'}


# from temporal_variability.py
POLARIZATIONS = {'P0': 'Horizontal', 'P1': 'Vertical'}


# from temporal_variability.py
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


# from temporal_variability.py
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


# from temporal_variability.py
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


# from temporal_variability.py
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


# from peak_power_timeseries.py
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


# from peak_power_timeseries.py
INFO_COLUMNS = ['obsid', 'band', 'polarisation', 'scan_mode', 'source', 'scan_notes', 'scans_used']


# from peak_power_timeseries.py
_CURRENT_OBSERVATION: str | None = None


# from peak_power_timeseries.py
def observation_info(observation: str) -> dict:
    """Metadata of one observation ('unknown' for observations not in OBSERVATION_INFO)."""
    info = OBSERVATION_INFO.get(observation, {})
    out = {c: info.get(c, 'unknown') for c in INFO_COLUMNS}
    out['scans_used'] = ', '.join(info['scans_used']) if info.get('scans_used') else 'all'
    return out


# from peak_power_timeseries.py
def scan_number(scan: str) -> str:
    """'scan/000/P1_ND0' or 'scan_000_P1_ND0' -> '000'."""
    return str(scan).replace('/', '_').split('_')[1]


# from peak_power_timeseries.py
def selected_scans(observation: str, scans) -> list:
    """
    Keep only the scans analysed for this observation (``scans_used`` in
    OBSERVATION_INFO, e.g. 000 Azimuth-Scan and 001 Elevation-Scan); observations
    without ``scans_used`` keep every scan.  Accepts 'scan/000/P1_ND0' or 'scan_000_P1_ND0'.
    """
    keep = OBSERVATION_INFO.get(observation, {}).get('scans_used')
    scans = list(scans)
    return [s for s in scans if scan_number(s) in keep] if keep else scans


# from peak_power_timeseries.py
def observation_label(observation: str) -> str:
    """Short plot label, e.g. 'Taurus A (obsid 22228, cross scan)'."""
    i = observation_info(observation)
    return f"{i['source']} (obsid {i['obsid']}, {i['scan_mode']})"


# from peak_power_timeseries.py
def set_observation(observation: str | None) -> None:
    """Observation whose source is written in the titles and transit labels of the plots."""
    from .plots import set_transit_label      # imported here: plots itself imports this module
    global _CURRENT_OBSERVATION
    _CURRENT_OBSERVATION = observation
    set_transit_label(_transit_name())


# from peak_power_timeseries.py
def _scan_title(scan: str) -> str:
    """'<source> (obsid, mode) | <scan>' once set_observation() was called, else the scan name."""
    return f'{observation_label(_CURRENT_OBSERVATION)} | {scan}' if _CURRENT_OBSERVATION else str(scan)


# from peak_power_timeseries.py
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


# from peak_power_timeseries.py
def _transit_name() -> str:
    return transit_name(_CURRENT_OBSERVATION)


# from peak_power_timeseries.py
def observation_name(path: str) -> str:
    """'EDD_2023-03-11T14_58_01.567317UTC_ErQFG.hdf5' -> 'EDD_2023-03-11T14_58_01'."""
    return os.path.basename(path).split('.')[0]


# from peak_power_timeseries.py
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


# from peak_power_timeseries.py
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


# from peak_power_timeseries.py
def resolve_file(selection, files: pd.DataFrame) -> pd.Series:
    """``selection`` is an index in ``files``, a file name, or an observation name."""
    if isinstance(selection, (int, np.integer)):
        return files.iloc[int(selection)]
    hit = files[(files['file'] == selection) | (files['observation'] == selection)
                | (files['path'] == selection)]
    if hit.empty:
        raise ValueError(f"'{selection}' is not in the file list.")
    return hit.iloc[0]


# from peak_power_timeseries.py
def load_frequency(path: str, scan: str, cfg: Config) -> np.ndarray:
    """Frequency axis [kHz] of a scan, with the same channel slicing as the analysis."""
    import h5py
    with h5py.File(path, 'r') as f:
        return np.asarray(f[scan]['frequency'][cfg.chan_start:cfg.chan_stop]) / 1e3


# from unified_catalogue.py
def observation_path(observation: str, data_dir: str) -> str:
    hits = [f for f in os.listdir(data_dir) if f.startswith(observation) and f.endswith('.hdf5')]
    if len(hits) != 1:
        raise FileNotFoundError(f'{observation}: {len(hits)} files in {data_dir}')
    return os.path.join(data_dir, hits[0])


# from unified_catalogue.py
def scans_for(path: str, scans=('000', '001'), noise_diode: str = 'ND0') -> list[str]:
    """Selected scans of a file (config: data.scans, data.noise_diode), both polarisations."""
    return [s for s in list_scans(path, noise_diode) if scan_number(s) in tuple(scans)]
