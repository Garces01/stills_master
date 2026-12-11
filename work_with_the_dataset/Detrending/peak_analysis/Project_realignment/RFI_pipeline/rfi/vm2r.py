"""
rfi.vm2r
========
Power variability of every channel and every peak: the variance-to-median-
square ratio (VM2R), normalised by its expected value for stationary noise.

    VM2R = Var_t[P] / Median_t[P]^2

For a channel of width dnu that contains only (Gaussian) noise, each spectrum
averages dnu * tau independent samples, so VM2R = v0 = 1 / (dnu * tau)
(26.7 kHz x 0.116 s -> 3.2e-4).  The pipeline reports

    rho = VM2R / VM2R_expected

which is ~1 for stationary noise.  Four steps make this hold on the SKAMPI data
(all tested in notebook 14):

1. power per second: every spectrum is divided by its integration time
   (the accumulated counts scale with tau, which varies by a few %);
2. slow drifts removed: each series is divided by its running median over
   ``drift_window`` spectra (31 = 4.8 s).  Without this a source transit
   (03-11, level x3) raises VM2R about 1000-fold in every channel.  The price:
   variations slower than the window are not measured here (the duty cycle
   covers them);
3. common-mode term: what the running median leaves of the transit (and any
   gain fluctuation) is common to all channels and does not average down
   when channels are summed.  Its relative variance c_cm is measured per
   ``BLOCK`` channels from the mean of the noise channels and added to the
   expectation (it matters for wide windows in the transit data sets);
4. calibration: per ``BLOCK`` channels, ``calib`` = median over the noise
   channels of (VM2R - c_cm) / v0.  It is ~1, except in the transit data sets,
   where the spectra taken in the transit fluctuate less than the radiometer
   value (03-11: 0.86 in transit, 1.00 outside) and slightly differently at each
   frequency (see notebook 14).

Noise channels: outside every catalogued window (+ exclusion_pad), the band
roll-off and the edge guard.  The static instrument mask of the EDD files
(2700-3300 MHz) is ignored, as in the rest of the pipeline.

Expectation for a peak window (power summed over its N channels, W = sum_i P_i):
the model "calib * v0 * sum_i M_i^2 / (sum_i M_i)^2 + c_cm" (M_i = time median of
channel i) describes the noise channels well, but overestimates the common-mode
part for wide windows (the running median follows a high-S/N sum more closely
than a single noisy channel).  The expectation is therefore taken from CONTROL
windows processed identically: the ``N_CTRL`` x N noise channels nearest to the
peak, split into N_CTRL interleaved sets of N channels; each set is summed,
drift-corrected and its VM2R measured.  Then

    VM2R_expected = mean_j [ VM2R_j * f_peak / f_j ],   f = sum M_i^2 / (sum M_i)^2

(f corrects for an uneven power across the window; f = 1 / N for flat noise) and
rho = VM2R / VM2R_expected.  Everything the processing does to the noise (drift
correction, common mode, calibration) is the same for the peak and its controls.
A null test applies the same procedure to fake peaks made of noise channels; its
spread sets the significance threshold (notebook 14).

    rho ~ 1    stationary (noise-like) emission, or too faint to change the statistics
    rho < 1    steady deterministic carrier: a constant tone S on noise N has
               variance (N^2 + 2 S N) instead of (S + N)^2 (needs S / N >~ 0.1)
    rho >> 1   non-stationary power: bursts, switching, fading faster than the drift window

Sensitivity.  Most RFI is far below the system noise, so a stationary rho can
also mean "too faint".  ``rho_switch`` is the rho the peak would give if its
time-mean excess power were switched ON/OFF with a 50 % duty cycle:

    rho_switch - 1 = (snr_window^2 / n) * v0 * f_peak / VM2R_expected

with snr_window the significance of the window-summed time-mean excess (from the
z waterfall).  A peak is ``testable`` if rho_switch exceeds the variability
threshold of its data set.
"""

from __future__ import annotations

import os

import numpy as np
import pandas as pd
from scipy.ndimage import median_filter

from .config import Config, load_config
from .data import background_level, load_scan, observation_path, scans_for
from .noise import robust_sigma
from .results import master_path, table_dir, waterfall_dir

DRIFT_WINDOW = 31                       # spectra in the running median (4.8 s at 0.153 s cadence)
BLOCK = 2048                            # channels per block of the calibration and common-mode term (55 MHz)
MIN_CLEAN = 100                         # noise channels needed in a block (otherwise: band-wide value)
MIN_SPECTRA = 50                        # off-transit spectra needed to drop the transit spectra
N_CTRL = 4                              # control sets per peak
N_NULL = 400                            # fake peaks per data set in the null test
SUM_SIZES = (1, 2, 4, 8, 16, 32, 64)    # channels averaged in the independence test


# ── basic statistic ──────────────────────────────────────────────────────────

def vm2r(x: np.ndarray, axis: int = 0) -> np.ndarray:
    """Var / Median^2 along ``axis`` (ddof = 1)."""
    x = np.asarray(x, float)
    return np.var(x, axis=axis, ddof=1) / np.median(x, axis=axis) ** 2


def power_per_second(sd) -> np.ndarray:
    """Spectra divided by their integration time (float32)."""
    return (sd.spectrum / sd.integration_time[:, None]).astype(np.float32)


def drift_corrected(p: np.ndarray, window: int = DRIFT_WINDOW) -> np.ndarray:
    """p / running median over time (axis 0) of ``window`` spectra."""
    p = np.asarray(p, np.float32)
    size = (window,) + (1,) * (p.ndim - 1)
    return p / median_filter(p, size=size, mode='nearest')


def radiometer_vm2r(sd) -> float:
    """v0 = 1 / (channel width x integration time) for one channel."""
    return 1.0 / (sd.channel_width_khz * 1e3 * float(np.median(sd.integration_time)))


# ── channels without peaks (noise reference) ─────────────────────────────────

def clean_channels(n_f: int, windows: list[tuple[int, int]], noise_ratio: np.ndarray | None,
                   cfg: Config) -> np.ndarray:
    """True for channels outside every peak window (+ exclusion_pad), the band roll-off and the edge guard."""
    ok = np.ones(n_f, bool)
    for a, b in windows:
        ok[max(0, a - cfg.exclusion_pad):min(n_f, b + cfg.exclusion_pad + 1)] = False
    ok[:cfg.edge_guard] = ok[n_f - cfg.edge_guard:] = False
    if noise_ratio is not None:
        ok &= np.asarray(noise_ratio) >= cfg.low_noise_ratio
    return ok


def block_calibration(R: np.ndarray, v: np.ndarray, clean: np.ndarray, v0: float,
                      block: int = BLOCK) -> tuple[np.ndarray, np.ndarray]:
    """
    Per channel: calibration ``calib`` and common-mode relative variance ``c_cm`` of its block.

    c_cm = Var/Median^2 of the mean of the noise channels of the block, minus its noise
    part calib0 * v0 / n_noise (calib0 = median VM2R / v0 of those channels);
    calib = median over the noise channels of (VM2R - c_cm) / v0.
    Blocks with fewer than MIN_CLEAN noise channels take the median of the other blocks.
    """
    n_f = R.shape[1]
    nb = int(np.ceil(n_f / block))
    cal, cm = np.full(nb, np.nan), np.full(nb, np.nan)
    for b in range(nb):
        sl = slice(b * block, (b + 1) * block)
        k = clean[sl]
        if k.sum() < MIN_CLEAN:
            continue
        calib0 = float(np.median(v[sl][k])) / v0
        m = R[:, sl][:, k].astype(np.float64).mean(axis=1)
        cm[b] = max(float(vm2r(m)) - calib0 * v0 / k.sum(), 0.0)
        cal[b] = float(np.median(v[sl][k] - cm[b])) / v0
    ok = np.isfinite(cal)
    cal[~ok], cm[~ok] = np.median(cal[ok]), np.median(cm[ok])
    return np.repeat(cal, block)[:n_f], np.repeat(cm, block)[:n_f]


def independence_test(R: np.ndarray, clean: np.ndarray, calib: np.ndarray, v0: float, ccm: np.ndarray,
                      sizes=SUM_SIZES) -> dict:
    """
    rho of the mean of n adjacent noise channels, without (``*_nocm``) and with the
    common-mode term in the expectation.  Independent channels: rho = 1 for every n.
    """
    edges = np.flatnonzero(np.diff(np.r_[0, clean.astype(int), 0]))
    runs = list(zip(edges[::2], edges[1::2]))
    out = {k: [] for k in ['median', 'sigma', 'median_nocm', 'n_blocks']}
    for n in sizes:
        cols, starts = [], []
        for a, b in runs:
            k = (b - a) // n
            if k:
                cols.append(R[:, a:a + k * n].reshape(len(R), k, n).astype(np.float64).mean(axis=2))
                starts.append(a + n * np.arange(k))
        if not cols:
            for key in out:
                out[key].append(np.nan)
            continue
        v = vm2r(np.hstack(cols))
        s = np.concatenate(starts)
        r = v / (calib[s] * v0 / n + ccm[s])
        out['median'].append(float(np.median(r)))
        out['sigma'].append(float(robust_sigma(r)))
        out['median_nocm'].append(float(np.median(v / (calib[s] * v0 / n))))
        out['n_blocks'].append(len(s))
    return {f'sum_{k}': np.array(v) for k, v in out.items()}


# ── control windows ──────────────────────────────────────────────────────────

def window_vm2r(P: np.ndarray, idx: np.ndarray, use: np.ndarray, window: int) -> float:
    """VM2R of the drift-corrected sum of the channels ``idx`` (spectra ``use``)."""
    W = P[:, idx].astype(np.float64).sum(axis=1)
    return float(vm2r((W / median_filter(W, size=window, mode='nearest'))[use]))


def shape_factor(M: np.ndarray, idx: np.ndarray) -> float:
    """f = sum M_i^2 / (sum M_i)^2 over the channels ``idx`` (1 / N for flat noise)."""
    m = M[idx].astype(np.float64)
    return float(np.sum(m ** 2) / np.sum(m) ** 2)


def control_expectation(P: np.ndarray, M: np.ndarray, clean_idx: np.ndarray, a: int, b: int,
                        use: np.ndarray, window: int, exclude: np.ndarray | None = None) -> tuple[float, int]:
    """
    Expected VM2R of the window a..b from N_CTRL sets of N noise channels nearest to it
    (interleaved by distance, so every set spans the same frequencies).  Returns the
    expectation and the half-span [channels] of the control channels.
    """
    N = b - a + 1
    cand = clean_idx if exclude is None else clean_idx[~np.isin(clean_idx, exclude)]
    centre = 0.5 * (a + b)
    near = cand[np.argsort(np.abs(cand - centre), kind='stable')[:N_CTRL * N]]
    f_peak = shape_factor(M, np.arange(a, b + 1))
    ests = []
    for j in range(N_CTRL):
        g = np.sort(near[j::N_CTRL])
        if len(g) == N:
            ests.append(window_vm2r(P, g, use, window) * f_peak / shape_factor(M, g))
    return float(np.mean(ests)), int(np.abs(near - centre).max())


def null_test(P: np.ndarray, M: np.ndarray, clean: np.ndarray, sizes: np.ndarray, use: np.ndarray,
              window: int, n: int = N_NULL, seed: int = 0) -> dict:
    """rho of ``n`` fake peaks: N contiguous noise channels (N drawn from ``sizes``), vs their controls."""
    rng = np.random.default_rng(seed)
    clean_idx = np.flatnonzero(clean)
    edges = np.flatnonzero(np.diff(np.r_[0, clean.astype(int), 0]))
    runs = np.array(list(zip(edges[::2], edges[1::2])))
    out_n, out_rho = [], []
    for N in rng.choice(sizes, size=n):
        ok = runs[(runs[:, 1] - runs[:, 0]) >= N]
        if not len(ok):
            continue
        r0, r1 = ok[rng.integers(len(ok))]
        a = int(rng.integers(r0, r1 - N + 1))
        b = a + int(N) - 1
        e, _ = control_expectation(P, M, clean_idx, a, b, use, window, exclude=np.arange(a, b + 1))
        out_n.append(int(N))
        out_rho.append(window_vm2r(P, np.arange(a, b + 1), use, window) / e)
    return {'null_n': np.array(out_n), 'null_rho': np.array(out_rho)}


# ── one data set ─────────────────────────────────────────────────────────────

def peak_windows(master: pd.DataFrame, observation: str, scan: str, freq_khz: np.ndarray) -> pd.DataFrame:
    """Peaks of one data set with their window as channel indices (a, b inclusive)."""
    m = master[(master['observation'] == observation) & (master['scan'] == scan)].copy()
    f = freq_khz / 1e3
    m['a'] = np.clip(np.searchsorted(f, m['window_lo_MHz'] - 1e-6, 'left'), 0, len(f) - 1)
    m['b'] = np.clip(np.searchsorted(f, m['window_hi_MHz'] + 1e-6, 'right') - 1, 0, len(f) - 1)
    return m


def scan_vm2r(observation: str, scan: str, cfg: Config | None = None, master: pd.DataFrame | None = None,
              window: int = DRIFT_WINDOW, exclude_transit: bool = True) -> tuple[dict, pd.DataFrame]:
    """
    VM2R of one data set, from the spectra outside the source transit (``exclude_transit``;
    the drift correction is computed on the full, continuous series first).  In the transit
    the peaks fluctuate less than the noise model predicts (03-11: median rho 0.68 in
    transit, 1.02 outside; notebook 14), so those spectra are not used.  Returns
      channels: per-channel arrays (rho, rho without drift correction, noise mask, time
                median, c_cm), the calibration, and the independence test;
      peaks:    one row per catalogued peak: VM2R, its stationary expectation, rho,
                window S/N and the sensitivity rho_switch.
    """
    cfg = cfg or load_config()
    master = master if master is not None else pd.read_csv(master_path(cfg))
    sd = load_scan(observation_path(observation, cfg.data_dir), scan, row_start=cfg.row_start,
                   chan_start=cfg.chan_start, chan_stop=cfg.chan_stop, nominal_cadence_s=cfg.nominal_cadence_s)
    name = scan.replace('/', '_')
    n_t, n_f = sd.spectrum.shape
    v0 = radiometer_vm2r(sd)
    in_transit = background_level(sd, cfg.transit_threshold)['in_transit'].to_numpy()

    st = os.path.join(table_dir(observation, cfg), f'detection_stats_{name}.npz')
    noise_ratio = np.load(st)['noise_ratio'] if os.path.exists(st) else None
    cat = pd.read_csv(os.path.join(table_dir(observation, cfg), f'catalogue_{name}.csv'))
    pk = peak_windows(master, observation, scan, sd.freq_khz)
    windows = list(zip(cat['start_index'], cat['end_index'])) + list(zip(pk['a'], pk['b']))
    clean = clean_channels(n_f, windows, noise_ratio, cfg)

    use = ~in_transit if (exclude_transit and (~in_transit).sum() >= MIN_SPECTRA) else np.ones(n_t, bool)
    n_u = int(use.sum())
    P = power_per_second(sd)
    M = np.median(P[use], axis=0)
    v_raw = vm2r(P[use])                                     # no drift correction (for comparison)
    R_full = drift_corrected(P, window)
    R = R_full[use]
    v = vm2r(R)
    calib, ccm = block_calibration(R, v, clean, v0)
    expected_ch = calib * v0 + ccm
    rho = v / expected_ch

    # calibration from the in-transit and the off-transit spectra separately (>= 50 spectra each)
    cal_split = {}
    for key, rows in [('calib_in_transit', in_transit), ('calib_off_transit', ~in_transit)]:
        cal_split[key] = (float(np.median(vm2r(R_full[rows][:, clean]))) / v0 if rows.sum() >= MIN_SPECTRA
                          else np.nan)

    channels = {'freq_khz': sd.freq_khz, 'rho': rho.astype(np.float32),
                'rho_raw': (v_raw / expected_ch).astype(np.float32), 'clean': clean,
                'time_median': M.astype(np.float32), 'c_cm': ccm.astype(np.float32),
                'calib_ch': calib.astype(np.float32), 'calib': float(np.median(calib[clean])),
                'rho_global': (v / (float(np.median(v[clean])))).astype(np.float32),
                'vm2r_radiometer': v0, 'n_spectra': n_t, 'n_used': n_u,
                'transit_frac': float(in_transit.mean()), 'drift_window': window, 'block': BLOCK,
                **cal_split, 'sum_sizes': np.array(SUM_SIZES),
                **independence_test(R, clean, calib, v0, ccm)}
    del R, R_full
    clean_idx = np.flatnonzero(clean)
    channels.update(null_test(P, M, clean, (pk['b'] - pk['a'] + 1).to_numpy(), use, window))

    # z waterfall (pipeline, noise units per spectrum and block) for the window S/N
    wf_path = os.path.join(waterfall_dir(observation, cfg), f'waterfall_{name}.npz')
    z = np.load(wf_path)['z'] if os.path.exists(wf_path) else None
    if z is not None and z.shape != (n_t, n_f):
        z = None

    rows = []
    for _, r in pk.iterrows():
        a, b = int(r['a']), int(r['b'])
        N = b - a + 1
        idx = np.arange(a, b + 1)
        vv = window_vm2r(P, idx, use, window)
        f_peak = shape_factor(M, idx)
        noise_term = v0 * f_peak
        v_model = float(calib[a:b + 1].mean()) * noise_term + float(ccm[a:b + 1].mean())
        v_exp, span = control_expectation(P, M, clean_idx, a, b, use, window)
        if z is not None:
            zw = z[use, a:b + 1].astype(np.float32).sum(axis=1)
            snr_w = float(zw.mean() * np.sqrt(n_u / N))
            rho_switch = 1 + (snr_w ** 2 / n_u) * noise_term / v_exp
        else:
            snr_w = rho_switch = np.nan
        W = P[:, idx].astype(np.float64).sum(axis=1)
        rows.append({'observation': observation, 'scan': scan, 'peak_uid': r['peak_uid'],
                     'n_window_channels': N, 'vm2r': vv, 'vm2r_expected': v_exp, 'rho': vv / v_exp,
                     'rho_model': vv / v_model, 'control_halfspan_ch': span,
                     'rho_raw': float(vm2r(W[use])) / v_exp, 'snr_window': snr_w, 'rho_switch': rho_switch})
    return channels, pd.DataFrame(rows)


# ── cache ────────────────────────────────────────────────────────────────────

def vm2r_paths(observation: str, scan: str, cfg: Config | None = None) -> tuple[str, str]:
    d, name = table_dir(observation, cfg), scan.replace('/', '_')
    return os.path.join(d, f'vm2r_channels_{name}.npz'), os.path.join(d, f'vm2r_peaks_{name}.csv')


def run_vm2r(cfg: Config | None = None, observations=None, recompute: bool = False,
             window: int = DRIFT_WINDOW, verbose: bool = True) -> None:
    """Compute and cache VM2R for every data set (skips data sets already cached unless ``recompute``)."""
    cfg = cfg or load_config()
    master = pd.read_csv(master_path(cfg))
    for obs in observations or cfg.observations:
        for scan in scans_for(observation_path(obs, cfg.data_dir), cfg.scans, cfg.noise_diode):
            p_ch, p_pk = vm2r_paths(obs, scan, cfg)
            if not recompute and os.path.exists(p_ch) and os.path.exists(p_pk):
                continue
            ch, pk = scan_vm2r(obs, scan, cfg, master, window)
            np.savez_compressed(p_ch, **ch)
            pk.to_csv(p_pk, index=False)
            if verbose:
                print(f"{obs} {scan}: calib {ch['calib']:.3f}, noise channels {ch['clean'].sum()}, "
                      f"peaks {len(pk)}", flush=True)


def load_vm2r(cfg: Config | None = None, observations=None) -> tuple[dict, pd.DataFrame]:
    """Cached results: {(observation, scan): channel arrays} and all peak rows."""
    cfg = cfg or load_config()
    ch, pk = {}, []
    for obs in observations or cfg.observations:
        for scan in scans_for(observation_path(obs, cfg.data_dir), cfg.scans, cfg.noise_diode):
            p_ch, p_pk = vm2r_paths(obs, scan, cfg)
            z = np.load(p_ch)
            ch[(obs, scan)] = {k: (z[k].item() if z[k].ndim == 0 else z[k]) for k in z.files}
            pk.append(pd.read_csv(p_pk))
    return ch, pd.concat(pk, ignore_index=True)
