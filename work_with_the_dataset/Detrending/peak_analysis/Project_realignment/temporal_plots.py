"""
temporal_plots.py
=================
Figures for the temporal and spectral variability analysis
(``temporal_variability.py``).  Every function returns a matplotlib Figure;
saving is left to the caller (``save_figure``).

Conventions: time in seconds since the first spectrum, frequency in MHz on
axes (kHz in tables), power in linear spectrometer counts.  The transit of
the observed continuum source (``TRANSIT_LABEL``) is shaded grey on every time axis so that instrument-driven
changes in sensitivity are never mistaken for changes in the emitter.
"""

from __future__ import annotations

import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import TwoSlopeNorm

from temporal_variability import find_runs

# categorical palette (fixed order, validated for colour-vision deficiency)
CAT = ['#2a78d6', '#eb6834', '#1baf7a', '#eda100', '#e87ba4', '#008300', '#6250d6', '#e34948']
INK, INK_2, INK_MUTED, GRID = '#0b0b0b', '#52514e', '#898781', '#e1e0d9'
TRANSIT_COLOUR = '#d9d8d1'
LEVEL_COLOURS = {'high': CAT[7], 'low': CAT[0]}


def setup_style():
    """scienceplots 'science' + 'no-latex' (as in the existing notebooks), with the palette."""
    try:
        import scienceplots  # noqa: F401
        plt.style.use(['science', 'no-latex'])
    except ImportError:
        pass
    plt.rcParams.update({'axes.prop_cycle': plt.cycler(color=CAT), 'figure.dpi': 110,
                         'savefig.dpi': 300, 'axes.titlesize': 9, 'axes.labelsize': 9,
                         'legend.fontsize': 7.5, 'xtick.labelsize': 8, 'ytick.labelsize': 8,
                         'legend.frameon': False})


def save_figure(fig, directory: str, name: str, formats=('png', 'pdf')):
    os.makedirs(directory, exist_ok=True)
    for fmt in formats:
        fig.savefig(os.path.join(directory, f'{name}.{fmt}'), bbox_inches='tight')


TRANSIT_LABEL = 'Taurus A transit'   # legend label; set_transit_label() changes it per observation


def set_transit_label(label: str) -> None:
    """Name of the transit in the legends, e.g. '3C138 transit' (each observation saw another source)."""
    global TRANSIT_LABEL
    TRANSIT_LABEL = label


def shade_transit(ax, t, in_transit, label=True):
    """Grey band where the continuum source is in the beam (higher system noise).

    ``label``: True = TRANSIT_LABEL in the legend, False = no legend entry, or a string.
    """
    s, e = find_runs(np.asarray(in_transit, bool))
    dt = np.median(np.diff(t)) if len(t) > 1 else 0
    for k, (a, b) in enumerate(zip(s, e)):
        ax.axvspan(t[a] - dt / 2, t[b] + dt / 2, color=TRANSIT_COLOUR, alpha=0.6, lw=0, zorder=0,
                   label=(label if isinstance(label, str) else TRANSIT_LABEL) if (label and k == 0) else None)


def _maxpool(x, k):
    n = (x.shape[1] // k) * k
    return x[:, :n].reshape(x.shape[0], -1, k).max(axis=2)


# ── Section 1 ────────────────────────────────────────────────────────────────

def plot_waterfall(sd, title_extra='', pool=8):
    """Raw time-frequency waterfall in dB (display only; analysis stays linear)."""
    img = 10 * np.log10(_maxpool(sd.spectrum.astype(float), pool))
    f = sd.freq_khz[: (len(sd.freq_khz) // pool) * pool: pool] / 1e3
    fig, ax = plt.subplots(figsize=(10, 4.2))
    vmin, vmax = np.percentile(img, [1, 99.8])
    im = ax.imshow(img, aspect='auto', origin='lower', cmap='viridis', vmin=vmin, vmax=vmax,
                   extent=[f[0], f[-1], sd.t_rel[0], sd.t_rel[-1]], interpolation='nearest')
    ax.set_xlabel('Frequency [MHz]')
    ax.set_ylabel('Time since first spectrum [s]')
    ax.set_title(f'{sd.observation} {sd.name} ({sd.label}) | raw power, native cadence '
                 f'{sd.cadence:.4f} s, max over {pool} channels {title_extra}')
    fig.colorbar(im, ax=ax, label='Power [dB counts]', pad=0.01)
    return fig


def plot_integrity(sd, quality, background):
    """Time axis diagnostics: cadence, integration time, broadband level, saturation, pointing."""
    t = sd.t_rel
    fig, axes = plt.subplots(5, 1, figsize=(8, 8.5), sharex=True)
    axes[0].plot(t[1:], np.diff(sd.timestamp) * 1e3, color=CAT[0], lw=1)
    axes[0].axhline(153, color=INK_MUTED, ls='--', lw=0.8, label='nominal 153 ms')
    axes[0].set_ylabel('Cadence [ms]')
    axes[1].plot(t, sd.integration_time * 1e3, color=CAT[1], lw=1)
    axes[1].set_ylabel('Integration\ntime [ms]')
    axes[2].plot(t, background['broadband_level'], color=CAT[2], lw=1)
    axes[2].set_ylabel('Median power\n[counts]')
    axes[3].plot(t, sd.saturated_samples, color=CAT[7], lw=1)
    axes[3].set_ylabel('Saturated\nsamples')
    axes[4].plot(t, sd.azimuth, color=CAT[6], lw=1, label='azimuth')
    axes[4].plot(t, sd.elevation, color=CAT[3], lw=1, label='elevation')
    axes[4].set_ylabel('Pointing [deg]')
    axes[4].set_xlabel('Time since first spectrum [s]')
    for ax in axes:
        shade_transit(ax, t, background['in_transit'], label=ax is axes[2])
        ax.grid(True, color=GRID, lw=0.5)
    axes[0].legend(loc='upper right')
    axes[2].legend(loc='upper right')
    axes[4].legend(loc='upper right', ncol=2)
    fig.suptitle(f'{sd.name} ({sd.label}) | data-integrity diagnostics')
    fig.tight_layout()
    return fig


# ── Section 2 ────────────────────────────────────────────────────────────────

def plot_baseline_diagnostic(freq, spectrum, baselines: dict, features: pd.DataFrame,
                             zoom_features: list, title=''):
    """Full-band spectrum with baselines, and zooms on features with their residuals."""
    n_z = len(zoom_features)
    fig = plt.figure(figsize=(11, 3 + 2.6 * int(np.ceil(n_z / 3)) * 2))
    gs = fig.add_gridspec(1 + 2 * int(np.ceil(n_z / 3)), 3, height_ratios=[1.3] + [1, 0.7] * int(np.ceil(n_z / 3)))
    ax0 = fig.add_subplot(gs[0, :])
    f = freq / 1e3
    ax0.semilogy(f, spectrum, color=INK_MUTED, lw=0.5, label='spectrum')
    for k, (lab, b) in enumerate(baselines.items()):
        ax0.semilogy(f, b, color=CAT[k], lw=1.1, label=lab)
    ax0.set_xlabel('Frequency [MHz]')
    ax0.set_ylabel('Power [counts]')
    ax0.legend(ncol=len(baselines) + 1, loc='lower left')
    ax0.set_title(title)
    for i, key in enumerate(zoom_features):
        ft = features.set_index('feature_key').loc[key]
        a, b = int(ft['start_index']), int(ft['end_index'])
        w = max(60, 2 * (b - a))
        lo, hi = max(0, a - w), min(len(freq), b + w)
        row, col = 1 + 2 * (i // 3), i % 3
        ax = fig.add_subplot(gs[row, col])
        axr = fig.add_subplot(gs[row + 1, col], sharex=ax)
        ax.plot(f[lo:hi], spectrum[lo:hi], color=INK_MUTED, lw=0.7)
        for k, (lab, bl) in enumerate(baselines.items()):
            ax.plot(f[lo:hi], bl[lo:hi], color=CAT[k], lw=1)
            axr.plot(f[lo:hi], spectrum[lo:hi] - bl[lo:hi], color=CAT[k], lw=0.7)
        for x in (ax, axr):
            x.axvspan(f[a], f[b], color=CAT[3], alpha=0.12, lw=0)
        axr.axhline(0, color=INK, lw=0.6)
        ax.set_title(f"{ft['feature_id']} ({ft['service']})", fontsize=8)
        ax.tick_params(labelbottom=False)
        axr.set_xlabel('Frequency [MHz]')
        if col == 0:
            ax.set_ylabel('Power [counts]')
            axr.set_ylabel('Residual')
    fig.tight_layout()
    return fig


def plot_injection_recovery(inj: pd.DataFrame, highlight: list[str]):
    """Fraction of an injected Gaussian kept in the residual vs its FWHM, per baseline setting."""
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
    for ax, amp in zip(axes, sorted(inj['amplitude_label'].unique())):
        d = inj[inj['amplitude_label'] == amp]
        grey = [c for c in d['cfg'].unique() if c not in highlight]
        for c in grey:
            g = d[d['cfg'] == c].groupby('fwhm_khz')['flux_recovery'].median()
            ax.plot(g.index / 1e3, g.values, color=GRID, lw=1, zorder=1)
        for k, c in enumerate(highlight):
            g = d[d['cfg'] == c].groupby('fwhm_khz')['flux_recovery'].median()
            ax.plot(g.index / 1e3, g.values, 'o-', color=CAT[k], lw=2, ms=4, label=c, zorder=3)
        ax.set_xscale('log')
        ax.axhline(1, color=INK, lw=0.6)
        ax.set_xlabel('Injected FWHM [MHz]')
        ax.set_title(f'Injected peak = {amp}')
        ax.grid(True, color=GRID, lw=0.5)
    axes[0].set_ylabel('Flux recovered in residual')
    axes[1].legend(loc='lower left')
    fig.suptitle('Broad-feature absorption by the background fit (grey: other settings tested)')
    fig.tight_layout()
    return fig


def plot_residual_waterfall(freq, residual, baseline, t, noise_frac, pool=8, vmax=15):
    """Background-subtracted waterfall in units of the per-channel radiometer noise."""
    z = residual / (baseline * noise_frac)
    z = z - np.median(z, axis=1, keepdims=True)
    img = _maxpool(z, pool)
    f = freq[: (len(freq) // pool) * pool: pool] / 1e3
    fig, ax = plt.subplots(figsize=(10, 4.2))
    im = ax.imshow(img, aspect='auto', origin='lower', cmap='RdBu_r',
                   norm=TwoSlopeNorm(0, -5, vmax), extent=[f[0], f[-1], t[0], t[-1]],
                   interpolation='nearest')
    ax.set_xlabel('Frequency [MHz]')
    ax.set_ylabel('Time since first spectrum [s]')
    fig.colorbar(im, ax=ax, label=r'Residual / $\sigma_\mathrm{radiometer}$ (max over %d ch)' % pool, pad=0.01)
    return fig, ax


def plot_noise_distribution(z, title=''):
    """Histogram of normalised residuals in RFI-free channels against N(0, 1)."""
    from scipy import stats
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4))
    bins = np.linspace(-6, 8, 141)
    axes[0].hist(z, bins=bins, density=True, color=CAT[0], alpha=0.85, label='residual (clean channels)')
    x = np.linspace(-6, 8, 400)
    axes[0].plot(x, stats.norm.pdf(x), color=INK, lw=1, label='N(0, 1)')
    axes[0].set_yscale('log')
    axes[0].set_ylim(1e-7, 1)
    axes[0].set_xlabel(r'$(r - \mathrm{median}) / \sigma_\mathrm{MAD}$')
    axes[0].set_ylabel('Probability density')
    axes[0].legend()
    k = np.linspace(2, 6, 17)
    emp = [np.mean(z > kk) for kk in k]
    axes[1].semilogy(k, emp, 'o-', color=CAT[0], ms=3, label='measured')
    axes[1].semilogy(k, stats.norm.sf(k), color=INK, lw=1, label='Gaussian')
    axes[1].set_xlabel(r'Threshold $k$ [$\sigma$]')
    axes[1].set_ylabel(r'P(z > k)')
    axes[1].legend()
    for ax in axes:
        ax.grid(True, color=GRID, lw=0.5)
    fig.suptitle(title)
    fig.tight_layout()
    return fig


def plot_threshold_sensitivity(sens: pd.DataFrame, labels: dict):
    """Occupancy and number of events vs false-alarm probability per feature (legacy as a marker)."""
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharex=True)
    keys = list(labels)
    for k, key in enumerate(keys):
        d = sens[(sens['feature_key'] == key) & sens['alpha'].notna()].sort_values('alpha')
        lg = sens[(sens['feature_key'] == key) & sens['alpha'].isna()]
        c = CAT[k % len(CAT)]
        axes[0].plot(d['alpha'], d['occupancy'], 'o-', color=c, ms=3, lw=1.2, label=labels[key])
        axes[1].plot(d['alpha'], d['n_events'], 'o-', color=c, ms=3, lw=1.2)
        if len(lg):
            axes[0].plot([3e-7], lg['occupancy'], marker='s', color=c, ms=5, ls='')
            axes[1].plot([3e-7], lg['n_events'], marker='s', color=c, ms=5, ls='')
    for ax in axes:
        ax.set_xscale('log')
        ax.set_xlabel(r'False-alarm probability $\alpha$ per spectrum')
        ax.grid(True, color=GRID, lw=0.5)
        ax.axvline(1e-3, color=INK_MUTED, ls='--', lw=0.8)
    axes[0].set_ylabel('Occupancy (after event cleaning)')
    axes[1].set_ylabel('Number of events')
    axes[0].legend(fontsize=6.5, ncol=2)
    axes[0].annotate('squares at left: legacy\nMAD + 3/5 std per spectrum', (3e-7, 0.02), fontsize=6.5,
                     color=INK_2)
    fig.tight_layout()
    return fig


# ── Section 3 ────────────────────────────────────────────────────────────────

def plot_feature_timeseries(d: pd.DataFrame, const: dict, title: str):
    """Integrated excess, peak excess, SNR with thresholds, and detection status vs time."""
    t = d['t_rel'].to_numpy()
    tr = d['in_transit'].to_numpy(bool)
    on = d['detected'].to_numpy(bool)
    fig, axes = plt.subplots(4, 1, figsize=(10.5, 7.6), sharex=True,
                             gridspec_kw={'height_ratios': [1.2, 1.2, 1.2, 0.8]})
    axes[0].plot(t, d['int_power_signed'], color=CAT[0], lw=0.8, label='signed (detection)')
    axes[0].plot(t, d['int_power'], color=CAT[1], lw=0.8, alpha=0.8, label='positive excess')
    axes[0].plot(t, 3 * d['sigma_int'], color=INK_MUTED, ls='--', lw=0.8, label=r'3 $\sigma_\mathrm{int}$')
    axes[0].set_ylabel('Integrated excess\n[counts kHz]')
    axes[1].plot(t, d['peak_power'], color=CAT[2], lw=0.8, label='peak excess')
    axes[1].plot(t, 3 * d['noise_sigma'], color=INK_MUTED, ls='--', lw=0.8, label=r'3 $\sigma$ per channel')
    axes[1].set_ylabel('Peak excess\n[counts]')
    axes[2].plot(t, d['snr_int'], color=CAT[0], lw=0.8, label=r'SNR$_\mathrm{int}$')
    axes[2].plot(t, d['snr_peak'], color=CAT[2], lw=0.8, alpha=0.8, label=r'SNR$_\mathrm{peak}$')
    axes[2].axhline(const['k_int'], color=CAT[0], ls='--', lw=0.8, label=f"k_int = {const['k_int']:.2f}")
    axes[2].axhline(const['k_peak'], color=CAT[2], ls=':', lw=0.9, label=f"k_peak = {const['k_peak']:.2f}")
    axes[2].set_ylabel('SNR')
    axes[2].set_yscale('symlog', linthresh=10)
    raw = d['detected_raw'].to_numpy(bool)
    lev = d['legacy_level'].to_numpy()
    axes[3].fill_between(t, 0, on.astype(float), step='mid', color=CAT[0], alpha=0.8, lw=0, label='ON (cleaned)')
    axes[3].plot(t[raw], np.full(raw.sum(), 1.15), '|', color=INK_2, ms=4, label='raw detection')
    for name, y in [('high', 1.35), ('low', 1.5)]:
        sel = lev == name
        axes[3].plot(t[sel], np.full(sel.sum(), y), '|', color=LEVEL_COLOURS[name], ms=4,
                     label=f'legacy {name} level')
    axes[3].set_ylim(-0.05, 1.65)
    axes[3].set_yticks([0, 1])
    axes[3].set_yticklabels(['OFF', 'ON'])
    axes[3].set_xlabel('Time since first spectrum [s]')
    for ax in axes:
        shade_transit(ax, t, tr, label=ax is axes[0])
        ax.grid(True, color=GRID, lw=0.5)
    axes[2].legend(ncol=1, loc='center left', bbox_to_anchor=(1.0, 0.5), fontsize=6.5)
    axes[0].legend(ncol=1, loc='center left', bbox_to_anchor=(1.0, 0.5), fontsize=6.5)
    axes[1].legend(ncol=1, loc='center left', bbox_to_anchor=(1.0, 0.5), fontsize=6.5)
    axes[3].legend(ncol=1, loc='center left', bbox_to_anchor=(1.0, 0.5), fontsize=6.5)
    fig.suptitle(title)
    fig.tight_layout()
    return fig


def plot_event_distributions(events: pd.DataFrame, offs: pd.DataFrame, intervals: np.ndarray,
                             dt: float, title=''):
    """ON durations, OFF durations and event start intervals (uncensored only)."""
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.3))
    for ax, x, lab, c in [(axes[0], events['duration_s'], 'ON duration [s]', CAT[0]),
                          (axes[1], offs['duration_s'], 'OFF duration [s]', CAT[1]),
                          (axes[2], intervals, 'Start-to-start interval [s]', CAT[2])]:
        x = np.asarray(x, float)
        x = x[np.isfinite(x)]
        if len(x):
            hi = max(x.max(), 5 * dt)
            bins = np.logspace(np.log10(dt * 0.9), np.log10(hi * 1.1), 30)
            ax.hist(x, bins=bins, color=c, alpha=0.85)
        ax.axvline(dt, color=INK_MUTED, ls='--', lw=0.8, label=f'cadence {dt:.3f} s')
        ax.set_xscale('log')
        ax.set_xlabel(lab)
        ax.set_title(f'n = {len(x)}')
        ax.grid(True, color=GRID, lw=0.5)
    axes[0].set_ylabel('Count')
    axes[0].legend()
    fig.suptitle(title)
    fig.tight_layout()
    return fig


# ── Section 4 ────────────────────────────────────────────────────────────────

def plot_periodicity(per: dict, title=''):
    """ACF with surrogate 99 % envelope and whitened periodogram for power and binary series."""
    series = [k for k in ('power', 'binary') if k in per and per[k].get('testable')]
    fig, axes = plt.subplots(len(series), 2, figsize=(11, 3.1 * len(series)), squeeze=False)
    best = per.get('best', {})
    for i, s in enumerate(series):
        r = per[s]
        ax = axes[i, 0]
        ax.plot(r['lags_s'], r['acf'], color=CAT[0], lw=1, label='ACF')
        ax.plot(r['lags_s'], r['acf_99'], color=INK_MUTED, ls='--', lw=0.8,
                label=f"99 % {r['null'].upper()} surrogates")
        if len(r['acf_sig_peaks_s']):
            y = np.interp(r['acf_sig_peaks_s'], r['lags_s'], r['acf'])
            ax.plot(r['acf_sig_peaks_s'], y, 'v', color=CAT[7], ms=5, label='significant peaks')
        ax.axhline(0, color=INK, lw=0.5)
        ax.set_xlabel('Lag [s]')
        ax.set_ylabel(f'ACF ({s})')
        ax.legend(fontsize=6.5)
        ax = axes[i, 1]
        ax.semilogy(r['freqs'], r['power'], color=CAT[0], lw=0.9, label='periodogram (Hann)'
                    if r['regular_sampling'] else 'Lomb-Scargle')
        ax.semilogy(r['freqs'], r['null_mean'], color=INK_MUTED, lw=0.8, label='null mean')
        ax.semilogy(r['freqs'], r['null_99'], color=INK_MUTED, ls='--', lw=0.8, label='null 99 % (per frequency)')
        ax.axvline(r['f_peak_hz'], color=CAT[7], lw=0.8,
                   label=f"best: P = {r['P_periodogram_s']:.2f} s, global FAP = {r['fap_periodogram']:.3g}")
        sec = ax.secondary_xaxis('top', functions=(lambda f: 1 / np.maximum(f, 1e-6),
                                                   lambda p: 1 / np.maximum(p, 1e-6)))
        sec.set_xlabel('Period [s]', fontsize=7)
        ax.set_xlabel('Modulation frequency [Hz]')
        ax.set_ylabel('Power')
        ax.legend(fontsize=6.5)
        for a in axes[i]:
            a.grid(True, color=GRID, lw=0.5)
    fig.suptitle(f"{title} | verdict: {best.get('verdict')}")
    fig.tight_layout()
    return fig


# ── Section 5 ────────────────────────────────────────────────────────────────

def plot_spectral_timeseries(d: pd.DataFrame, title: str):
    """B99, FWHM, B10/B20/B30, peak frequency / centroid and asymmetry vs time (ON spectra only)."""
    t = d['t_rel'].to_numpy()
    tr = d['in_transit'].to_numpy(bool)
    fig, axes = plt.subplots(5, 1, figsize=(9, 9.5), sharex=True)
    kw = dict(ms=2.5, lw=0, marker='o')
    axes[0].plot(t, d['B99'], color=CAT[0], label='B99 (ITU, interpolated)', **kw)
    lim = d['B99_noise_limited'].fillna(False).astype(bool).to_numpy() if 'B99_noise_limited' in d else np.zeros(len(d), bool)
    axes[0].plot(t[~lim], d['B99'].to_numpy()[~lim], color=CAT[0], mec=INK, mew=0.6, ls='', marker='o', ms=3.5,
                 label='B99 not noise-limited')
    if 'B99_adaptive' in d:
        axes[0].plot(t, d['B99_adaptive'], color=CAT[6], label='B99 adaptive window', **kw)
    axes[0].set_yscale('log')
    axes[0].set_ylabel('B99 [kHz]')
    axes[1].plot(t, d['FWHM'], color=CAT[1], label='FWHM (3 dB, valid)', **kw)
    axes[1].set_ylabel('FWHM [kHz]')
    for k, (c, col) in enumerate([('B10', CAT[2]), ('B20', CAT[3]), ('B30', CAT[6])]):
        axes[2].plot(t, d[c], color=col, label=f'{c} (valid)', **kw)
    axes[2].set_ylabel('x-dB width [kHz]')
    f0 = np.nanmedian(d['peak_freq'])
    axes[3].plot(t, d['peak_freq'] - f0, color=CAT[0], label='peak frequency', **kw)
    axes[3].plot(t, d['fc'] - f0, color=CAT[1], label='centroid fc', **kw)
    axes[3].set_ylabel(f'f - {f0 / 1e3:.3f} MHz\n[kHz]')
    axes[4].plot(t, d['S'], color=CAT[6], label='moment skewness S', **kw)
    axes[4].plot(t, d['asym_fwhm'], color=CAT[2], label='FWHM-edge asymmetry', **kw)
    axes[4].axhline(0, color=INK, lw=0.5)
    axes[4].set_ylabel('Asymmetry')
    axes[4].set_xlabel('Time since first spectrum [s]')
    for ax in axes:
        shade_transit(ax, t, tr, label=ax is axes[0])
        ax.grid(True, color=GRID, lw=0.5)
        ax.legend(fontsize=6.5, ncol=3, loc='upper left')
    fig.suptitle(title)
    fig.tight_layout()
    return fig


def plot_power_bandwidth(d: pd.DataFrame, title: str):
    """Peak power vs FWHM and B99 for ON spectra, coloured by transit state."""
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4), sharex=True)
    for ax, bw in zip(axes, ['FWHM', 'B99']):
        for tr, c, lab in [(False, CAT[0], 'off transit'), (True, CAT[1], 'in transit')]:
            s = d[d['in_transit'] == tr]
            ax.plot(s['peak_power'], s[bw], 'o', ms=2.5, color=c, alpha=0.7, label=lab)
        ax.set_xscale('log')
        ax.set_xlabel('Peak excess power [counts]')
        ax.set_ylabel(f'{bw} [kHz]')
        ax.grid(True, color=GRID, lw=0.5)
    axes[0].legend()
    fig.suptitle(title)
    fig.tight_layout()
    return fig


def plot_variability_ratios(stats_df: pd.DataFrame, metrics: list, labels: dict):
    """Observed IQR / noise-only IQR per metric and feature (dashed line at 2)."""
    d = stats_df[stats_df['metric'].isin(metrics)]
    keys = list(labels)
    fig, ax = plt.subplots(figsize=(10, 3.6))
    w = 0.8 / max(1, len(metrics))
    for j, m in enumerate(metrics):
        y = [d.loc[(d['feature_key'] == k) & (d['metric'] == m), 'variability_ratio'].mean() for k in keys]
        ax.bar(np.arange(len(keys)) + (j - (len(metrics) - 1) / 2) * w, y, width=w * 0.9,
               color=CAT[j % len(CAT)], label=m)
    ax.axhline(1, color=INK, lw=0.6)
    ax.axhline(2, color=INK_MUTED, ls='--', lw=0.8, label='2 x noise')
    ax.set_yscale('log')
    ax.set_xticks(np.arange(len(keys)))
    ax.set_xticklabels([labels[k] for k in keys], rotation=45, ha='right', fontsize=7)
    ax.set_ylabel('Observed IQR / noise-only IQR')
    ax.legend(ncol=len(metrics) + 1, fontsize=6.5)
    ax.grid(True, axis='y', color=GRID, lw=0.5)
    fig.tight_layout()
    return fig


# ── Section 6 ────────────────────────────────────────────────────────────────

def plot_group_comparison(per_scan: pd.DataFrame, metrics: list, order: list, units: dict,
                          log_metrics: set, title=''):
    """One point per feature-scan, boxes over features (scan shown by marker)."""
    n = len(metrics)
    ncol = 3
    nrow = int(np.ceil(n / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(12, 3.0 * nrow), squeeze=False)
    scans = sorted(per_scan['scan'].unique())
    markers = dict(zip(scans, ['o', 's', '^', 'D']))
    pos = np.arange(len(order))
    rng = np.random.default_rng(0)
    for ax, m in zip(axes.flat, metrics):
        vals = [per_scan.loc[per_scan['service'] == g, m].dropna() for g in order]
        if m in log_metrics:
            vals = [v[v > 0] for v in vals]
        ax.boxplot([v.to_numpy() for v in vals], positions=pos, widths=0.55, showfliers=False,
                   medianprops={'color': INK}, boxprops={'color': INK_2}, whiskerprops={'color': INK_2},
                   capprops={'color': INK_2})
        for k, g in enumerate(order):
            d = per_scan[per_scan['service'] == g]
            for s in scans:
                v = d.loc[d['scan'] == s, m].dropna()
                if m in log_metrics:
                    v = v[v > 0]
                ax.scatter(k + rng.uniform(-0.18, 0.18, len(v)), v, s=14, marker=markers[s],
                           color=CAT[k % len(CAT)], edgecolor='white', linewidth=0.4, zorder=3)
        if m in log_metrics:
            ax.set_yscale('log')
        ax.set_ylabel(f"{m} [{units[m]}]" if units.get(m) else m, fontsize=8)
        ax.set_xticks(pos)
        ax.set_xticklabels(order, rotation=55, ha='right', fontsize=6.5)
        ax.grid(True, axis='y', color=GRID, lw=0.5)
    for ax in axes.flat[n:]:
        ax.set_visible(False)
    handles = [plt.Line2D([], [], marker=markers[s], ls='', color=INK_2, label=s) for s in scans]
    fig.legend(handles=handles, loc='lower center', ncol=len(scans), bbox_to_anchor=(0.5, -0.01))
    fig.suptitle(title)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    return fig


def plot_correlation_heatmap(rho: pd.DataFrame, pvals: pd.DataFrame, title=''):
    fig, ax = plt.subplots(figsize=(0.55 * len(rho.columns) + 3, 0.45 * len(rho) + 2))
    im = ax.imshow(rho.to_numpy(float), cmap='RdBu_r', vmin=-1, vmax=1)
    ax.set_xticks(range(len(rho.columns)))
    ax.set_xticklabels(rho.columns, rotation=60, ha='right', fontsize=7)
    ax.set_yticks(range(len(rho)))
    ax.set_yticklabels(rho.index, fontsize=7)
    for i in range(len(rho)):
        for j in range(len(rho.columns)):
            r, p = rho.iat[i, j], pvals.iat[i, j]
            if np.isfinite(r):
                ax.text(j, i, f"{r:.2f}{'*' if p < 0.05 else ''}", ha='center', va='center', fontsize=6,
                        color='white' if abs(r) > 0.6 else INK)
    fig.colorbar(im, ax=ax, label=r'Spearman $\rho$ (* p < 0.05, uncorrected)')
    ax.set_title(title)
    fig.tight_layout()
    return fig


# ── Section 7 ────────────────────────────────────────────────────────────────

def plot_timebin_sensitivity(tb: pd.DataFrame, labels: dict):
    """Noise scaling, occupancy, event count and bandwidth measurability vs bin duration."""
    keys = list(labels)
    fig, axes = plt.subplots(2, 3, figsize=(12, 6.4), sharex=True)
    panels = [('noise_ratio', r'$\sigma(m) / \sigma(1)$', True), ('occupancy', 'Occupancy', False),
              ('n_events', 'Number of events', False), ('FWHM_median', 'Median FWHM [kHz]', True),
              ('B10_valid_frac', 'Fraction of ON bins with valid B10', False),
              ('B20_valid_frac', 'Fraction of ON bins with valid B20', False)]
    for ax, (col, lab, logy) in zip(axes.flat, panels):
        for k, key in enumerate(keys):
            d = tb[tb['feature_key'] == key].sort_values('bin_s')
            ax.plot(d['bin_s'], d[col], 'o-', color=CAT[k % len(CAT)], ms=3, lw=1.1, label=labels[key])
        if col == 'noise_ratio':
            d = tb.drop_duplicates('bin_s').sort_values('bin_s')
            ax.plot(d['bin_s'], d['noise_ratio_expected'], color=INK, ls='--', lw=1, label=r'$1/\sqrt{m}$')
        ax.set_xscale('log')
        if logy:
            ax.set_yscale('log')
        ax.set_ylabel(lab)
        ax.grid(True, color=GRID, lw=0.5)
    for ax in axes[-1]:
        ax.set_xlabel('Bin duration [s]')
    axes[0, 0].legend(fontsize=6, ncol=2)
    fig.tight_layout()
    return fig
