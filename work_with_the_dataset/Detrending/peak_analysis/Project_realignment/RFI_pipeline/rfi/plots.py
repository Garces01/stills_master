"""
rfi.plots
=========
Figures.  Every function returns a matplotlib Figure (or draws on given axes);
saving is left to the caller (save_figure).
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import os
import pandas as pd
from matplotlib.colors import TwoSlopeNorm

from .noise import find_runs
from .services import RFI_BANDS
from .data import _scan_title, _transit_name
from .waterfall import pool_waterfall


# from temporal_plots.py
CAT = ['#2a78d6', '#eb6834', '#1baf7a', '#eda100', '#e87ba4', '#008300', '#6250d6', '#e34948']


# from temporal_plots.py
INK, INK_2, INK_MUTED, GRID = '#0b0b0b', '#52514e', '#898781', '#e1e0d9'


# from temporal_plots.py
TRANSIT_COLOUR = '#d9d8d1'


# from temporal_plots.py
LEVEL_COLOURS = {'high': CAT[7], 'low': CAT[0]}


# from temporal_plots.py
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


# from temporal_plots.py
def save_figure(fig, directory: str, name: str, formats=('png', 'pdf')):
    os.makedirs(directory, exist_ok=True)
    for fmt in formats:
        fig.savefig(os.path.join(directory, f'{name}.{fmt}'), bbox_inches='tight')


# from temporal_plots.py
TRANSIT_LABEL = 'Taurus A transit'   # legend label; set_transit_label() changes it per observation


# from temporal_plots.py
def set_transit_label(label: str) -> None:
    """Name of the transit in the legends, e.g. '3C138 transit' (each observation saw another source)."""
    global TRANSIT_LABEL
    TRANSIT_LABEL = label


# from temporal_plots.py
def shade_transit(ax, t, in_transit, label=True):
    """Grey band where the continuum source is in the beam (higher system noise).

    ``label``: True = TRANSIT_LABEL in the legend, False = no legend entry, or a string.
    """
    s, e = find_runs(np.asarray(in_transit, bool))
    dt = np.median(np.diff(t)) if len(t) > 1 else 0
    for k, (a, b) in enumerate(zip(s, e)):
        ax.axvspan(t[a] - dt / 2, t[b] + dt / 2, color=TRANSIT_COLOUR, alpha=0.6, lw=0, zorder=0,
                   label=(label if isinstance(label, str) else TRANSIT_LABEL) if (label and k == 0) else None)


# from temporal_plots.py
def _maxpool(x, k):
    n = (x.shape[1] // k) * k
    return x[:, :n].reshape(x.shape[0], -1, k).max(axis=2)


# from temporal_plots.py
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


# from temporal_plots.py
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


# from temporal_plots.py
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


# from temporal_plots.py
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


# from temporal_plots.py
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


# from temporal_plots.py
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


# from peak_power_timeseries.py
def plot_detrended_waterfall(wf: dict, peaks: pd.DataFrame | None = None, f_range_mhz=None,
                             max_bins: int = 1400, stat: str = 'max', vmin: float = 0.0,
                             vmax: float = 10.0, z_thresh: float = 5.0, show_services: bool = True,
                             cmap: str = 'inferno', fs: float = 10):
    """
    Waterfall of the detrended spectra (frequency x time) in units of the local noise.

    Top panel: percentage of spectra in which the bin exceeds ``z_thresh``
    (how long each frequency is occupied).  Right strip: source transit.
    Ticks on the top panel: catalogued peaks (colour = detection level).
    """
    import matplotlib.pyplot as plt

    zp, edges, k = pool_waterfall(wf['z'], wf['freq_khz'], f_range_mhz, max_bins, stat)
    t = wf['t_rel']
    dt = float(np.median(np.diff(t)))
    occ = 100 * (zp > z_thresh).mean(axis=0)
    centres = 0.5 * (edges[:-1] + edges[1:])
    bin_khz = (edges[1] - edges[0]) * 1e3

    fig = plt.figure(figsize=(15, 8.5))
    gs = fig.add_gridspec(2, 3, width_ratios=[60, 0.8, 1.0], height_ratios=[1, 4.2],
                          wspace=0.03, hspace=0.06)
    ax_o = fig.add_subplot(gs[0, 0])
    ax = fig.add_subplot(gs[1, 0], sharex=ax_o)
    ax_t = fig.add_subplot(gs[1, 1], sharey=ax)
    cax = fig.add_subplot(gs[1, 2])

    im = ax.imshow(zp, aspect='auto', origin='lower', interpolation='nearest', cmap=cmap,
                   vmin=vmin, vmax=vmax, extent=[edges[0], edges[-1], t[0] - dt / 2, t[-1] + dt / 2])
    ax.set_xlabel('Frequency [MHz]', fontsize=fs)
    ax.set_ylabel('Time since first spectrum [s]', fontsize=fs)
    cb = fig.colorbar(im, cax=cax, extend='both')
    cb.set_label(f"{stat} detrended power per bin / local noise σ", fontsize=fs)
    cb.ax.tick_params(labelsize=fs - 1)

    ax_o.fill_between(centres, occ, step='mid', color=CAT[0], alpha=0.35, lw=0)
    ax_o.step(centres, occ, where='mid', color=CAT[0], lw=0.8)
    ax_o.set_ylim(0, 115)
    ax_o.set_yticks([0, 50, 100])
    ax_o.set_ylabel(f'% of time\nz > {z_thresh:g}', fontsize=fs)
    ax_o.tick_params(labelbottom=False)
    ax_o.grid(axis='y', color=GRID, lw=0.5)

    lo, hi = edges[0], edges[-1]
    if show_services:
        for name, (a, b) in RFI_BANDS.items():
            a, b = a * 1e3, b * 1e3
            if b <= lo or a >= hi:
                continue
            for x in (a, b):
                if lo < x < hi:
                    ax.axvline(x, color='white', lw=0.5, ls=':', alpha=0.6)
                    ax_o.axvline(x, color=INK_MUTED, lw=0.5, ls=':')
            ax_o.text(0.5 * (max(a, lo) + min(b, hi)), 112, name, rotation=90, ha='center', va='bottom',
                      fontsize=fs - 3, color=INK_2, clip_on=False)
    if peaks is not None and len(peaks):
        for lv, g in peaks.groupby('detection_level'):
            g = g[(g['f_ref_MHz'] >= lo) & (g['f_ref_MHz'] <= hi)]
            ax_o.plot(g['f_ref_MHz'], np.full(len(g), 106), 'v', ms=4, ls='none',
                      color=LEVEL_COLOURS.get(lv, INK), label=f'{lv}-level peak')
        ax_o.legend(loc='upper right', bbox_to_anchor=(1, 0.93), fontsize=fs - 2, ncol=2,
                    frameon=True, framealpha=0.85, handletextpad=0.2)

    tr = np.asarray(wf['in_transit'], float)[:, None]
    ax_t.imshow(tr, aspect='auto', origin='lower', interpolation='nearest', cmap='Greys', vmin=0, vmax=1.4,
                extent=[0, 1, t[0] - dt / 2, t[-1] + dt / 2])
    ax_t.set_xticks([])
    ax_t.tick_params(labelleft=False)
    ax_t.set_xlabel(_transit_name(), fontsize=fs - 2, rotation=90, va='top')
    ax.tick_params(labelsize=fs - 1)
    ax_o.tick_params(labelsize=fs - 1)

    # title just above the highest element (the rotated service names)
    fig.canvas.draw()
    inv = fig.transFigure.inverted()
    top = max([inv.transform(ax_o.get_window_extent())[1, 1]] +
              [inv.transform(tx.get_window_extent())[1, 1] for tx in ax_o.texts])
    fig.suptitle(f"{_scan_title(wf['scan'])} | detrended spectrum (AsLS), "
                 f"{k} channels = {bin_khz / 1e3:.2f} MHz per bin; dark strip = {_transit_name()}",
                 fontsize=fs, y=top + 0.01, va='bottom')
    return fig


# from peak_power_timeseries.py
LEVEL_ORDER = ['high', 'low']


# from peak_power_timeseries.py
def _peak_label(r) -> str:
    return f"{r.f_ref_MHz:.2f} MHz | {r.service}"


# from peak_power_timeseries.py
def plot_activity_raster(ts: pd.DataFrame, summary: pd.DataFrame, scan: str, max_labels: int = 45):
    """
    Peaks (rows, by level then frequency) x time: coloured where ACTIVE.
    Grey band on top: transit of the observed continuum source, when system noise is higher.
    """
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap

    s = summary[summary['scan'] == scan]
    d = ts[ts['scan'] == scan]
    t = d.drop_duplicates('row_index')['t_rel_s'].to_numpy()
    transit = d.drop_duplicates('row_index')['in_transit'].to_numpy()
    levels = [lv for lv in LEVEL_ORDER if (s['detection_level'] == lv).any()]
    heights = [max(3, (s['detection_level'] == lv).sum()) for lv in levels]
    fig, axes = plt.subplots(len(levels), 1, figsize=(10, 1.2 + 0.13 * sum(heights) + 0.6 * len(levels)),
                             sharex=True, gridspec_kw={'height_ratios': heights}, squeeze=False)
    dt = np.median(np.diff(t))
    for ax, lv in zip(axes[:, 0], levels):
        ss = s[s['detection_level'] == lv].sort_values('f_ref_MHz')
        piv = (d[d['detection_level'] == lv].pivot(index='peak_id', columns='row_index', values='active')
               .reindex(ss['peak_id']).astype(float).to_numpy())
        cmap = ListedColormap(['#f2f1ec', LEVEL_COLOURS[lv]])
        ax.imshow(piv, aspect='auto', interpolation='nearest', cmap=cmap, vmin=0, vmax=1,
                  extent=[t[0] - dt / 2, t[-1] + dt / 2, len(ss) - 0.5, -0.5])
        step = max(1, int(np.ceil(len(ss) / max_labels)))
        ax.set_yticks(np.arange(0, len(ss), step))
        ax.set_yticklabels([f"{_peak_label(r)}  [{r.duty_cycle:.0%}]"
                            for r in ss.iloc[::step].itertuples()], fontsize=6)
        ax.set_ylabel(f'{lv}-level peaks (n = {len(ss)})', fontsize=8)
        # transit marker drawn as a strip above the raster
        for a, b in zip(*find_runs(transit)):
            ax.plot([t[a], t[b]], [-0.5, -0.5], color=INK_MUTED, lw=4, solid_capstyle='butt',
                    clip_on=False, zorder=5)
        ax.tick_params(axis='y', length=0)
    axes[0, 0].set_title(f'{_scan_title(scan)} | active (coloured) / inactive (light) per spectrum, '
                         f'[duty cycle]; dark strip on top = {_transit_name()}', fontsize=8.5)
    axes[-1, 0].set_xlabel('Time since first spectrum [s]')
    fig.tight_layout()
    return fig


# from peak_power_timeseries.py
def plot_peak_power(ax, d: pd.DataFrame, level: str, show_threshold: bool = True, legend: bool = False):
    """Power time series of one peak; ACTIVE samples marked, detection threshold dashed."""
    t, p, on = d['t_rel_s'].to_numpy(), d['power'].to_numpy(), d['active'].to_numpy()
    shade_transit(ax, t, d['in_transit'].to_numpy(), label=legend)
    ax.plot(t, p, color=INK_MUTED, lw=0.6, zorder=2, label='power (inactive)')
    pa = np.where(on, p, np.nan)
    ax.plot(t, pa, color=LEVEL_COLOURS[level], lw=1.0, zorder=3, label='active')
    ax.scatter(t[on], p[on], s=4, color=LEVEL_COLOURS[level], zorder=4, lw=0)
    if show_threshold:
        ax.plot(t, d['threshold'].to_numpy(), color=INK, lw=0.6, ls='--', zorder=3,
                label='detection threshold')
    ax.axhline(0, color=GRID, lw=0.6, zorder=1)
    ax.grid(True, color=GRID, lw=0.4)


# from peak_power_timeseries.py
def plot_power_grid(ts: pd.DataFrame, summary: pd.DataFrame, scan: str, level: str,
                    peak_ids: list | None = None, ncols: int = 4, nrows: int = 5):
    """Small multiples (pages of ncols x nrows) of the power time series of every peak of one scan/level."""
    import matplotlib.pyplot as plt
    s = summary[(summary['scan'] == scan) & (summary['detection_level'] == level)].sort_values('f_ref_MHz')
    if peak_ids is not None:
        s = s[s['peak_id'].isin(peak_ids)]
    d = ts[ts['scan'] == scan]
    per_page = ncols * nrows
    figs = []
    for page, k0 in enumerate(range(0, len(s), per_page)):
        chunk = s.iloc[k0:k0 + per_page]
        nr = int(np.ceil(len(chunk) / ncols))
        fig, axes = plt.subplots(nr, ncols, figsize=(3.2 * ncols, 1.9 * nr + 0.6), sharex=True, squeeze=False)
        for ax, r in zip(axes.ravel(), chunk.itertuples()):
            plot_peak_power(ax, d[d['peak_id'] == r.peak_id], level, legend=(ax is axes[0, 0]))
            ax.set_title(f"{_peak_label(r)}\n{r.temporal_class}, duty {r.duty_cycle:.0%}, "
                         f"{r.n_events} ev.", fontsize=7)
            ax.tick_params(labelsize=6)
            ax.yaxis.get_offset_text().set_fontsize(6)
        for ax in axes.ravel()[len(chunk):]:
            ax.axis('off')
        for ax in axes[-1]:
            ax.set_xlabel('Time [s]', fontsize=7)
        for ax in axes[:, 0]:
            ax.set_ylabel('Excess power\n[counts kHz]', fontsize=7)
        axes[0, 0].legend(fontsize=6, loc='upper left', ncol=1)
        fig.suptitle(f'{_scan_title(scan)} | {level}-level peaks | page {page + 1}/{int(np.ceil(len(s) / per_page))}',
                     fontsize=9)
        fig.tight_layout()
        figs.append(fig)
    return figs


# from peak_power_timeseries.py
def plot_single_peak(ts: pd.DataFrame, peak_id: str, scan: str | None = None):
    """Detailed view of one peak: power with active/inactive, and integrated SNR."""
    import matplotlib.pyplot as plt
    d = ts[ts['peak_id'] == peak_id]
    if scan is not None:
        d = d[d['scan'] == scan]
    if d.empty:
        raise KeyError(peak_id)
    r = d.iloc[0]
    fig, axes = plt.subplots(2, 1, figsize=(10, 4.6), sharex=True, gridspec_kw={'height_ratios': [2, 1]})
    plot_peak_power(axes[0], d, r['detection_level'], legend=True)
    axes[0].set_ylabel('Integrated excess power\n[counts kHz]')
    axes[0].legend(fontsize=7, loc='upper right', ncol=4)
    axes[1].plot(d['t_rel_s'], d['snr_int'], color=INK_2, lw=0.7)
    axes[1].fill_between(d['t_rel_s'], 0, 1, where=d['active'].to_numpy(), transform=axes[1].get_xaxis_transform(),
                         color=LEVEL_COLOURS[r['detection_level']], alpha=0.18, lw=0, label='active')
    axes[1].set_ylabel('Integrated SNR')
    axes[1].set_xlabel('Time since first spectrum [s]')
    axes[1].grid(True, color=GRID, lw=0.4)
    axes[1].legend(fontsize=7, loc='upper right')
    fig.suptitle(f"{_scan_title(r['scan'])} | {peak_id} | {r['detection_level']} level | {r['f_lo_MHz']:.2f}-{r['f_hi_MHz']:.2f} MHz "
                 f"| {r['service']} | duty cycle {d['active'].mean():.0%}", fontsize=9)
    fig.tight_layout()
    return fig


# from peak_power_timeseries.py
def plot_duty_cycle(summary: pd.DataFrame):
    """Duty cycle of every peak against frequency, one panel per scan, coloured by level."""
    import matplotlib.pyplot as plt
    scans = list(dict.fromkeys(summary['scan']))
    fig, axes = plt.subplots(len(scans), 1, figsize=(10, 1.9 * len(scans) + 0.5), sharex=True, squeeze=False)
    for ax, sc in zip(axes[:, 0], scans):
        s = summary[summary['scan'] == sc]
        for lv in LEVEL_ORDER:
            x = s[s['detection_level'] == lv]
            ax.scatter(x['f_ref_MHz'], x['duty_cycle'] * 100, s=14, color=LEVEL_COLOURS[lv],
                       edgecolor='white', lw=0.6, label=f'{lv} level (n = {len(x)})', zorder=3)
        ax.set_ylabel('Active [%]')
        ax.set_ylim(-5, 105)
        ax.set_title(_scan_title(sc), fontsize=8, loc='left')
        ax.grid(True, color=GRID, lw=0.4)
        ax.legend(fontsize=7, loc='center right')
    axes[-1, 0].set_xlabel('Peak frequency [MHz]')
    fig.tight_layout()
    return fig


# from peak_power_timeseries.py
def plot_occupancy_barh(occ: pd.DataFrame, scan: str, only_detected: bool = True,
                        value: str = 'occupancy_pct'):
    """
    Horizontal bars (plt.barh) of the temporal occupancy of every peak of one scan.

    One bar per peak, sorted by frequency (lowest at the top), coloured by
    detection level, labelled 'frequency | service' with the occupancy at the
    bar end.  ``only_detected`` hides peaks with zero occupancy.
    """
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch
    o = occ[occ['scan'] == scan].sort_values('f_ref_MHz')
    n_hidden = 0
    if only_detected:
        n_hidden = int((o[value] <= 0).sum())
        o = o[o[value] > 0]
    fig, ax = plt.subplots(figsize=(8, 0.22 * len(o) + 1.3))
    y = np.arange(len(o))
    ax.barh(y, o[value], height=0.7, color=o['detection_level'].map(LEVEL_COLOURS), zorder=3)
    for yi, v in zip(y, o[value]):
        ax.text(v + 1, yi, f'{v:.1f}', va='center', fontsize=6, color=INK_2)
    ax.set_yticks(y)
    ax.set_yticklabels([f'{r.f_ref_MHz:.2f} MHz | {r.service}' for r in o.itertuples()], fontsize=6.5)
    ax.invert_yaxis()
    ax.set_xlim(0, 108)
    ax.set_xlabel('Temporal occupancy [%]')
    ax.tick_params(axis='y', length=0)
    ax.grid(True, axis='x', color=GRID, lw=0.4, zorder=0)
    ax.legend(handles=[Patch(color=LEVEL_COLOURS[lv], label=f'{lv} level') for lv in LEVEL_ORDER],
              fontsize=7, loc='lower right')
    ax.set_title(f'{_scan_title(scan)} | temporal occupancy per peak'
                 + (f'  ({n_hidden} peaks with 0 % not shown)' if n_hidden else ''), fontsize=8.5)
    fig.tight_layout()
    return fig


# from peak_power_timeseries.py
def plot_spectral_occupancy_barh(socc: pd.DataFrame, scan: str, only_corrupted: bool = True):
    """
    plt.barh per service: time-averaged spectral occupancy (dark) on top of the
    share of bandwidth corrupted at least once (light).  Same unit, one axis.

    ``only_corrupted`` hides services with no corrupted channel during the scan
    (time-averaged spectral occupancy = 0).  'All observed band' is always kept.
    """
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch
    o = socc[(socc['scan'] == scan)]
    if only_corrupted:
        o = o[(o['spectral_occupancy_pct'] > 0) | (o['service'] == 'All observed band')]
    o = o.reset_index(drop=True)
    y = np.arange(len(o))
    fig, ax = plt.subplots(figsize=(8.5, 0.32 * len(o) + 1.4))
    ax.barh(y, o['ever_corrupted_pct'], height=0.72, color='#a9c8ee', zorder=2)
    ax.barh(y, o['spectral_occupancy_pct'], height=0.72, color=CAT[0], zorder=3)
    for yi, r in zip(y, o.itertuples()):
        ax.text(max(r.ever_corrupted_pct, r.spectral_occupancy_pct) + 1, yi,
                f'{r.spectral_occupancy_pct:.1f} % ({r.corrupted_bandwidth_mean_MHz:.1f} of {r.bandwidth_MHz:.0f} MHz)',
                va='center', fontsize=6, color=INK_2)
    ax.set_yticks(y)
    ax.set_yticklabels(o['service'], fontsize=7)
    for lab in ax.get_yticklabels():
        if lab.get_text() == 'All observed band':
            lab.set_fontweight('bold')
    ax.invert_yaxis()
    ax.set_xlim(0, 118)
    ax.set_xlabel('Share of the service bandwidth [%]')
    ax.tick_params(axis='y', length=0)
    ax.grid(True, axis='x', color=GRID, lw=0.4, zorder=0)
    ax.legend(handles=[Patch(color=CAT[0], label='time-averaged spectral occupancy'),
                       Patch(color='#a9c8ee', label='corrupted at least once')],
              fontsize=7, loc='lower right')
    ax.set_title(f'{_scan_title(scan)} | spectral occupancy per service', fontsize=8.5)
    fig.tight_layout()
    return fig


# from peak_power_timeseries.py
def plot_spectral_occupancy_barh_by_level(socc_levels: pd.DataFrame, scan: str, only_corrupted: bool = True):
    """
    Spectral occupancy per service, high-level and low-level peaks side by side.

    ``socc_levels`` is the output of ``spectral_occupancy(..., level='high')``
    and ``(..., level='low')`` concatenated.  Each panel: time-averaged
    occupancy (dark, level colour) on top of the share corrupted at least once
    (light).  Both panels share the service axis; ``only_corrupted`` keeps the
    services corrupted by at least one of the two levels.
    """
    import matplotlib.pyplot as plt
    from matplotlib.colors import to_rgb
    from matplotlib.patches import Patch
    o = socc_levels[socc_levels['scan'] == scan]
    services = list(dict.fromkeys(o['service']))
    if only_corrupted:
        hit = set(o.loc[o['spectral_occupancy_pct'] > 0, 'service'])
        services = [s for s in services if s in hit or s == 'All observed band']
    y = np.arange(len(services))
    fig, axes = plt.subplots(1, 2, figsize=(12, 0.32 * len(services) + 1.5), sharey=True)
    for ax, lv in zip(axes, LEVEL_ORDER):
        d = o[o['detection_level'] == lv].set_index('service').reindex(services).fillna(0)
        dark = LEVEL_COLOURS[lv]
        light = tuple(0.6 + 0.4 * c for c in to_rgb(dark))
        ax.barh(y, d['ever_corrupted_pct'], height=0.72, color=light, zorder=2)
        ax.barh(y, d['spectral_occupancy_pct'], height=0.72, color=dark, zorder=3)
        for yi, r in zip(y, d.itertuples()):
            ax.text(max(r.ever_corrupted_pct, r.spectral_occupancy_pct) + 1, yi,
                    f'{r.spectral_occupancy_pct:.1f} % ({r.corrupted_bandwidth_mean_MHz:.1f} MHz)',
                    va='center', fontsize=6, color=INK_2)
        ax.set_xlim(0, 118)
        ax.set_xlabel('Share of the service bandwidth [%]')
        ax.tick_params(axis='y', length=0)
        ax.grid(True, axis='x', color=GRID, lw=0.4, zorder=0)
        ax.legend(handles=[Patch(color=dark, label='time-averaged spectral occupancy'),
                           Patch(color=light, label='corrupted at least once')],
                  fontsize=7, loc='lower right')
        ax.set_title(f'{lv} level peaks', fontsize=8.5)
    axes[0].set_yticks(y)
    axes[0].set_yticklabels(services, fontsize=7)
    for lab in axes[0].get_yticklabels():
        if lab.get_text() == 'All observed band':
            lab.set_fontweight('bold')
    axes[0].invert_yaxis()
    fig.suptitle(f'{_scan_title(scan)} | spectral occupancy per service by detection level', fontsize=9)
    fig.tight_layout()
    return fig


# from peak_power_timeseries.py
def plot_spectral_occupancy_time(inst: pd.DataFrame, socc: pd.DataFrame, scan: str, min_pct: float = 0.5):
    """Instantaneous spectral occupancy vs time, one small panel per service with <S> >= min_pct."""
    import matplotlib.pyplot as plt
    o = socc[(socc['scan'] == scan) & (socc['spectral_occupancy_pct'] >= min_pct)]
    n = len(o)
    ncols = 3
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(11, 1.7 * nrows + 0.5), sharex=True, squeeze=False)
    for ax, r in zip(axes.ravel(), o.itertuples()):
        ax.plot(inst['t_rel_s'], inst[r.service], color=CAT[0], lw=0.8)
        ax.axhline(r.spectral_occupancy_pct, color=INK_MUTED, lw=0.6, ls='--')
        ax.set_title(f'{r.service} (mean {r.spectral_occupancy_pct:.1f} %)', fontsize=7.5)
        ax.set_ylim(bottom=0)
        ax.grid(True, color=GRID, lw=0.4)
        ax.tick_params(labelsize=6.5)
    for ax in axes.ravel()[n:]:
        ax.axis('off')
    for ax in axes[:, 0]:
        ax.set_ylabel('Occupied [%]', fontsize=7)
    for ax in axes[-1]:
        ax.set_xlabel('Time [s]', fontsize=7)
    fig.suptitle(f'{_scan_title(scan)} | instantaneous spectral occupancy (dashed: time average)', fontsize=9)
    fig.tight_layout()
    return fig
