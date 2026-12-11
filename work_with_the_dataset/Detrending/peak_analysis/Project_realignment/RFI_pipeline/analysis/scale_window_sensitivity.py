"""
Sensitivity of the catalogue to the narrow/broad split window (config baseline.scale_channels).

For a few example data sets, the residual (cached by pipeline.example_scan) is split with
running medians of L channels and steps 3-4 (build_catalogue: detection, support, split,
first B99 window) are re-run.  Everything else is kept at the config values, including the
edge guard, so that only L changes.  Low-reliability peaks (band roll-off) are left out.

Run from RFI_pipeline/:  python -m analysis.scale_window_sensitivity
Writes results/analysis/02_scale_window_sensitivity/{summary,regions,matching}.csv
"""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

PIPELINE = Path(__file__).resolve().parents[1]
if str(PIPELINE) not in sys.path:
    sys.path.insert(0, str(PIPELINE))
from rfi import load_config, pipeline, results            # noqa: E402
from rfi.baseline import split_scales                     # noqa: E402

CFG = load_config()
WINDOWS = [31, 61, 121, 241]                    # channels (0.83, 1.63, 3.23, 6.44 MHz)
DATASETS = [('EDD_2023-03-11T14_58_01', 'scan/000/P0_ND0'),
            ('EDD_2023-07-14T07_22_49', 'scan/000/P0_ND0'),
            ('EDD_2023-08-07T15_07_54', 'scan/000/P0_ND0')]
REGIONS = {'GSM DL (1805-1880)': (1805, 1880), 'DECT (1880-1900)': (1880, 1900),
           'UMTS DL (2110-2170)': (2110, 2170), 'Mobile Satellite (2000-2110)': (2000, 2110),
           'EESS (2200-2290)': (2200, 2290), 'IMT 2300 (2300-2400)': (2300, 2400)}
OUT = Path(results.analysis_dir('02_scale_window_sensitivity', CFG))


def union_mhz(cat, dch_mhz):
    """Bandwidth covered by the union of the windows [MHz]."""
    if cat.empty:
        return 0.0
    covered = np.zeros(int(cat['end_index'].max()) + 2, bool)
    for a, b in zip(cat['start_index'], cat['end_index']):
        covered[int(a):int(b) + 1] = True
    return covered.sum() * dch_mhz


def describe(cat, freq_khz, label):
    dch = float(np.median(np.diff(freq_khz))) / 1e3
    n, b = cat[cat['scale'] == 'narrow'], cat[cat['scale'] == 'broad']
    on_broad = 0
    for _, r in n.iterrows():
        on_broad += bool(((b['start_index'] <= np.searchsorted(freq_khz, r['f_ref_khz'])) &
                          (np.searchsorted(freq_khz, r['f_ref_khz']) <= b['end_index'])).any())
    return {**label, 'n_narrow': len(n), 'n_broad': len(b), 'narrow_on_broad': on_broad,
            'B99_narrow_med_kHz': n['B99_khz'].median(), 'B99_broad_med_kHz': b['B99_khz'].median(),
            'union_narrow_MHz': union_mhz(n, dch), 'union_broad_MHz': union_mhz(b, dch),
            'union_all_MHz': union_mhz(cat, dch)}


def main():
    rows, regions, cats = [], [], {}
    for obs, scan in DATASETS:
        t0 = time.time()
        ex = pipeline.example_scan(obs, scan, CFG)          # cached AsLS residual
        sd, res = ex['sd'], ex['residual']
        print(f'{obs} {scan}: residual ready ({time.time() - t0:.0f} s)', flush=True)
        for L in WINDOWS:
            t1 = time.time()
            cfg = CFG.set(scale_channels=L)
            r_n, r_b = split_scales(res, cfg.n_jobs, L)
            cat = pipeline.build_catalogue(r_n, r_b, sd.freq_khz, sd.name, obs, ex['noise_ratio'], cfg)
            del r_n, r_b
            cat = cat[~cat['low_reliability'].astype(bool)].reset_index(drop=True)
            cats[(obs, L)] = cat
            lab = {'observation': obs[4:14], 'scan': sd.name, 'L_channels': L,
                   'L_MHz': round(L * np.median(np.diff(sd.freq_khz)) / 1e3, 2)}
            rows.append(describe(cat, sd.freq_khz, lab))
            f = cat['f_ref_khz'] / 1e3
            for name, (lo, hi) in REGIONS.items():
                c = cat[(f >= lo) & (f < hi)]
                br = c[c['scale'] == 'broad']
                regions.append({**lab, 'region': name, 'n_narrow': int((c['scale'] == 'narrow').sum()),
                                'n_broad': len(br),
                                'broad_B99_kHz': ', '.join(f'{v:.0f}' for v in br['B99_khz']),
                                'broad_f_ref_MHz': ', '.join(f'{v:.2f}' for v in br['f_ref_khz'] / 1e3)})
            print(f'   L = {L:3d}: {len(cat)} peaks ({time.time() - t1:.0f} s)', flush=True)
        # matching of the broad peaks of L = 61 to the other windows
    match = []
    for obs, _ in DATASETS:
        ref = cats[(obs, 61)]
        ref = ref[ref['scale'] == 'broad']
        for L in WINDOWS:
            other = cats[(obs, L)]
            other = other[other['scale'] == 'broad']
            for _, r in ref.iterrows():
                c = r['f_ref_khz']
                hit = other[(other['f_ref_khz'] >= r['f_ref_khz'] - 0.5 * r['B99_khz']) &
                            (other['f_ref_khz'] <= r['f_ref_khz'] + 0.5 * r['B99_khz'])]
                best = hit.iloc[(hit['f_ref_khz'] - c).abs().argsort()[:1]] if len(hit) else None
                match.append({'observation': obs[4:14], 'L_channels': L, 'f_ref61_MHz': c / 1e3,
                              'B99_61_kHz': r['B99_khz'], 'found': best is not None,
                              'B99_L_kHz': float(best['B99_khz'].iloc[0]) if best is not None else np.nan})
    summary, regions, match = pd.DataFrame(rows), pd.DataFrame(regions), pd.DataFrame(match)
    match['B99_ratio'] = match['B99_L_kHz'] / match['B99_61_kHz']
    summary.to_csv(OUT / 'summary.csv', index=False)
    regions.to_csv(OUT / 'regions.csv', index=False)
    match.to_csv(OUT / 'matching.csv', index=False)
    print(summary.round(2).to_string())
    print(match.groupby(['observation', 'L_channels']).agg(
        n_ref=('found', 'size'), found=('found', 'sum'),
        B99_ratio_median=('B99_ratio', 'median')).round(3).to_string())


if __name__ == '__main__':
    main()
