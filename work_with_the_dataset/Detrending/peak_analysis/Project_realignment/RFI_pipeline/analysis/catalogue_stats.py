"""Shared definitions and tests for the master catalogue (notebooks 11 and 20).

The functions reproduce the calculations of notebook 11 (sections 1.1-1.6) exactly, so the thesis
figures and tables (notebook 20) use the same peaks, groups, emitters and tests.
"""
import numpy as np
import pandas as pd
from scipy import stats

from rfi import results

CHANNEL_KHZ = 26.702881                              # spectrometer channel spacing
BW_COLS = ["FWHM", "B10", "B20", "B30", "B99"]       # ordered narrow -> wide
TEST_COLS = BW_COLS + ["RBW"]
GAUSS_RATIO = {"B10": 1.82, "B20": 2.57, "B30": 3.15, "B99": 2.19}   # Bx/FWHM for a Gaussian line
MIN_N = 5                                            # smaller groups are shown but not tested
EMITTER_BIN_MHZ = 2                                  # one emitter = one service x 2 MHz frequency bin
WIDEBAND_KHZ = 1000                                  # a service is "wideband" if its median B99 >= 1 MHz


def load_reliable(cfg):
    """Master catalogue without the low-reliability (band roll-off) peaks, with derived columns."""
    m = pd.read_csv(results.master_path(cfg))
    bw = m[~m["low_reliability"]].reset_index(drop=True).copy()
    bw["service"] = bw["band"]
    bw["FWHM_ch"] = bw["FWHM"] / CHANNEL_KHZ
    bw["resolved"] = bw["FWHM_ch"] >= 2
    for c in ["B10", "B20", "B30"]:
        bw[f"{c}/FWHM"] = bw[c] / bw["FWHM"]
    return bw


def service_order(bw):
    """Services sorted from the narrowest to the widest median B99."""
    return bw.groupby("service")["B99"].median().sort_values().index.tolist()


def population(bw):
    """'wideband' / 'narrowband' per service, from its median B99."""
    med = bw.groupby("service")["B99"].median()
    return pd.Series(np.where(med >= WIDEBAND_KHZ, "wideband", "narrowband"), index=med.index)


def tested_groups(bw, group="service"):
    """Peaks of the groups with at least MIN_N peaks (the ones entering the tests)."""
    return bw[bw.groupby(group)[group].transform("size") >= MIN_N]


def emitters(df, cols=TEST_COLS):
    """One row per emitter: median metric per (service, 2 MHz frequency bin)."""
    return (df.assign(f_bin=(df["f_ref_MHz"] // EMITTER_BIN_MHZ).astype(int))
              .groupby(["service", "f_bin"], as_index=False)[cols].median())


def kruskal_eps2(df, col, group):
    """Kruskal-Wallis across the groups with n >= MIN_N; returns H, p, epsilon^2, number of groups."""
    groups = [g[col].dropna().values for _, g in df.groupby(group) if len(g) >= MIN_N]
    H, p = stats.kruskal(*groups)
    n, k = sum(map(len, groups)), len(groups)
    return H, p, max((H - k + 1) / (n - k), 0.0), k


def mwu_r(a, b):
    """Mann-Whitney U with rank-biserial r (+ = a tends to be larger)."""
    U, p = stats.mannwhitneyu(a, b, alternative="two-sided")
    return U, p, 2 * U / (len(a) * len(b)) - 1


def holm(p):
    """Holm-adjusted p-values."""
    p = np.asarray(p); order = np.argsort(p); m = len(p)
    adj = np.empty(m); running = 0
    for rank, i in enumerate(order):
        running = max(running, (m - rank) * p[i]); adj[i] = min(running, 1)
    return adj


def pairwise(df, col, order):
    """All pairwise Mann-Whitney tests on `col` between the services in `order`, Holm-corrected.

    Returns (R, pairs): R is the matrix of r for pairs with adjusted p < 0.05 (NaN otherwise),
    pairs is one row per pair with r, p and p_adj.
    """
    rows = []
    for i, a in enumerate(order):
        for b in order[i + 1:]:
            _, p, r = mwu_r(df.loc[df.service == a, col].dropna(), df.loc[df.service == b, col].dropna())
            rows.append({"service_a": a, "service_b": b, "r": r, "p": p})
    pairs = pd.DataFrame(rows)
    pairs["p_adj"] = holm(pairs["p"])
    R = pd.DataFrame(np.nan, index=order, columns=order)
    for _, q in pairs[pairs["p_adj"] < 0.05].iterrows():
        R.loc[q.service_a, q.service_b], R.loc[q.service_b, q.service_a] = q.r, -q.r
    return R, pairs


# ── nominal service characteristics (notebook 12, section 1) ─────────────────
# service, allocation f_lo/f_hi [MHz], nominal occupied bandwidth and nominal FWHM [MHz]
NOMINAL = pd.DataFrame([
    ('Cellular GSM Uplink',      1710.0, 1785.0,  0.2,   0.1),
    ('Cellular GSM Downlink',    1805.0, 1880.0,  0.2,   0.1),
    ('DECT Phones',              1880.0, 1900.0,  1.728, 0.864),
    ('UMTS Uplink',              1920.0, 1980.0,  3.84,  1.6),
    ('UMTS Downlink',            2110.0, 2170.0,  3.84,  1.6),
    ('Mobile Satellite',         2000.0, 2200.0,  1.0,   0.364),
    ('Space Research / EESS',    2200.0, 2290.0,  2.0,   0.889),
    ('IMT 2300 (4G/5G)',         2300.0, 2400.0, 10.0,   1.538),
    ('Wi-Fi / Bluetooth (ISM)',  2400.0, 2483.0, 20.0,   4.444),
    ('LTE / 5G (2600 band)',     2500.0, 2690.0, 20.0,   3.077),
    ('Air Traffic Radar',        2700.0, 2900.0,  2.0,   2.0),
    ('Weather Radar',            2700.0, 3000.0,  2.0,   2.0),
    ('Microwave Backhaul',       3000.0, 3300.0, 14.0,   4.308),
    ('5G NR (n78)',              3300.0, 3600.0, 50.0,   6.667),
], columns=['service', 'f_lo_MHz', 'f_hi_MHz', 'Bobw_nom_MHz', 'Bfwhm_nom_MHz'])
WIDEBAND_PEAK_MHZ = 2.0          # a PEAK is wideband if its own B99 >= 2 MHz (notebook 12, section 10)
CONSISTENT = (0.5, 2.0)          # measured/nominal within a factor of 2 = consistent


def nominal_ratios(bw):
    """Peaks in an allocation (gaps excluded) with measured/nominal ratios, as in notebook 12 (section 3)."""
    x = bw[~bw['is_gap']].merge(NOMINAL, on='service', how='left')
    x['B99_MHz'], x['FWHM_MHz'] = x['B99'] / 1e3, x['FWHM'] / 1e3
    x['r_obw'] = x['B99_MHz'] / x['Bobw_nom_MHz']
    x['r_fwhm'] = x['FWHM_MHz'] / x['Bfwhm_nom_MHz']
    x['emitter'] = x['service'] + '_' + (x['f_ref_MHz'] // EMITTER_BIN_MHZ).astype(int).astype(str)
    lo, hi = CONSISTENT
    for r in ['r_obw', 'r_fwhm']:
        x[r.replace('r_', 'cls_')] = np.select([x[r] < lo, x[r] > hi], ['narrower', 'wider'], 'consistent')
    x['peak_population'] = np.where(x['B99_MHz'] >= WIDEBAND_PEAK_MHZ, 'wideband', 'narrowband')
    return x
