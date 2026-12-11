"""
Spectral-profile consistency of RFI peaks within radio-service allocations.

Research question
-----------------
Do RFI peaks detected within the same radio-service frequency allocation exhibit
similar spectral characteristics, how stable are these characteristics over
time, and are there distinct groups of emissions within the same allocation?

Data: results/master/metrics_per_peak_master.csv (unified catalogue: 4 observations, scans 000/001 in
both polarisations, same method for all, native cadence).  Shapes are measured on the
mean active spectrum of each peak (B99 = interpolated ITU estimator); temporal CVs over
the individual active spectra.  Low-reliability peaks (band roll-off) are excluded.

Outputs are written to results/analysis/13_service_variation_and_consistency/service_profile/ (tables + figures).

Sections
  1. Within-service similarity     (dispersion ratios, PERMANOVA, silhouettes)
  2. Sub-groups within a service   (GMM + BIC, bootstrap stability, cluster profiles)
  3. Temporal stability            (within-scan CV, cross-scan / cross-polarisation /
                                    cross-observation repeatability of matched emitters,
                                    service-level shift between observations)
"""
from __future__ import annotations

import warnings
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import adjusted_rand_score, silhouette_samples, silhouette_score
from sklearn.mixture import GaussianMixture

warnings.filterwarnings("ignore", category=RuntimeWarning)

PIPELINE = Path(__file__).resolve().parents[1]          # RFI_pipeline/
if str(PIPELINE) not in sys.path:
    sys.path.insert(0, str(PIPELINE))
from rfi import load_config, results                     # noqa: E402

CFG = load_config()
OUT = Path(results.analysis_dir('13_service_variation_and_consistency/service_profile', CFG))
RNG = np.random.default_rng(20231103)

CHAN_KHZ = 26.702880859375
MATCH_TOL_KHZ = 2 * CHAN_KHZ          # same emitter if centre within 2 channels
EMITTER_BIN_MHZ = 2.0                 # one-per-emitter de-duplication (as in notes)
MIN_N_SERVICE = 5
MIN_N_CLUSTER = 15
N_PERM = 9999
N_BOOT = 200
OBS_ORDER: list[str] = []             # observation dates, filled by load()
OBS_COLOURS = ["#1f77b4", "#2ca02c", "#ff7f0e", "#d62728", "#9467bd"]
OBS_MARKERS = ["o", "s", "D", "^", "v"]
LAG_OBS = "different observation (1-5 months)"

# Profile features: log widths (well-resolved ones first) + skewness.
LOG_METRICS = ["B99", "B20", "B10", "FWHM"]
FEATURES = ["logB99", "logB20", "logB10", "logFWHM", "S"]
# Clustering uses the resolved metrics only (FWHM < 2 channels, i.e. resolution-limited, for ~74 % of peaks).
CLUSTER_FEATURES = ["logB99", "logB10", "S"]


# --------------------------------------------------------------------------- #
# Data
# --------------------------------------------------------------------------- #
def load() -> pd.DataFrame:
    df = pd.read_csv(results.master_path(CFG))
    df = df[~df["low_reliability"]].copy()                 # band roll-off excluded
    df["service"] = df["band"].where(~df["is_gap"], "Gap (no allocation)")
    for m in LOG_METRICS:
        df[f"log{m}"] = np.log10(df[m].clip(lower=CHAN_KHZ))
    # B99 < FWHM is not physical (see notes, sec. 5) -> drop those peaks.
    df["b99_invalid"] = df["B99"] < df["FWHM"]
    df = df[~df["b99_invalid"]].copy()
    # peak-height proxy (A is integrated power, so A itself scales with width)
    # shape metrics can be undefined for 1-2 channel lines (no level crossing / no skew)
    n0 = len(df)
    df = df.dropna(subset=LOG_METRICS + ["S"]).copy()
    print(f"{n0 - len(df)} peaks dropped with an undefined shape metric (B99/B20/B10/S)")
    df["logH"] = np.log10(df["A"].where(df["A"] > 0) / (df["FWHM"] / CHAN_KHZ))
    df["obs"] = df["obs_date"].astype(str)                  # e.g. '2023-03-11'
    OBS_ORDER[:] = sorted(df["obs"].unique())
    df["scan_no"] = df["scan_id"].str.slice(0, 8)
    df["emitter_bin"] = (df["f_ref_MHz"] // EMITTER_BIN_MHZ).astype(int)
    df["emitter2MHz"] = df["service"] + "|" + df["emitter_bin"].astype(str)
    return df.reset_index(drop=True)


def zscore(X: np.ndarray) -> np.ndarray:
    med = np.nanmedian(X, 0)
    mad = stats.median_abs_deviation(X, axis=0, scale="normal", nan_policy="omit")
    return (X - med) / mad


def one_per_emitter(df: pd.DataFrame) -> pd.DataFrame:
    """Median feature vector per 2-MHz emitter bin."""
    agg = df.groupby(["service", "emitter2MHz"])[FEATURES + ["f_ref_MHz"]].median()
    return agg.reset_index()


# --------------------------------------------------------------------------- #
# 1. Within-service similarity
# --------------------------------------------------------------------------- #
def permanova(X: np.ndarray, labels: np.ndarray, n_perm: int = N_PERM):
    """One-way PERMANOVA on Euclidean distances (R^2, pseudo-F, permutation p)."""
    X = X - X.mean(0)
    sst = (X ** 2).sum()

    def ssw(lab):
        s = 0.0
        for g in np.unique(lab):
            Xi = X[lab == g]
            s += ((Xi - Xi.mean(0)) ** 2).sum()
        return s

    k, n = len(np.unique(labels)), len(labels)
    w = ssw(labels)
    F = ((sst - w) / (k - 1)) / (w / (n - k))
    perm = np.array([ssw(RNG.permutation(labels)) for _ in range(n_perm)])
    Fp = ((sst - perm) / (k - 1)) / (perm / (n - k))
    p = (1 + (Fp >= F).sum()) / (n_perm + 1)
    return 1 - w / sst, F, p


def section1(df: pd.DataFrame):
    keep = df["service"].map(df["service"].value_counts()) >= MIN_N_SERVICE
    d = df[keep & (df["service"] != "Other")]

    # (a) robust dispersion per service vs pooled dispersion
    rows = []
    pooled = {f: stats.median_abs_deviation(d[f], scale="normal") for f in FEATURES}
    for svc, g in d.groupby("service"):
        r = {"service": svc, "n_peaks": len(g), "n_emitters": g["emitter2MHz"].nunique()}
        for f in FEATURES:
            mad = stats.median_abs_deviation(g[f], scale="normal")
            r[f"{f}_median"] = g[f].median()
            r[f"{f}_MAD"] = mad
            r[f"{f}_disp_ratio"] = mad / pooled[f]
        rows.append(r)
    disp = pd.DataFrame(rows).sort_values("logB99_median")
    disp.to_csv(OUT / "s1_within_service_dispersion.csv", index=False)

    # (b) PERMANOVA (multivariate) + per-feature epsilon^2, all peaks & one-per-emitter
    res = []
    em = one_per_emitter(d)
    for label, data in [("all_peaks", d), ("one_per_emitter", em)]:
        for feats, name in [(FEATURES, "all_features"),
                            (CLUSTER_FEATURES, "resolved_features")]:
            X = zscore(data[feats].to_numpy())
            r2, F, p = permanova(X, data["service"].to_numpy())
            res.append({"unit": label, "features": name, "n": len(data),
                        "R2": r2, "pseudoF": F, "p_perm": p})
        for f in FEATURES:
            groups = [g[f].to_numpy() for _, g in data.groupby("service")]
            H, p = stats.kruskal(*groups)
            k, n = len(groups), len(data)
            res.append({"unit": label, "features": f, "n": n,
                        "R2": (H - k + 1) / (n - k), "pseudoF": H, "p_perm": p})
    perm = pd.DataFrame(res)
    perm.to_csv(OUT / "s1_service_effect.csv", index=False)

    # (c) silhouette by service (how distinct each service's profile is)
    X = zscore(em[CLUSTER_FEATURES].to_numpy())
    sil = silhouette_samples(X, em["service"])
    silt = (em.assign(sil=sil).groupby("service")["sil"]
            .agg(["median", "mean", lambda s: (s > 0).mean()])
            .rename(columns={"<lambda_0>": "frac_positive"}))
    silt.to_csv(OUT / "s1_service_silhouette.csv")

    # Figure: per-service distributions
    order = disp["service"].tolist()
    fig, axes = plt.subplots(1, 4, figsize=(17, 6), sharey=True)
    for ax, f in zip(axes, ["logB99", "logB10", "logFWHM", "S"]):
        data_ = [d.loc[d["service"] == s, f] for s in order]
        ax.boxplot(data_, vert=False, showfliers=False, widths=0.6)
        for i, x in enumerate(data_):
            ax.scatter(x, np.full(len(x), i + 1) + RNG.uniform(-.2, .2, len(x)),
                       s=8, alpha=.5,
                       c=[OBS_COLOURS[OBS_ORDER.index(o)] for o in d.loc[x.index, "obs"]])
        ax.set_xlabel(f + (" [log10 kHz]" if f.startswith("log") else ""))
        if f == "logFWHM":
            ax.axvline(np.log10(2 * CHAN_KHZ), ls=":", c="k", lw=1)
        ax.grid(alpha=.3)
    axes[0].set_yticks(range(1, len(order) + 1), order)
    fig.suptitle("Spectral profile by service (colour = observation: "
                 + ", ".join(f"{c} {o}" for c, o in zip(["blue", "green", "orange", "red"], OBS_ORDER))
                 + "; dotted = 2-channel limit)")
    fig.tight_layout()
    fig.savefig(OUT / "s1_profiles_by_service.png", dpi=150)
    plt.close(fig)
    return disp, perm, silt


# --------------------------------------------------------------------------- #
# 2. Sub-groups within a service
# --------------------------------------------------------------------------- #
def fit_gmm(X, kmax=4):
    bics, models = [], []
    for k in range(1, kmax + 1):
        if len(X) < 5 * k:
            break
        g = GaussianMixture(k, covariance_type="diag", n_init=10, random_state=0).fit(X)
        bics.append(g.bic(X))
        models.append(g)
    return np.array(bics), models


def section2(df: pd.DataFrame):
    summ, prof = [], []
    d = df[df["service"] != "Other"].copy()
    d["subgroup"] = -1
    for svc, g in d.groupby("service"):
        if len(g) < MIN_N_CLUSTER:
            continue
        X = zscore(g[CLUSTER_FEATURES].to_numpy())
        bics, models = fit_gmm(X)
        k_best = int(np.argmin(bics)) + 1
        # require strong evidence (ΔBIC > 10) for k > 1
        if k_best > 1 and bics[0] - bics[k_best - 1] < 10:
            k_best = 1
        lab = models[k_best - 1].predict(X) if k_best > 1 else np.zeros(len(g), int)
        # order clusters by median B99
        order = pd.Series(g["logB99"].to_numpy()).groupby(lab).median().rank().astype(int) - 1
        lab = order.loc[lab].to_numpy()
        sil = silhouette_score(X, lab) if k_best > 1 else np.nan
        # bootstrap stability: refit on resamples, ARI vs full-data labels
        ari = []
        if k_best > 1:
            for _ in range(N_BOOT):
                idx = RNG.choice(len(X), len(X), replace=True)
                gb = GaussianMixture(k_best, covariance_type="diag", n_init=3,
                                     random_state=int(RNG.integers(1e9))).fit(X[idx])
                ari.append(adjusted_rand_score(lab, gb.predict(X)))
        # bimodality of log B99 alone (Sarle's coefficient; >0.555 suggests bimodal)
        b = g["logB99"]
        bc = (stats.skew(b) ** 2 + 1) / (stats.kurtosis(b) + 3 * (len(b) - 1) ** 2
                                          / ((len(b) - 2) * (len(b) - 3)))
        summ.append({"service": svc, "n": len(g), "k_selected": k_best,
                     "dBIC_k1_minus_best": bics[0] - bics.min(),
                     "silhouette": sil,
                     "bootstrap_ARI_median": np.median(ari) if ari else np.nan,
                     "bimodality_coef_logB99": bc})
        d.loc[g.index, "subgroup"] = lab
        for c in range(k_best):
            gc = g[lab == c]
            # do the members of other clusters sit at the same frequencies?
            prof.append({
                "service": svc, "subgroup": c, "n": len(gc),
                "n_emitters_2MHz": gc["emitter2MHz"].nunique(),
                "B99_med_kHz": gc["B99"].median(),
                "B99_IQR_kHz": f"{gc['B99'].quantile(.25):.0f}-{gc['B99'].quantile(.75):.0f}",
                "B10_med_kHz": gc["B10"].median(),
                "FWHM_med_kHz": gc["FWHM"].median(),
                "S_med": gc["S"].median(),
                "f_range_MHz": f"{gc['f_ref_MHz'].min():.1f}-{gc['f_ref_MHz'].max():.1f}",
                "pct_high_level": 100 * (gc["detection_level"] == "high").mean(),
                "n_observations": gc["obs"].nunique(),
                "pct_H_pol": 100 * (gc["pol_code"] == "P0").mean(),
                "pct_n_bins_gt1": 100 * (gc["n_bins"] > 1).mean(),
                "median_A": gc["A"].median(),
                "median_height_proxy": 10 ** gc["logH"].median(),
            })
        # association of sub-group with frequency / level / observation
        if k_best > 1:
            for var in ["detection_level", "obs", "pol_code"]:
                ct = pd.crosstab(lab, g[var])
                if ct.shape[1] > 1:
                    p = stats.chi2_contingency(ct)[1] if ct.values.min() >= 5 else \
                        (stats.fisher_exact(ct)[1] if ct.shape == (2, 2) else
                         stats.chi2_contingency(ct)[1])
                    summ[-1][f"p_assoc_{var}"] = p
            H, p = stats.kruskal(*[g.loc[lab == c, "f_ref_MHz"] for c in range(k_best)])
            summ[-1]["p_assoc_frequency"] = p
            summ[-1]["emitter_purity"] = (
                pd.Series(lab, index=g.index).groupby(g["emitter2MHz"])
                .agg(lambda s: s.value_counts(normalize=True).iloc[0]).mean())
    summ = pd.DataFrame(summ)
    prof = pd.DataFrame(prof)
    # SNR check: does width track peak height inside a service?
    snr = pd.DataFrame([{"service": svc, "n": len(g),
                         **{f"rho_{m}_vs_height": stats.spearmanr(g[m], g["logH"])[0]
                            for m in ["logB99", "logB10", "logFWHM"]}}
                        for svc, g in d.groupby("service") if len(g) >= MIN_N_CLUSTER])
    snr.to_csv(OUT / "s2_width_vs_height.csv", index=False)
    summ.to_csv(OUT / "s2_subgroup_selection.csv", index=False)
    prof.to_csv(OUT / "s2_subgroup_profiles.csv", index=False)
    d[["master_uid", "service", "subgroup"]].to_csv(OUT / "s2_peak_subgroups.csv", index=False)

    # Figure: B99 vs frequency, coloured by sub-group, per service
    svcs = summ["service"].tolist()
    nc = 3
    nr = int(np.ceil(len(svcs) / nc))
    fig, axes = plt.subplots(nr, nc, figsize=(16, 4 * nr))
    for ax, svc in zip(axes.flat, svcs):
        g = d[d["service"] == svc]
        for c, gc in g.groupby("subgroup"):
            for obs, mk in zip(OBS_ORDER, OBS_MARKERS):
                h = gc[gc["obs"] == obs]
                ax.scatter(h["f_ref_MHz"], h["B99"] / 1e3, marker=mk, s=18,
                           c=f"C{c}", alpha=.7, label=f"grp {c} {obs}")
        ax.set_yscale("log")
        k = summ.set_index("service").loc[svc, "k_selected"]
        ax.set_title(f"{svc} (k={k})", fontsize=10)
        ax.set_xlabel("f [MHz]")
        ax.set_ylabel("B99 [MHz]")
        ax.grid(alpha=.3)
        ax.legend(fontsize=6)
    for ax in list(axes.flat)[len(svcs):]:
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(OUT / "s2_subgroups_B99_vs_freq.png", dpi=150)
    plt.close(fig)
    return summ, prof, d


# --------------------------------------------------------------------------- #
# 3. Temporal stability
# --------------------------------------------------------------------------- #
def lag_class(a, b):
    if a["obs"] != b["obs"]:
        return LAG_OBS
    if a["scan_no"] == b["scan_no"]:
        return "simultaneous (other pol.)"
    return "minutes (scan 000 vs 001)"


def match_pairs(df):
    """All pairs of peaks in different scan/pol sets, same service, |Δf| ≤ 2 ch."""
    rows = []
    d = df.reset_index(drop=True)
    f = d["f_ref_kHz"].to_numpy()
    key = (d["observation"] + d["scan_id"]).to_numpy()
    svc = d["service"].to_numpy()
    for i in range(len(d)):
        js = np.where((np.abs(f - f[i]) <= MATCH_TOL_KHZ) & (key != key[i])
                      & (svc == svc[i]) & (np.arange(len(d)) > i))[0]
        for j in js:
            r = {"i": i, "j": j, "service": svc[i], "lag": lag_class(d.loc[i], d.loc[j]),
                 "df_kHz": f[j] - f[i]}
            for m in FEATURES:
                r[f"d_{m}"] = d.loc[j, m] - d.loc[i, m]
            rows.append(r)
    return pd.DataFrame(rows)


def icc1(pairs, df, feat):
    """ICC(1) from pairs (each pair = 2 measurements of one emitter)."""
    a = df.loc[pairs["i"], feat].to_numpy()
    b = df.loc[pairs["j"], feat].to_numpy()
    X = np.c_[a, b]
    n, k = X.shape
    gm = X.mean()
    msb = k * ((X.mean(1) - gm) ** 2).sum() / (n - 1)
    msw = ((X - X.mean(1, keepdims=True)) ** 2).sum() / (n * (k - 1))
    return (msb - msw) / (msb + (k - 1) * msw)


def section3(df: pd.DataFrame, sub: pd.DataFrame):
    out = {}
    # (a) within-scan variability (time bins inside one scan)
    w = df[df["n_bins"] >= 3]
    cv_cols = ["B99_cv", "B10_cv", "FWHM_cv", "A_cv"]
    within = w.groupby("service")[cv_cols].median()
    within["n_peaks_nbins>=3"] = w.groupby("service").size()
    within.loc["ALL"] = list(w[cv_cols].median()) + [len(w)]
    within.to_csv(OUT / "s3a_within_scan_cv_by_service.csv")
    out["within"] = within

    # (v1 also read a noise-referenced variability table of the 2023-03-11 v1
    #  catalogue here; it does not exist for the v2 catalogue and is not used.)

    # (b) repeatability of matched emitters across scans / pol / observations
    pairs = match_pairs(df)
    pairs.to_csv(OUT / "s3b_matched_pairs.csv", index=False)
    rep = []
    for lag, P in list(pairs.groupby("lag")) + [("all", pairs)]:
        r = {"lag": lag, "n_pairs": len(P),
             "n_services": P["service"].nunique()}
        for m in FEATURES:
            dm = P[f"d_{m}"].abs()
            r[f"{m}_ICC1"] = icc1(P, df, m)
            r[f"{m}_med_absdiff"] = dm.median()
        r["pct_B99_within_x1.5"] = 100 * (P["d_logB99"].abs() < np.log10(1.5)).mean()
        rep.append(r)
    # baseline: random pairs of different emitters within the same service
    base = []
    for svc, g in df.groupby("service"):
        idx = g.index.to_numpy()
        if len(idx) < 4:
            continue
        for _ in range(50):
            i, j = RNG.choice(idx, 2, replace=False)
            if abs(df.at[i, "f_ref_kHz"] - df.at[j, "f_ref_kHz"]) > 1000:
                base.append({f"d_{m}": df.at[j, m] - df.at[i, m] for m in FEATURES})
    base = pd.DataFrame(base)
    r = {"lag": "baseline: different emitters, same service", "n_pairs": len(base)}
    for m in FEATURES:
        r[f"{m}_med_absdiff"] = base[f"d_{m}"].abs().median()
    r["pct_B99_within_x1.5"] = 100 * (base["d_logB99"].abs() < np.log10(1.5)).mean()
    rep.append(r)
    rep = pd.DataFrame(rep)
    rep.to_csv(OUT / "s3b_repeatability_by_lag.csv", index=False)
    out["rep"] = rep

    # per-service repeatability (pairs pooled across lags)
    ps = (pairs.assign(absB99=pairs["d_logB99"].abs(), absB10=pairs["d_logB10"].abs())
          .groupby(["service", "lag"])
          .agg(n_pairs=("i", "size"), med_abs_dlogB99=("absB99", "median"),
               med_abs_dlogB10=("absB10", "median")))
    ps.to_csv(OUT / "s3b_repeatability_by_service_lag.csv")
    out["ps"] = ps

    # do matched pairs keep the same sub-group?
    sg = sub.set_index(sub.index)["subgroup"]
    P = pairs.copy()
    P["sg_i"] = sg.loc[P["i"]].to_numpy()
    P["sg_j"] = sg.loc[P["j"]].to_numpy()
    P = P[(P["sg_i"] >= 0) & (P.groupby("service")["sg_i"].transform("max") >= 0)]
    multi = sub.groupby("service")["subgroup"].max()
    P = P[P["service"].map(multi) >= 1]
    sgk = (P.assign(same=P["sg_i"] == P["sg_j"]).groupby("lag")["same"]
           .agg(["size", "mean"]))
    sgk.to_csv(OUT / "s3b_subgroup_persistence.csv")
    out["sgk"] = sgk

    # (c) service-level shift between observations (one value per 2-MHz emitter per obs):
    #     Kruskal-Wallis across the observations with >= 3 emitters, effect size eps^2
    shift = []
    em = df.groupby(["service", "obs", "emitter2MHz"])[FEATURES].median().reset_index()
    for svc, g in em.groupby("service"):
        groups = {o: x for o, x in g.groupby("obs") if len(x) >= 3}
        if len(groups) < 2:
            continue
        r = {"service": svc, "n_obs": len(groups), **{f"n_em_{o}": len(x) for o, x in groups.items()}}
        for m in ["logB99", "logB10", "logFWHM", "S"]:
            H, p = stats.kruskal(*[x[m] for x in groups.values()])
            k, n = len(groups), sum(len(x) for x in groups.values())
            for o, x in groups.items():
                r[f"{m}_med_{o}"] = x[m].median()
            r[f"{m}_eps2"] = (H - k + 1) / (n - k)
            r[f"{m}_p"] = p
        shift.append(r)
    shift = pd.DataFrame(shift)
    # Holm correction over all tests
    pc = [c for c in shift.columns if c.endswith("_p")]
    flat = shift[pc].to_numpy().ravel()
    order = np.argsort(flat)
    m = len(flat)
    adj = np.empty(m)
    adj[order] = np.minimum(1, np.maximum.accumulate((m - np.arange(m)) * flat[order]))
    shift[[c + "_holm" for c in pc]] = adj.reshape(shift[pc].shape)
    shift.to_csv(OUT / "s3c_service_shift_between_observations.csv", index=False)
    out["shift"] = shift

    # Figure: repeatability scatter + |Δ| by lag
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    lags = ["simultaneous (other pol.)", "minutes (scan 000 vs 001)", LAG_OBS]
    for ax, m in zip(axes[:2], ["logB99", "logB10"]):
        for c, lag in enumerate(lags):
            P_ = pairs[pairs["lag"] == lag]
            ax.scatter(df.loc[P_["i"], m], df.loc[P_["j"], m], s=14, c=f"C{c}",
                       label=f"{lag} (n={len(P_)})", alpha=.7)
        lim = [df[m].min(), df[m].max()]
        ax.plot(lim, lim, "k-", lw=.8)
        for fct in [1.5]:
            ax.plot(lim, np.add(lim, np.log10(fct)), "k:", lw=.6)
            ax.plot(lim, np.subtract(lim, np.log10(fct)), "k:", lw=.6)
        ax.set_xlabel(f"{m} (1st detection)")
        ax.set_ylabel(f"{m} (repeat detection)")
        ax.legend(fontsize=7)
        ax.grid(alpha=.3)
    data_ = [pairs.loc[pairs["lag"] == l, "d_logB99"].abs() for l in lags] + \
            [base["d_logB99"].abs()]
    axes[2].boxplot(data_, showfliers=False)
    axes[2].set_xticks(range(1, 5), ["simult.\nother pol", "minutes", "other obs.\n(1-5 months)",
                                    "diff. emitter\nsame service"])
    axes[2].set_ylabel("|Δ log10 B99| [dex]")
    axes[2].axhline(np.log10(1.5), ls=":", c="k")
    axes[2].grid(alpha=.3)
    fig.suptitle("Repeatability of matched emitters (|Δf| ≤ 2 channels, same service)")
    fig.tight_layout()
    fig.savefig(OUT / "s3_repeatability.png", dpi=150)
    plt.close(fig)
    return out


def main():
    df = load()
    print(f"{len(df)} peaks (v2, reliable, B99 >= FWHM)")
    disp, perm, silt = section1(df)
    summ, prof, sub = section2(df)
    s3 = section3(df, sub.reindex(df.index).fillna({"subgroup": -1}))
    pd.set_option("display.width", 250, "display.max_columns", 40,
                  "display.float_format", "{:.3g}".format)
    print("\n== 1a dispersion\n", disp[["service", "n_peaks", "n_emitters"] +
          [c for c in disp.columns if c.endswith(("_median", "disp_ratio"))]].to_string(index=False))
    print("\n== 1b service effect\n", perm.to_string(index=False))
    print("\n== 1c silhouette\n", silt.to_string())
    print("\n== 2 subgroup selection\n", summ.to_string(index=False))
    print("\n== 2 subgroup profiles\n", prof.to_string(index=False))
    for k, v in s3.items():
        print(f"\n== 3 {k}\n", v.to_string())


if __name__ == "__main__":
    main()
