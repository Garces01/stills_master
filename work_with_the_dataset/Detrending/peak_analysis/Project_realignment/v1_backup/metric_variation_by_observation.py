"""
Within-observation temporal variation of spectral metrics, by operating service.

For each observation separately, every peak's metrics were measured in each time
bin of the scan in which it was detected (metrics_time_summary_<scan>.csv holds the
per-peak mean / std / cv over those bins). This script summarises that variation
per service:

  * CV over time bins   for B99, B10, B20, FWHM, A   (scale-free widths / power)
  * std over time bins  for S (skewness, centred on 0 -> CV meaningless)
                        and fc (centre-frequency drift, kHz)

Only peaks detected in >= MIN_BINS time bins are used (a CV from 1-2 bins is not
meaningful). Peaks with B99 < FWHM in the master table are excluded.

Outputs -> ./metric_variation_by_observation/
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

HERE = Path(__file__).resolve().parent
OUT = HERE / "metric_variation_by_observation"
OUT.mkdir(exist_ok=True)
MIN_BINS = 3
MIN_PEAKS_PLOT = 3
CV_METRICS = ["B99", "B10", "B20", "FWHM", "A"]
STD_METRICS = ["S", "fc"]
OBS_LABEL = {"EDD_2023-03-11T14_58_01": "Observation 2023-03-11",
             "EDD_2023-08-07T15_07_54": "Observation 2023-08-07"}


def load_time_summaries() -> pd.DataFrame:
    rows = []
    for f in sorted(HERE.glob("EDD_*/scan_*/metrics_time_summary_*.csv")):
        t = pd.read_csv(f, header=[0, 1], index_col=0)
        t.columns = [a if b.startswith("Unnamed") else f"{a}_{b}" for a, b in t.columns]
        t.index.name = "peak_group"
        t = t.reset_index()
        t["observation"] = f.parts[-3]
        t["scan_id"] = f.parent.name
        rows.append(t)
    return pd.concat(rows, ignore_index=True)


def service_label(df):
    s = df["band"].where(~df["is_gap"], "Gap (no allocation)")
    return s.replace({"UMTS Uplink": "Other"})


def main():
    master = pd.read_csv(HERE / "metrics_per_peak_master.csv")
    master = master[master["B99"] >= master["FWHM"]].copy()
    master["service"] = service_label(master)
    ts = load_time_summaries()
    keep = ["observation", "scan_id", "peak_group"]
    d = master.merge(ts.drop(columns=["scan_type", "polarization", "detection_level",
                                      "f_ref_kHz", "n_bins"]),
                     on=keep, how="left", validate="1:1")
    d = d[d["n_bins"] >= MIN_BINS].copy()
    d["fc_std_kHz"] = d["fc_std_y"] if "fc_std_y" in d else d["fc_std"]
    d["S_std"] = d["S_std"]
    var_cols = [f"{m}_cv" for m in CV_METRICS]
    # master has *_cv already; time summary gives the same as <m>_cv -> after merge
    # pandas suffixes them _x/_y; take the time-summary (_y) version.
    for m in CV_METRICS:
        if f"{m}_cv_y" in d:
            d[f"{m}_cv"] = d[f"{m}_cv_y"]
    all_cols = var_cols + ["S_std", "fc_std_kHz"]
    d[["master_uid", "observation", "scan_id", "service", "detection_level",
       "f_ref_MHz", "n_bins"] + all_cols].to_csv(OUT / "per_peak_variation.csv", index=False)

    # ---- table: per observation x service ---------------------------------
    def q(s):
        return f"{s.median():.3g} [{s.quantile(.25):.3g}–{s.quantile(.75):.3g}]"

    tab, tests = [], []
    for obs, g in d.groupby("observation"):
        for svc, h in g.groupby("service"):
            r = {"observation": OBS_LABEL[obs], "service": svc, "n_peaks": len(h),
                 "median_n_bins": h["n_bins"].median(),
                 "pct_high_level": 100 * (h["detection_level"] == "high").mean()}
            for c in all_cols:
                r[c + " median [IQR]"] = q(h[c])
            for m in ["B99", "B10", "A"]:
                r[f"pct_{m}_cv>0.2"] = 100 * (h[f"{m}_cv"] > 0.2).mean()
            tab.append(r)
        # do services differ in temporal variability within this observation?
        g2 = g[g["service"].map(g["service"].value_counts()) >= MIN_PEAKS_PLOT]
        for c in all_cols:
            groups = [x[c].dropna() for _, x in g2.groupby("service")]
            H, p = stats.kruskal(*groups)
            k, n = len(groups), sum(map(len, groups))
            tests.append({"observation": OBS_LABEL[obs], "metric": c, "k_services": k,
                          "n": n, "H": H, "p": p, "epsilon_sq": (H - k + 1) / (n - k)})
    tab = pd.DataFrame(tab)
    tests = pd.DataFrame(tests)
    tab.to_csv(OUT / "variation_by_observation_service.csv", index=False)
    tests.to_csv(OUT / "service_difference_tests.csv", index=False)

    # ---- figure 1: boxplots, one column per observation ---------------------
    services = (d.groupby("service")["B99"].median().sort_values().index.tolist())
    labels = {"B99_cv": "CV of B99", "B10_cv": "CV of B10", "B20_cv": "CV of B20",
              "FWHM_cv": "CV of FWHM", "A_cv": "CV of A (integrated power)",
              "S_std": "std of S (skewness)", "fc_std_kHz": "std of fc [kHz]"}
    obs_list = sorted(d["observation"].unique())
    fig, axes = plt.subplots(len(all_cols), 2, figsize=(14, 3.0 * len(all_cols)),
                             sharex="row")
    for col, obs in enumerate(obs_list):
        g = d[d["observation"] == obs]
        for row, c in enumerate(all_cols):
            ax = axes[row, col]
            svcs = [s for s in services if (g["service"] == s).sum() >= 1]
            data = [g.loc[g["service"] == s, c].dropna() for s in svcs]
            ax.boxplot([x if len(x) >= MIN_PEAKS_PLOT else [] for x in data],
                       vert=False, showfliers=False, widths=.6)
            for i, (s, x) in enumerate(zip(svcs, data)):
                hl = g.loc[x.index, "detection_level"] == "high"
                y = np.full(len(x), i + 1.0) + np.random.default_rng(0).uniform(-.2, .2, len(x))
                ax.scatter(x[~hl], y[~hl], s=10, c="C0", alpha=.6)
                ax.scatter(x[hl], y[hl], s=18, c="C3", marker="D", alpha=.8)
            ax.set_yticks(range(1, len(svcs) + 1),
                          [f"{s} (n={len(x)})" for s, x in zip(svcs, data)], fontsize=7)
            if c != "S_std":
                ax.set_xscale("log")
            if c.endswith("_cv"):
                ax.axvline(0.2, ls=":", c="k", lw=.8)
            ax.set_xlabel(labels[c], fontsize=8)
            ax.grid(alpha=.3)
            if row == 0:
                ax.set_title(f"{OBS_LABEL[obs]}  ({len(g)} peaks, ≥{MIN_BINS} time bins)")
    fig.suptitle("Within-observation temporal variation of metrics by service "
                 "(blue = low-level, red = high-level peak; dotted = CV 0.2)", y=1.0)
    fig.tight_layout()
    fig.savefig(OUT / "variation_by_service_per_observation.png", dpi=150,
                bbox_inches="tight")
    plt.close(fig)

    # ---- figure 2: heatmap of median variation, side by side ---------------
    fig, axes = plt.subplots(1, 2, figsize=(16, 5.5), sharey=False,
                             gridspec_kw={"wspace": 0.55})
    for ax, obs in zip(axes, obs_list):
        g = d[d["observation"] == obs]
        M = (g.groupby("service")[all_cols].median().reindex(services))
        n = g["service"].value_counts().reindex(services).fillna(0).astype(int)
        # normalise each column by its overall median for the colour scale
        Z = np.log10(M / d[all_cols].abs().median())
        im = ax.imshow(Z, cmap="RdBu_r", vmin=-1, vmax=1, aspect="auto")
        for i in range(M.shape[0]):
            for j in range(M.shape[1]):
                v = M.iat[i, j]
                if np.isfinite(v):
                    ax.text(j, i, f"{v:.2g}", ha="center", va="center", fontsize=7,
                            color="k" if n.iat[i] >= MIN_PEAKS_PLOT else "0.6")
        ax.set_xticks(range(len(all_cols)), [labels[c].replace(" (integrated power)", "")
                                             for c in all_cols], rotation=40, ha="right",
                      fontsize=8)
        ax.set_yticks(range(len(services)), [f"{s} (n={n[s]})" for s in services],
                      fontsize=8)
        ax.set_title(OBS_LABEL[obs])
    fig.colorbar(im, ax=axes, label="log10( median / overall median )", shrink=.8)
    fig.suptitle("Median temporal variation per service (grey text: < 3 peaks)")
    fig.savefig(OUT / "variation_heatmap_per_observation.png", dpi=150,
                bbox_inches="tight")
    plt.close(fig)

    pd.set_option("display.width", 250, "display.max_columns", 30)
    print(tab.drop(columns=["pct_high_level"]).to_string(index=False))
    print(tests.to_string(index=False, float_format="{:.3g}".format))
    print("\npeaks used per observation:", d.groupby("observation").size().to_dict())


if __name__ == "__main__":
    main()
