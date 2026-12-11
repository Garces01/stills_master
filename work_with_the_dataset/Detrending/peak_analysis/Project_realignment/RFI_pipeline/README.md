# RFI pipeline: SKAMPI S-band RFI detection and temporal occupancy

One method, applied identically to every observation at the native spectrometer cadence (0.153 s), to find
RFI peaks, bound them (B99) and measure how often they are present (temporal occupancy).

The folder follows the methodology chapter: each step has one module of code (`rfi/`) and one notebook that
explains it on an example scan (`notebooks/01-05`). Every parameter is in `config.yaml`.

## Folder layout

```
RFI_pipeline/
├── README.md            this file
├── config.yaml          EVERY setting of the analysis (one section per step)
├── run_pipeline.py      steps 1-5 for all observations, then the master table
├── rfi/                 the method: functions only, one module per step
├── analysis/            analysis code used by the notebooks 10-13
├── notebooks/           01-05 explain the steps; 10-13 analyse the results
└── results/             everything the pipeline and the notebooks write
```

## The steps

| Step | Methodology | Code (`rfi/`) | Notebook | Settings (`config.yaml`) |
|---|---|---|---|---|
| 1 Data selection | Section 1 | `data.py` | `01_data_selection` | `data:` |
| 2 Baseline estimation and detrending | Section 2 | `baseline.py` | `02_baseline_detrending` | `baseline:` |
| 3 Statistical thresholding and peak identification | Section 3 | `detection.py` (+ `noise.py`) | `03_peak_identification` | `detection:` |
| 4 Peak isolation and boundary estimation (B99) | Section 4 | `isolation.py`, `metrics.py` | `04_peak_isolation_B99` | `isolation:` |
| 5 Temporal occupancy | Section 5 | `onoff.py`, `occupancy.py` | `05_temporal_occupancy` | `onoff:`, `occupancy:` |

`rfi/pipeline.py` chains the steps (`run_scan`, `run_observation`, `build_master`); `rfi/results.py` knows
where every output is and loads it back; `rfi/services.py` holds the frequency allocations; `rfi/plots.py`
the figures.

## How to run

Environment: **SKAMPIDATA** (`~/anaconda3/envs/SKAMPIDATA`), with the notebooks on the SKAMPIDATA kernel.
Notebook 13 also needs scikit-learn: `~/anaconda3/envs/SKAMPIDATA/bin/pip install scikit-learn`.

**1. Produce the results (only when the data or a setting changes)**, from this folder:

```bash
python run_pipeline.py                                   # all observations, then the master (~40 min each)
python run_pipeline.py --obs EDD_2023-08-07T15_07_54     # one observation (master rebuilt after)
python run_pipeline.py --master-only                     # only rebuild results/master/
nohup python run_pipeline.py > run.log 2>&1 &            # long run that survives a closed terminal
```

**2. Understand each step** (any order; each runs on one example scan):
`01_data_selection` → `02_baseline_detrending` → `03_peak_identification` → `04_peak_isolation_B99` →
`05_temporal_occupancy`. Notebook 02 caches the detrended example scan for 03-05.

**3. Analyse the results** (they only read `results/`, never recompute):

| Notebook | What it does | Was (in `Project_realignment/`) |
|---|---|---|
| `10_occupancy_by_service` | O_k per allocation, scan and observation; time-bin sensitivity | `rfi_temporal_occupancy.ipynb` |
| `11_master_catalogue_overview` | bandwidth and shape metrics by service, level, observation | `data_exploratory-master_dataframe.ipynb` |
| `12_metrics_vs_service` | measured bandwidths against the nominal service channels | `metric_comparison-operating_service.ipynb` |
| `13_service_variation_and_consistency` | variation in time, profile similarity, repeatability | `metric_variation_by_service_per_observation.ipynb` + `service_profile_consistency.py` |

## Changing a step

1. **A parameter:** edit `config.yaml`. Every run writes the settings it used to
   `results/<observation>/config_used.yaml`.
2. **Try it first:** in the step's notebook, `test = cfg.set(k_mean=6)` (any parameter name) and run the
   step with `test`; nothing is written.
3. **A method:** edit only that step's module; the other steps only see its output.
4. **Re-run from the step you changed:**

| You change… | Re-run |
|---|---|
| `data:` (step 1) | `run_pipeline.py`, then notebooks 10-13 |
| `baseline:` (step 2) | `run_pipeline.py`, then notebooks 10-13 |
| `detection:` (step 3) | `run_pipeline.py`, then notebooks 10-13 |
| `isolation:` (step 4) | `run_pipeline.py`, then notebooks 10-13 |
| `onoff:` (step 5) | `run_pipeline.py`, then notebooks 10-13 |
| `occupancy:` | notebooks 05 and 10 only |
| an analysis notebook | that notebook only |

Steps 4 and 5 always run together: the window of each peak is refined on its active spectra, which the ON/OFF
test of step 5 provides.

## Outputs (`results/`)

```
results/
├── <observation>/
│   ├── config_used.yaml               settings of the run
│   ├── metrics_per_peak_<obs>.csv     one row per peak, all scans
│   ├── tables/                        per scan: catalogue, power_timeseries, summary, events,
│   │                                  metrics_per_spectrum, metrics_per_peak, detection_stats (.npz)
│   └── waterfall/                     detrended spectra in noise units (quick look, ~80 MB per scan)
├── master/metrics_per_peak_master.csv all observations (input of notebooks 11-13)
├── analysis/<notebook>/               tables written by the notebooks
├── figures/<notebook>/                figures (when SAVE_FIGURES / SAVE is True)
└── examples/                          cached detrended example scan (notebooks 02-05; can be deleted)
```

## Relation to the parent folder `Project_realignment/`

This folder (inside `Project_realignment/`) was built on 2026-12-01 from the v2 code in the parent folder (`unified_catalogue.py`,
`temporal_variability.py`, `peak_power_timeseries.py`, `rfi_pipeline.py`, `rfi_temporal_occupancy.py`,
`temporal_plots.py`). The functions were moved unchanged into the step modules; only global constants were
replaced by `config.yaml` settings.

- **Check:** scan 000/P0 of 2023-08-07 was re-run with this code, and all its tables were identical to the v2
  results. The master table rebuilt here is identical to `Project_realignment/metrics_per_peak_master_v2.csv`.
- **Results:** `results/` was filled with copies of the v2 outputs, not re-computed.
- **Unchanged:** the files of `Project_realignment/` were not modified. It keeps the v1 method (`peak_analyses_t6`,
  `data_combination`, `master_dataframe`, `metrics_per_peak_master.csv`), the excluded observations
  (2023-07-22, 2023-08-09) and the other exploratory notebooks, as the archive.
- **Renamed:**
  - `metrics_per_peak_master_v2.csv` → `results/master/metrics_per_peak_master.csv`
  - `load_master_v2` → `results.load_master`
  - per-peak `temporal_occupancy` → `occupancy.peak_occupancy`
  - per-interval `temporal_occupancy` → `occupancy.interval_occupancy`
  - the private `_support`, `_split`, … helpers → `isolation.support`, `isolation.split_emitters`, …
