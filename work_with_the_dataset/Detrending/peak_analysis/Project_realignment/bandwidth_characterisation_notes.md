# Spectral bandwidth characterisation of the RFI master dataframe

*Notes for discussion. Written 2026-11-06.*

- **Analysis notebook:** `data_exploratory-master_dataframe.ipynb`, section 1.
- **Data:** `metrics_per_peak_master.csv`, which has 439 peaks from 2 observations (EDD_2023-03-11T14_58_01 and EDD_2023-08-07T15_07_54) and 3 scans.

## 1. Aim

The aim is to measure how wide the detected RFI signals are and to check whether RFI groups have different bandwidths. The groups are services, detection levels, observations and polarizations. The point is to judge which ITU-style bandwidth metrics are useful for characterising and classifying the RFI.

## 2. Metrics

| Metric | Definition | Unit |
|---|---|---|
| `B99` | Occupied bandwidth. It contains 99 % of the integrated power, with 0.5 % excluded on each side (ITU-R SM.328) | kHz |
| `FWHM` | Width at −3 dB, i.e. half of the peak power | kHz |
| `B10`, `B20`, `B30` | Width at −10, −20 and −30 dB below the peak (x-dB bandwidth) | kHz |
| `RBW` | `B99 / FWHM`. Shows how wide the skirts are compared with the core. It is about 2.19 for a Gaussian line | – |

Things to keep in mind when reading the results:

- The spectrometer channel spacing is **26.70 kHz**. A peak with FWHM below 2 channels (≈ 53 kHz) is not resolved.
- Bandwidths cover almost three decades (27 kHz to 12 MHz), so they are analysed on a log scale.
- The same emitter can appear in several scans, so the rows are not independent. Every group test was repeated with **one row per emitter**. An emitter here means all peaks of the same service that fall in the same 2 MHz frequency bin, giving 239 emitters from 438 peaks.
- Groups:
  - all "Gap:" bands were merged into one group, "Gap (no allocation)", with n = 31;
  - UMTS Uplink (n = 1) was moved to "Other";
  - non-parametric tests were used: Kruskal–Wallis with ε² across services, and Mann–Whitney with rank-biserial r for two-group splits.

## 3. How wide are the signals?

| Metric | 5 % | Q1 | Median | Q3 | 95 % |
|---|---|---|---|---|---|
| FWHM | 39 kHz | 47 kHz | **60 kHz** | 97 kHz | 1.0 MHz |
| B10 | 90 kHz | 181 kHz | **288 kHz** | 598 kHz | 5.1 MHz |
| B20 | 223 kHz | 441 kHz | **717 kHz** | 1.3 MHz | 7.4 MHz |
| B30 | 243 kHz | 481 kHz | **793 kHz** | 1.5 MHz | 7.5 MHz |
| B99 | 174 kHz | 414 kHz | **748 kHz** | 1.4 MHz | 7.4 MHz |
| RBW | 2.1 | 5.1 | **9.5** | 17.5 | 50.5 |

- **FWHM is mostly at the resolution limit.** The median FWHM is 2.3 channels, and 40 % of peaks (174 of 439) are narrower than 2 channels. So for most peaks FWHM measures the channel response, not the true width of the signal core. RBW is a ratio with FWHM in the denominator, so it has the same problem. B10 and the wider metrics are well resolved.
- **B99 has two populations:**
  - a narrowband population at about 0.3–1.5 MHz;
  - a wideband population at about 3–9 MHz.

  This is the clearest bandwidth feature for classification.
- **The width stops growing below −20 dB.** B20 ≈ B30 ≈ B99, with Spearman ρ = 0.96–1.00. Almost all the power lies inside the −20 dB width, so B30 adds nothing beyond B99.
- **The line shapes are not Gaussian.** The median RBW is about 9.5, compared with 2.19 for a Gaussian. The median B10/FWHM is about 4, compared with 1.82. Most signals have a narrow core and wide skirts, which fits modulated signals better than pure carriers. Part of this excess comes from FWHM being limited by resolution.

## 4. Do RFI groups have different bandwidths?

### By service

| Metric | ε² (all peaks) | ε² (one per emitter) | p (one per emitter) |
|---|---|---|---|
| FWHM | 0.06 | 0.00 | 0.54 (n.s.) |
| B10 | 0.12 | 0.06 | 5e-3 |
| B20 | 0.24 | 0.17 | 2e-7 |
| B30 | 0.27 | 0.19 | 3e-8 |
| **B99** | **0.27** | **0.19** | **3e-8** |
| RBW | 0.05 | 0.02 | 0.12 (n.s.) |

- **Services differ strongly in occupied bandwidth (B20, B30, B99)**, and the difference holds when each emitter is counted once.
- **Services do not differ in FWHM or RBW** once repeated emitters are removed. At this spectral resolution the core width does not separate services.
- By median B99, the services fall into three tiers:

  | Tier | Median B99 | Services |
  |---|---|---|
  | Narrow | 0.5–0.9 MHz | Wi-Fi/Bluetooth, Air Traffic Radar, LTE/5G 2600, Space Research/EESS, IMT 2300 |
  | Mixed | ≈ 1.5 MHz, wide IQR | Cellular GSM downlink, unallocated gaps |
  | Wide | 3–8 MHz | Mobile Satellite (≈ 3.2 MHz), UMTS downlink (≈ 4.0 MHz, very tight), DECT (≈ 7.8 MHz, n = 5) |

  The UMTS width fits a standard UMTS carrier with a chip rate of 3.84 Mchip/s.
- Some narrow-tier bands also contain wideband signals. For example, IMT 2300 has a cluster at about 5–8 MHz.

### Other splits

| Split | Median B99 | Effect size r | Comment |
|---|---|---|---|
| Detection level: high vs low | 3.2 MHz vs 0.65 MHz | +0.59 (large) | Partly confounded with service: 35 of the 56 high-level peaks are in GSM DL, Mobile Satellite or UMTS DL |
| Observation: 2023-03-11 vs 2023-08-07 | 0.69 vs 0.96 MHz | −0.13 (small) | |
| Polarization: H vs V | 0.64 vs 0.89 MHz | −0.21 (small) | P0 (H) only occurs in scan 001, so this mostly reflects which peaks each scan detected |

## 5. Six peaks with B99 smaller than FWHM

B99 should be larger than FWHM. For a Gaussian line B99 = 2.19 × FWHM. Even for an ideal rectangular spectrum B99 is only 1 % smaller than the FWHM. Six peaks break this, with RBW between 0.37 and 0.90, so their B99 values cannot be correct.

| Peak (`master_uid`) | Service | f (MHz) | FWHM (kHz) | B10 | B20 | B30 | **B99** | RBW | S |
|---|---|---|---|---|---|---|---|---|---|
| EDD_2023-03-11T14_58_01__scan_000_P1_ND0_peak76 | Air Traffic Radar | 2752.71 | 39.7 | 61.8 | 79.2 | 83.4 | **26.7** (1 ch) | 0.67 | +1.18 |
| EDD_2023-03-11T14_58_01__scan_000_P1_ND0_peak78 | Air Traffic Radar | 2774.74 | 59.2 | 101.5 | 126.2 | 128.7 | **53.4** (2 ch) | 0.90 | −0.48 |
| EDD_2023-03-11T14_58_01__scan_001_P0_ND0_peak51 | IMT 2300 (4G/5G) | 2374.81 | 57.9 | 78.5 | 87.7 | 88.6 | **26.7** (1 ch) | 0.46 | +0.02 |
| EDD_2023-03-11T14_58_01__scan_001_P0_ND0_peak95 | LTE / 5G (2600) | 2550.11 | 73.0 | 91.8 | 98.9 | 99.7 | **26.7** (1 ch) | 0.37 | +0.67 |
| EDD_2023-03-11T14_58_01__scan_001_P1_ND0_peak68 | LTE / 5G (2600) | 2538.60 | 59.3 | 96.6 | 121.1 | 123.6 | **53.4** (2 ch) | 0.90 | +0.61 |
| EDD_2023-08-07T15_07_54__scan_001_P0_ND0_peak25 | IMT 2300 (4G/5G) | 2335.15 | 38.1 | 84.5 | 94.7 | 95.7 | **26.7** (1 ch) | 0.70 | +1.14 |

### What the six have in common

- **They are all very narrow.** FWHM is 1.4–2.7 channels, B10 is 2.3–3.8 channels and B30 is under 130 kHz (fewer than 5 channels). They sit at the resolution limit and look like single, near-unmodulated carriers.
- **B99 is exactly 1 or 2 channel spacings** (26.7 or 53.4 kHz). The other metrics are interpolated and are not multiples of the channel spacing.
- **They are all low-level detections.**
- **They were all measured in a single time bin** (`n_bins = 1`). As a result they have no `fc_std` and no `*_cv`. Peaks seen in many time bins get the median over bins, which smooths out the quantisation. These six report one raw B99 measurement.
- **They all lie between 2.33 and 2.78 GHz**, in the IMT 2300, LTE 2600 and Air Traffic Radar bands. Five of the six come from the 2023-03-11 observation.
- They are 6 different emitters; none is the same signal seen in another scan.

### Why it happens

The B99 in the master table comes from the older function `_compute_b99` in `rfi_pipeline.py` (line 230). That function:

1. finds the channels where the cumulative power crosses 0.5 % and 99.5 %;
2. returns the distance between the **centres** of those two channels, with no interpolation.

As a result, B99 is rounded down to whole channels. It also leaves out roughly one channel of width, because the outer half of each edge channel is ignored. For a line only 2–3 channels wide, the 0.5 % and 99.5 % crossings land in neighbouring channels, or 2 channels apart, so B99 becomes 26.7 or 53.4 kHz. FWHM and Bx are interpolated between channels, so they can come out larger.

The pipeline's own injection test confirms this (`temporal_spectral_variability/tables/b99_validation.csv`, made by `b99_validation()` in `temporal_variability.py`). The test injects noise-free lines of known width:

| Injected line | True B99 | `_compute_b99` (legacy) | `b99_itu` (interpolated) |
|---|---|---|---|
| Gaussian, FWHM = 1 ch | 58 kHz | 27 kHz (−54 %) | 75 kHz (+29 %) |
| Gaussian, FWHM = 2 ch | 117 kHz | 80 kHz (−31 %) | 126 kHz (+8 %) |
| Gaussian, FWHM = 4 ch | 234 kHz | 214 kHz (−9 %) | 242 kHz (+3 %) |
| Rectangular, 1 ch wide | 26 kHz | 0 kHz (−100 %) | 53 kHz |

Across all widths tested, the legacy B99 is too small by about **20–40 kHz, roughly one channel**.

### Rough corrected values

These are estimates only, not measurements. If the six lines are close to Gaussian:

- B99 ≈ 2.19 × FWHM gives 83–160 kHz;
- B99 ≈ B20 / 1.17 gives 68–108 kHz.

Either way, the true B99 is probably about **70–160 kHz**, i.e. 3–6 channels, instead of the 27–53 kHz reported.

## 6. What this means for the rest of the analysis

- The six peaks show the B99 problem at its worst, but **the same bias affects every B99 in the master table**. Every value is about one channel (≈ 27 kHz) too small.
  - For most peaks this is small: B99 is above 267 kHz (10 channels) for 375 of 439 peaks, where the bias is under about 10 %. The service tiers and the narrow/wide populations are not affected.
  - It matters for the **64 peaks with B99 < 10 channels**, and especially the **13 peaks with B99 < 4 channels**. For these, B99, and therefore RBW, are biased low by 10–50 %.
- `b99_itu()` in `temporal_variability.py` already implements the interpolated ITU estimator, using bin edges and interpolation within each channel. The `temporal_spectral_variability` tables use it as `B99`, with the old value kept as `B99_legacy`. The per-scan `metrics_per_peak_*.csv` files that feed the master table still use the legacy version.
- Very narrow peaks have a further problem: even `b99_itu` overestimates a line only one channel wide (+29 % in the test). Below about 2 channels no estimator gives a reliable width; it can only give an upper limit.

## 7. Recommendations / open points for discussion

1. **Recompute B99 with `b99_itu`** in the per-scan metrics, i.e. use it in place of `_compute_b99` inside `rfi_pipeline.py`. Then rebuild the master dataframe and RBW. Rerun section 1 of the notebook to confirm that the service tiers are unchanged.
2. Until then, **flag the six peaks** (`B99 < FWHM`), and treat B99 and RBW as lower limits for peaks with B99 < 4 channels.
3. Add a **`resolved` flag** (FWHM ≥ 2 channels) to the master table. Use FWHM and RBW only for resolved peaks, or report them as upper limits otherwise.
4. For classification, use **B99 (or B20) as the main bandwidth feature**. Drop B30 because it duplicates B99, and keep B10 for shape. FWHM and RBW do not separate services at this resolution.
5. Before using detection level as an explanatory variable, separate its effect from the effect of service, for example by comparing within each service or with a model that includes both.
6. Open question: are the six narrow carriers at 2.33–2.78 GHz known transmitters (e.g. pilot tones, radar-band CW), or artefacts of the instrument? They were each seen in one time bin only.

## 8. Bandwidth by frequency allocation

Detections are grouped by the frequency allocation (`band`) they fall in. Gaps between allocations are kept as separate groups and shown in *italics*. Rows are sorted by median B99.

- All widths are in kHz.
- `CV` = std/mean of B99.
- `QCD` = (Q3−Q1)/(Q3+Q1) of B99. This is a robust spread measure that one outlier cannot move much.
- CV and QCD are only given for n ≥ 5.
- Source: notebook section 1.9. The full table, including frequency range, % high-level and % unresolved, is in `bandwidth_by_allocation.csv`.

| Allocation | n | B99 median [Q1–Q3] | B99 min–max | FWHM | B10 | B20 | B30 | CV | QCD |
|---|---|---|---|---|---|---|---|---|---|
| *Gap: EESS to IMT-2300* | 8 | **447** [290–718] | 160–1362 | 70 | 262 | 415 | 521 | 0.72 | 0.42 |
| Wi-Fi / Bluetooth (ISM) | 70 | **527** [347–848] | 160–1389 | 57 | 239 | 498 | 593 | 0.53 | 0.42 |
| Air Traffic Radar | 80 | **534** [314–711] | 27–1522 | 58 | 235 | 576 | 597 | 0.59 | 0.39 |
| *Gap: LTE 2600 to Radar* | 3 | **587** [347–814] | 107–1041 | 60 | 170 | 651 | 653 | – | – |
| LTE / 5G (2600 band) | 53 | **587** [374–881] | 27–6783 | 49 | 255 | 544 | 657 | 1.21 | 0.40 |
| Space Research / EESS | 54 | **761** [454–1252] | 187–7544 | 59 | 288 | 691 | 822 | 1.26 | 0.47 |
| IMT 2300 (4G/5G) | 77 | **854** [454–4713] | 27–7797 | 66 | 292 | 862 | 928 | 1.19 | 0.82 |
| Cellular GSM Downlink | 18 | **1462** [547–8351] | 267–12283 | 70 | 256 | 947 | 1398 | 0.98 | 0.88 |
| *Gap: ISM to LTE 2600* | 19 | **1549** [1462–2490] | 427–6836 | 83 | 632 | 1541 | 1611 | 0.62 | 0.26 |
| Mobile Satellite | 40 | **3164** [1415–4686] | 587–8465 | 102 | 1692 | 3414 | 4065 | 0.70 | 0.54 |
| UMTS Downlink | 10 | **4032** [3985–4056] | 53–4059 | 875 | 3998 | 4261 | 4294 | 0.45 | 0.01 |
| UMTS Uplink | 1 | **4192** [4192–4192] | 4192–4192 | 220 | 529 | 4291 | 4293 | – | – |
| *Gap: GSM DL to GSM UL* | 1 | **6622** [6622–6622] | 6622–6622 | 129 | 2148 | 6378 | 6806 | – | – |
| DECT Phones | 5 | **7824** [7156–8278] | 6943–10281 | 405 | 5093 | 7993 | 7995 | 0.16 | 0.07 |

**Main points**

- **Narrow allocations** (median B99 ≈ 0.45–0.85 MHz): Wi-Fi/Bluetooth, Air Traffic Radar, LTE 2600, EESS, IMT 2300 and the neighbouring gaps. Their FWHM is ≈ 50–70 kHz, i.e. at the resolution limit, so their cores are not resolved.
- **Wide allocations:**
  - Mobile Satellite: ≈ 3.2 MHz;
  - UMTS Downlink: ≈ 4.0 MHz;
  - DECT: ≈ 7.8 MHz;
  - GSM Downlink and the ISM→LTE gap sit in between, at ≈ 1.5 MHz.
- **Most consistent:**
  - UMTS Downlink has an IQR of only 70 kHz and a QCD of 0.01, consistent with one standard carrier width. Its CV is 0.45, but that comes entirely from one 53 kHz outlier, which is why CV alone is misleading here.
  - DECT has a CV of 0.16.
- **Mixed:** IMT 2300, GSM Downlink, EESS and LTE 2600 have CV ≥ 1. Each contains both narrowband and wideband signals, so the allocation alone will not predict their bandwidth.
- Groups with n < 5 are shown for completeness only: UMTS Uplink, the GSM DL→UL gap and the LTE→Radar gap.
- B99 is still the legacy estimate, which is about 1 channel too small (see section 5). Recomputing it with `b99_itu` would change the narrow allocations by ≲ 5–10 % and the wide ones negligibly.
