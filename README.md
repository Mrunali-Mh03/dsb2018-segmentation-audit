# DSB2018 Nucleus Segmentation Audit: Classical vs. 3-Class Patch U-Net

An audit of modality-specific nucleus segmentation and cross-domain transfer on the Data Science Bowl 2018 (`stage1_train`) dataset, evaluating how foreground probability calibration, scale-adaptive post-processing, and evaluation metric design affect reported domain-shift findings.

---

## Objective

**Pre-registered question:** Does a fluorescence-trained nucleus segmenter suffer a catastrophic cross-domain collapse (`≥ 50%` relative drop in median mAP compared against the **in-domain model on the same test set**) when evaluated blind on polarity-inverted histology images?

## Key Findings

* **No consistent catastrophic collapse under corrected decoding:** The apparent collapse at fixed `t_fg = 0.50` (`F437 → Histo = 0.038`) was largely a decoding artifact; under source-tuned thresholds the same model reaches **`0.196`** (a **5×** jump). Across the matrix, cross-domain transfer drops median mAP by **31–55%** depending on the reference arm, with only **1 of 4** comparisons clearing the pre-registered `50%` bar (`F80 → Histo`: `54.7%`).
* **Threshold miscalibration drives most of the apparent shift:** Roughly **57–61%** of the cross-domain performance gap is attributable to foreground decision-threshold mismatch rather than representation failure (`F437 → Histo`: `56.9%`; `H78 → Fluo`: `60.7%`).
* **U-Nets outperform the tuned classical baseline in both domains:** Source-tuned 3-class patch U-Nets beat the source-tuned scale-adaptive classical baseline on both `fluoTest` (`+0.048`, `p < 0.0001`) and `histoTest` (`+0.044`, `p = 0.0004`).
* **Marginal scaling return:** Increasing fluorescence training data 5.5× (`F80 → F437`) yields **`+0.022` mAP** (`p < 0.0001`)—statistically detectable, practically small.

## Audit Overview

```mermaid
flowchart TD
    A["DSB2018 stage1_train<br/>(dsb_splits.mat)"] --> B["Fluorescence: 546<br/>(437 train / 109 test)"]
    A --> C["Histology: 105<br/>(78 train / 27 test)"]

    B --> D["Classical Baseline<br/>(Adaptive h_rel = 0.15)"]
    B --> E["3-Class Patch U-Net<br/>F437 & F80 (subset)"]
    C --> F["3-Class Patch U-Net<br/>H78 (polarity-inverted)"]

    E & F --> G["Fixed t_fg = 0.50<br/>Apparent Anomaly:<br/>H78 > F437 on Fluo (+0.127)<br/>F437 → Histo = 0.038"]
    G --> H["Post-hoc Audit:<br/>Inductive t_fg Tuning<br/>(Source Train Only)"]

    H --> I["Source-Tuned 2×2 Matrix<br/>F437: t=0.95 | F80: t=0.90 | H78: t=0.85<br/>(imhmin decoding, h_rel = 0.15)"]
    D --> I

    I --> J["In-Domain Wins Both Domains<br/>Fluo: F437 0.645 > Classical 0.604<br/>Histo: H78 0.300 > Classical 0.235"]
    I --> K["Target-Calibrated Decomposition<br/>~57–61% Threshold Mismatch<br/>~39–43% Representation Mismatch"]

    style G fill:#fce8e6,stroke:#c5221f,color:#202124
    style H fill:#fef7e0,stroke:#b06000,color:#202124
    style I fill:#e8f0fe,stroke:#1967d2,color:#202124
    style J fill:#e6f4ea,stroke:#137333,color:#202124
    style K fill:#f3e8fd,stroke:#7627bb,color:#202124
```

---

## 1. Data & Split Hygiene

All trained models and reported tables use the frozen `dsb_splits.mat` split:

* **Fluorescence (`n = 546`):** `fluoTrain = 437`, `fluoTest = 109` (with `fluoTrain80 = 80` sampled as a **subset** of `fluoTrain`, not additional images).
* **Histology (`n = 105`):** `histoTrain = 78`, `histoTest = 27`.
* **Brightfield (excluded):** `19` images originally grouped as brightfield.
* **Known split-hygiene note (not applied):** Three low-saturation histology images were identified inside the excluded brightfield group. Moving them would restore `546 / 108 / 16` modality counts; they were **not** reassigned in `dsb_splits.mat`, so all models and tables in this repository reflect `n = 105` histology images (`78` train / `27` test).
* **Split integrity checks:** `Step_0_SplitData.m` asserts the frozen counts (`546` fluorescence, `105` histology), that `fluoTrain`/`fluoTest` and `histoTrain`/`histoTest` do not overlap, and that `fluoTrain80` is a strict subset of `fluoTrain`.
* **Split fingerprint:** `SHA-256` over the sorted, comma-joined image IDs of all four split lists begins **`2bc5c399ce85`**. `Step_0_SplitData.m` prints this on every run, so a reproduction can confirm it holds the exact published partition rather than a different one of the same size.

## 2. Evaluation Metrics

Throughout this audit, **`mAP`** follows the DSB2018 competition convention: the mean over IoU thresholds `0.50:0.05:0.95` of `TP / (TP + FP + FN)`—a thresholded Jaccard index, not mean average precision in the standard object-detection sense.

Early runs counted merges and splits using an IoU threshold, which undercounted merges on dense or size-heterogeneous clusters. Mid-project, this was replaced with a scale-invariant **ground-truth coverage** criterion (counting each GT object overlapped above threshold by a single predicted instance) in `eval_instances.m`. All tables below use the updated coverage-based metric.

## 3. Classical Baseline Diagnostics

Replacing the fixed `disk(15)` morphological structuring element with a scale-adaptive baseline (`h_rel = 0.15`, **source-tuned on `fluoTrain`**) lifted fluorescence median mAP from `0.436` to **`0.604`** (`Dice = 0.933`, `265` merges, `32` splits).

Decomposing where the **265** adaptive fluorescence merges occur on `fluoTest` (`n = 109`):

* **Rescued images (`Δ mAP > 0.15`, `n = 29`):** `35` merges (`13.2%` of total, `1.21` merges/img)
* **Other images (`n = 80`):** `230` merges (`86.8%` of total, `2.88` merges/img)

The remaining merges concentrate in the already-segmented images rather than being artifacts of the newly rescued ones.

---

## 4. Original Baseline vs. Source-Tuned 2×2 Matrix

### 4a. Original Fixed-Threshold Pipeline (`t_fg = 0.50`, pre-tuning)

At the default foreground threshold of `0.50`, the histology model (`H78`) appeared to outperform both fluorescence models on fluorescence test data (`H78 − F437 = +0.127`), and `F437 → Histo` appeared to collapse (moving from **`0.038` mAP / `0.639` Dice** here to **`0.196` mAP / `0.823` Dice** after tuning):

| Model | `t_fg` | `fluoTest` (`n = 109`) mAP | `fluoTest` Dice | `histoTest` (`n = 27`) mAP | `histoTest` Dice |
| --- | --- | --- | --- | --- | --- |
| **`F437` (Fluo, 437 imgs)** | `0.50` | `0.386` | `0.850` | `0.038` | `0.639` |
| **`F80` (Fluo, 80 imgs)** | `0.50` | `0.344` | `0.837` | `0.043` | `0.638` |
| **`H78` (Histo, 78 imgs)** | `0.50` | `0.502` | `0.903` | `0.200` | `0.829` |

### 4b. Source-Tuned 2×2 Matrix (Inductive, `imhmin`, `h_rel = 0.15`)

Each 3-class U-Net arm uses `imhmin(-bwdist(~seeds), h_rel * r_est)` decoding with its foreground probability threshold (`t_fg*`) tuned **inductively** on its own source training set. **Grid-selection rule:** each grid was extended until the selected optimum was interior rather than on a boundary. All four main-matrix arms had interior optima on their first grid (`F437-fluo`: `0.95`, declining at `0.97`/`0.98`; `F80-fluo`: `0.90`; `H78-fluo`: `0.70`; `H78-histo`: `0.85`, declining at `0.95`); only the supplementary `F437 → Histo` calibration required extension to `0.995`.

| Model / Baseline | Tuned Param (Source) | `fluoTest` (`n = 109`) mAP [IQR] | `fluoTest` Dice | `histoTest` (`n = 27`) mAP [IQR] | `histoTest` Dice |
| --- | --- | --- | --- | --- | --- |
| **`F437` (Fluo, 437 imgs)** | `t_fg* = 0.95` *(fluoTrain)* | **`0.645`** `[0.465, 0.812]` | **`0.953`** | `0.196` `[0.102, 0.276]` | `0.823` |
| **`F80` (Fluo, 80 imgs)** | `t_fg* = 0.90` *(fluoTrain)* | `0.602` `[0.408, 0.776]` | `0.945` | `0.136` `[0.089, 0.191]` | `0.791` |
| **`H78` (Histo, 78 imgs)** | `t_fg* = 0.85` *(histoTrain)* | `0.416` `[0.193, 0.656]` | `0.872` | **`0.300`** `[0.158, 0.371]` | **`0.884`** |
| **Classical Adaptive** | `h_rel = 0.15` *(fluoTrain)* | `0.604` `[0.406, 0.745]` | `0.933` | `0.235` *(Histo-Inv)* | `0.868` |

*Tuning-to-test transfer:* Thresholds selected on source training data transferred closely to held-out `fluoTest` (within `0.03` mAP), indicating the gain is calibration rather than overfitting:

| Model | `t_fg*` | `fluoTrain` peak mAP | `fluoTest` mAP at `t_fg*` |
| --- | --- | --- | --- |
| **`F437`** | `0.95` | `0.648` | `0.645` |
| **`F80`** | `0.90` | `0.616` | `0.602` |

### Paired Wilcoxon Signed-Rank Tests (Source-Tuned)

* **`fluoTest` (`n = 109`):**
  * `F437 − H78`: **`+0.166`** median diff (`F437` wins `96.3%`, `p < 0.0001`) — reverses the fixed-`0.50` anomaly (`−0.127`).
  * `F80 − H78`: **`+0.116`** (`83.5%`, `p < 0.0001`).
  * `F437 − F80`: **`+0.022`** (`70.6%`, `p < 0.0001`) — statistically detectable, practically marginal scaling gain from 5.5× more data.
  * `F437 − Classical Adaptive`: **`+0.048`** (`77.1%`, `p < 0.0001`).
* **`histoTest` (`n = 27`):**
  * `H78 − F437`: **`+0.085`** (`92.6%`, `p < 0.0001`).
  * `H78 − F80`: **`+0.128`** (`100.0%`, `p < 0.0001`).
  * `H78 − Classical Histo-Inv`: **`+0.044`** (`85.2%`, `p = 0.0004`).

Source-tuned 3-class U-Nets outperform the source-tuned scale-adaptive classical baseline on **both** domains.

---

## 5. Threshold vs. Representation Decomposition

Calibrating `t_fg` on **labelled target training data** separates decision-threshold mismatch from representation mismatch across both transfer directions:

| Metric | `F437 → Histo` (`n = 27`) | `H78 → Fluo` (`n = 109`) |
| --- | --- | --- |
| **In-domain reference** | `0.300` (`H78`, `t = 0.85`) | `0.645` (`F437`, `t = 0.95`) |
| **Target-calibrated** | `0.255` (`t = 0.990`, *histoTrain*) | `0.555` (`t = 0.70`, *fluoTrain*) |
| **Source-tuned (inductive)** | `0.196` (`t = 0.95`) | `0.416` (`t = 0.85`) |
| **Total gap** | `0.104` | `0.229` |
| **Threshold mismatch** | **`+0.059` (`56.9%`)** | **`+0.139` (`60.7%`)** |
| **Representation mismatch** | **`+0.045` (`43.1%`)** | **`+0.090` (`39.3%`)** |

In both directions, roughly **57–61%** of the cross-domain performance gap is attributable to foreground threshold miscalibration rather than representation failure (`F437 → Histo` paired gain: `+0.057`, `81.5%`, `p = 0.0011`).

*Reference-ceiling note:* On `histoTest`, the decomposition uses `H78`'s in-domain score (`0.300`, trained on 78 images) as the reference ceiling. Because `H78` is the smaller model overall, that target-calibrated `F437` reaches `0.255` against it suggests the ceiling itself is likely low, so the true representation component on histology may be understated.

---

## 6. Protocol Deviations & Methods Caveats

1. **Post-hoc `t_fg` tuning:** The initial pipeline used a fixed `t_fg = 0.50` across all arms. After observing an apparent cross-domain anomaly (`H78 → Fluo` outperforming `F437 → Fluo` at `0.50`), per-model `t_fg` tuning was added post hoc on each model's source training set.
2. **Unmatched training hyperparameters (untested):** Per-dataset inverse-frequency class weighting yielded different background weights (`0.17` for `F437`/`F80` vs. `0.23` for `H78`), and crops per image differed (`4` for `F437` vs. `10` for `F80`/`H78`). The background-weight asymmetry is a plausible, direction-consistent explanation for the miscalibration at `t_fg = 0.50`, but it was not tested directly—the planned matched retrain was dropped from the critical path.
3. **Pre-registered collapse criterion (`≥ 50%` relative drop):** Evaluated on both the original (`t_fg = 0.50`) and source-tuned pipelines. Under source tuning, only **1 of 4** comparisons triggered collapse (`F80 → Histo`: `54.7%`; `F437 → Histo`: `34.6%`; `H78 → Fluo`: `30.8%–35.5%`). With `n = 27` on `histoTest`, the defensible summary is a **31–55% relative drop** rather than a binary collapse verdict.
4. **Marker-controlled watershed rejected:** Replacing `imhmin(-bwdist(~seeds), h_rel * r_est)` with `imimposemin(-bwdist(~fg), seeds)` degraded all 6 arms by `−0.008` to `−0.034` mAP (`p ≤ 0.0003`); Step 3's `imhmin` decoding was retained.
5. **Fixed secondary thresholds, doubly transplanted `h_rel`, & seed ceiling:** Only `t_fg` was tuned; `seeds = (probInt >= 0.5) & (probBnd < 0.4)` remained hardcoded across all arms (a sweep of the boundary threshold over `0.20–0.40` moved `F437 → Fluo` median mAP by less than `0.01` and was not pursued; `Step_3c_BoundarySweep.m`), and `h_rel = 0.15` was carried over from the classical pipeline without re-optimization for eroded U-Net seeds. Both models produce seeds for only **~77–79%** of GT nuclei (`362` and `353` out of `460` over `10` images), capping instance recall.
6. **Target-calibration caveats:**
   * The `H78 → Fluo` target-calibrated score (`0.555` at `t_fg = 0.70`) originated from an inadvertent `fluoTrain` tuning run during debugging and is repurposed transparently as the target-calibrated condition.
   * `F437 → Histo` target calibration (`n = 78` `histoTrain` images) sits on a noisy plateau across `0.970–0.990` (`0.225`, `0.222`, `0.233`), and even at `t_fg = 0.990` still produces `325` merges / `137` splits on `histoTrain`. Likewise, `H78`'s `histoTrain` optimum is a near-tie (`0.324` at `0.85` vs. `0.323` at `0.90`).
   * Source-tuning sample sizes differ (`437` images for `F437`/`F80` vs. `78` for `H78`).

---

## 7. Repository Structure, Data & Reproduction

*(Note: `Step_2`—an earlier binary whole-image-resize U-Net—was superseded by the 3-class patch-based architecture in `Step_3` and is not reported here.)*

```text
├── Step_0_SplitData.m                  # Frozen modality split + count assertions
├── Step_1_PrepareAndClassical.m        # Initial classical baseline pipeline
├── Step_1b_AuditAndTune.m              # Classical baseline audit & imhmin tuning
├── Step_1c_DiagnoseFailures.m          # Classical failure-mode diagnostics
├── Step_1d_ScaleAdaptiveClassical.m    # Scale-adaptive classical baseline (h_rel = 0.15)
├── Step_3_PatchUNet_3Class.m           # 3-class patch U-Net training & imhmin evaluation
├── Step_3b1_PatchOccupancy.m           # Patch occupancy & class-weight diagnostic
├── Step_3b2_SeedSurvival.m             # Seed survival ceiling check (§6.5)
├── Step_3c_BoundarySweep.m             # Boundary probability threshold sweep (§6.5)
├── Step_3d_EvalMarkerWatershed.m       # Marker-controlled watershed comparison (§6.4)
├── Step_3e_FgThresholdSweep.m          # Fixed-0.50 vs t_fg sweep diagnostic (F437)
├── Step_3f_FgSweepAllModels.m          # Extended t_fg sweep on fluoTest (all 3 models)
├── Step_3g_TuneFgOnTrain.m             # Inductive t_fg tuning on fluoTrain
├── Step_3h_SourceTuned_2x2.m           # Final source-tuned 2x2 matrix + paired tests
├── Step_3i_ExtendF437HistoGrid.m       # Supplementary F437->Histo target calibration
├── Step_3i_FinalTwoChecks.m            # H78 vs Classical Histo-Inv + gap decomposition
├── eval_instances.m                    # DSB2018 mAP, Dice, coverage-based merge/split
├── read_png_fast.m                     # PNG image/mask loader with Java fallback
│
├── dsb_splits.mat                      # Frozen modality split
├── classical_adaptive.mat              # Scale-adaptive classical baseline results
├── unet_3class_models.mat              # Trained F437 / F80 / H78 networks
├── unet_3class_results.mat             # Fixed t_fg = 0.50 matrix (section 4a)
├── unet_3class_marker_results.mat      # Marker-watershed comparison (section 6.4)
├── unet_3class_tuned_fluoTest.mat      # Source-tuned fluoTest results
├── fg_sweep_all_fluoTest.mat           # t_fg sweeps, all three models
├── final_source_tuned_2x2.mat          # Final 2x2 matrix + paired tests (section 4b)
├── final_f437_histo_ext.mat            # Extended F437->Histo calibration grid
└── final_two_checks.mat                # H78 vs Classical + decomposition (section 5)
```

* **Data availability:** This repository publishes code and derived summary `.mat` files only—not raw DSB2018 images. Download `stage1_train` separately from the Kaggle Data Science Bowl 2018 competition under its rules: [https://www.kaggle.com/competitions/data-science-bowl-2018/rules](https://www.kaggle.com/competitions/data-science-bowl-2018/rules)
* **Reproduction:** Place `stage1_train` at `/tmp/stage1_train` (or update `dataDir`), run `Step_0_SplitData.m` to verify split counts, and run `Step_3_PatchUNet_3Class.m` first (~45 min CPU) to generate `unet_3class_models.mat` (unless using the pre-trained models included in the repo). Then run `Step_3h_SourceTuned_2x2.m`, `Step_3i_ExtendF437HistoGrid.m` and `Step_3i_FinalTwoChecks.m` to regenerate the final tables.
* **License:** MIT License, 2026, Mrunali Jitendra Mhatre.
