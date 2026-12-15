# Fundus Biological Age Regression (`fundus-bioage-regression`)

Reproducible research pipeline for estimating chronological and biological age from bilateral color fundus photographs (CFP) using a partially fine-tuned **RETFound ViT-Large** backbone on the **OIA-ODIR** dataset. Originally developed for **CSC 8260 (Advanced Image Processing)** at Georgia State University (Fall 2026).

This repository provides a controlled, end-to-end workflow for:
- **Standardized fundus preprocessing** via **AutoMorph M0** (EyeQ circular FOV cropping, plus optional standalone CLAHE) and **leakage-free patient-level age-stratified splitting**.
- **Controlled loss-function benchmarking** (Smooth L1, frequency-weighted Smooth L1, CORAL ordinal regression, Focal-CORAL, Focal-R, and $\beta$-NLL) under a shared backbone, projection neck, and training schedule.
- **Linear age-bias calibration** to remove regression-to-the-mean confounding from the Retinal Age Gap (RAG).
- **Zero-retraining single-eye generalization & inter-eye agreement** (Left/Right/Monte Carlo ablation, ICC(2,1), Bland–Altman, optional 5-view TTA).
- **3-seed ensemble clinical RAG validation** on held-out diseased cohorts (age/age²/sex-adjusted OLS & Logistic Regression with BH-FDR, comorbidity dose-response, and within-patient unilateral pathology testing).
- **Model interpretability** via ViT Grad-CAM overlays and summary visualizations.

---

## Repository Structure

```text
fundus-bioage-regression/
├── config.py                    # Central paths, split bounds, model & optimization hyperparameters
├── requirements.txt             # Python dependencies
├── odir-prep.py                 # Step 1: Collate OIA-ODIR Excel annotations and images
├── AutoMorph/
│   ├── generate_resolution.py   # Step 2: Generate resolution_information.csv for AutoMorph
│   └── M0_Preprocess/           # Step 2: AutoMorph M0 EyeQ fundus FOV preprocessing
├── src/
│   ├── preprocess.py            # Optional standalone FOV crop / CLAHE preprocessing
│   ├── data_prep.py             # Step 3: Patient-level age-stratified splits & train statistics
│   ├── dataset.py               # Bilateral fundus dataset loader & augmentations
│   ├── models.py                # RETFound ViT-Large + shared neck + regression/CORAL/NLL heads
│   ├── losses.py                # Smooth L1, Weighted Smooth L1, CORAL, Focal-CORAL, Focal-R, Beta-NLL
│   ├── metrics.py               # MAE, RMSE, tail MAE (<40, 70+), calibration slope, r, R^2
│   └── visualize.py             # Convergence curves, calibration scatter, and bracket MAE figures
├── train.py                     # Step 4: Single-run training & test evaluation
├── run_experiments.sh           # Step 4: Batch 5-arm x 3-seed benchmark + aggregation
├── evaluate.py                  # Step 5: Multi-seed aggregation & paired Wilcoxon tests
├── train-age-correction.py      # Step 6: Fit healthy-val linear age-bias calibration
├── run_train_age_correction.sh  # Step 6: Batch age-bias calibration across all 15 runs
├── eval_single_eye.py           # Step 7: Monocular ablation, ICC(2,1), TTA, unilateral check
├── eval_cohorts.py              # Single-checkpoint cohort breakdown (test / diseased)
├── analyze_diseased_rag.py      # Step 8: 3-seed ensemble clinical RAG validation & figures
└── gradcam.py                   # Step 9: ViT Grad-CAM heatmaps & summary grids
```

---

## Prerequisites & Setup

### 1. Environment Installation

Create and activate a Python environment (e.g., Conda or `venv`), then install dependencies:

```bash
pip install -r requirements.txt
```

> **Note:** `odir-prep.py` reads `.xlsx` annotation files via `pandas.read_excel`. If your pandas version requires it, also install `openpyxl` (`pip install openpyxl`).

### 2. Required External Assets

1. **OIA-ODIR Dataset**: Place the raw dataset at `./OIA-ODIR/` (or pass `--data-dir` to `odir-prep.py`) with the standard directory layout:
   - `OIA-ODIR/Training Set/{Annotation/training annotation (English).xlsx, Images/}`
   - `OIA-ODIR/Off-site Test Set/{Annotation/off-site test annotation (English).xlsx, Images/}`
   - `OIA-ODIR/On-site Test Set/{Annotation/on-site test annotation (English).xlsx, Images/}`
2. **RETFound Pretrained Weights**: Download the RETFound CFP MAE checkpoint and place it at the repository root as `RETFound_mae_natureCFP.pth` (path configured in `config.py` under `CFG["baseline_weights"]`).

---

## Reusable End-to-End Research Pipeline

Run all commands below from the repository root.

### Step 1: Collate OIA-ODIR Annotations & Images

Merges the Training, Off-site Test, and On-site Test subsets into a unified `data/annotations.csv` and `data/images/` directory:

```bash
python odir-prep.py --data-dir ./OIA-ODIR
```

**Outputs:** `data/annotations.csv`, `data/images/`

---

### Step 2: Fundus Preprocessing via AutoMorph M0

Uses **AutoMorph M0** (`AutoMorph/M0_Preprocess/EyeQ_process_main.py`) to detect the circular fundus FOV, crop black borders, and export standardized images along with crop geometry metadata (`crop_info.csv`).

Point `AUTOMORPH_DATA` to `./data` (which already contains `./data/images/` from Step 1), generate `resolution_information.csv`, and run M0 preprocessing:

```bash
export AUTOMORPH_DATA="$(pwd)/data"

# 1. Generate pixel resolution metadata for all images in $AUTOMORPH_DATA/images/
python AutoMorph/generate_resolution.py

# 2. Run AutoMorph M0 preprocessing (FOV circle-cropping)
(cd AutoMorph/M0_Preprocess && python EyeQ_process_main.py)
```

*(Alternatively, you can run `AutoMorph/run.sh` with only M0 enabled: `(cd AutoMorph && sh run.sh --no_quality --no_segmentation --no_feature)`.)*

**Outputs:** `data/Results/M0/images/` (`.png` fundus images) and `data/Results/M0/crop_info.csv`

> **Path & filename alignment for Step 3:** `EyeQ_process_main.py` saves outputs as `.png` files in `data/Results/M0/images/`, whereas `data/annotations.csv` references `.jpg` filenames and `config.py` defaults `CFG["processed_raw_dir"]` to `data/processed/raw`. Before running Step 3, either:
> - Update `Left-Fundus` and `Right-Fundus` extensions in `data/annotations.csv` from `.jpg` to `.png` and set `CFG["processed_raw_dir"]` in `config.py` to `data/Results/M0/images` (passing `--images-dir ./data/Results/M0/images` to Step 3), **or**
> - Convert/copy the M0 outputs into `data/processed/raw/` with matching `.jpg` filenames.

*(Optional: For a lightweight standalone FOV crop or CIELAB CLAHE ablation without AutoMorph, `python -m src.preprocess --images-dir ./data/images --out-dir ./data/processed/clahe --mode clahe --size 256` is also available.)*

---

### Step 3: Patient-Level Age-Stratified Splitting

Filters adult patients (`18–90` yrs) with valid bilateral image pairs, enforces zero patient overlap across splits, separates healthy (`N == 1`) from diseased (`N == 0`), and computes training-only normalization stats (`age_mean`, `age_std`, inverse-frequency bracket weights) and dummy mean baselines:

```bash
python -m src.data_prep \
  --annotations ./data/annotations.csv \
  --images-dir ./data/Results/M0/images \
  --out-dir ./data/splits \
  --min-age 18 \
  --max-age 90 \
  --seed 42
```

**Outputs:** `data/splits/{train,val,test,diseased_eval}.csv`, `data/splits/split_stats.json`  
*(OIA-ODIR reference counts: `1,135` Train / `243` Val / `244` Test healthy patients; `3,347` diseased patients.)*

---

### Step 4: Model Training & Multi-Seed Loss Benchmark

Default training setup (`config.py`): RETFound ViT-Large (`blocks 16–23` + `fc_norm` unfrozen), shared `1024 -> 256` projection neck, bilateral eye doubling (`batch_size=8` patients = `16` eyes), AdamW (`backbone_lr=3e-5`, `head_lr=1e-4`, `weight_decay=0.01`), 2-epoch warmup + cosine schedule, `25` epochs with early stopping (`patience=10`).

#### Run the full 5-arm × 3-seed benchmark + aggregation:

```bash
bash run_experiments.sh
```

This trains `smooth_l1`, `weighted_smooth_l1`, `coral`, `focal_coral`, and `focal_r` across seeds `14`, `25`, and `42` (skipping completed runs), then invokes `evaluate.py`.

#### Train a single experiment or ablation:

```bash
# Example: CORAL ordinal regression (seed 42)
python train.py --loss-fn coral --seed 42 --run-id coral_s42

# Example: Heteroscedastic Beta-NLL
python train.py --loss-fn beta_nll --nll-beta 0.5 --seed 42 --run-id beta_nll_s42

# Example: Single-seed sensitivity sweep (bin width or focal gamma)
python train.py --loss-fn focal_coral --seed 42 --bin-step 2 --gamma 1.0 --run-id focal_coral_step2_s42
python train.py --loss-fn focal_coral --seed 42 --bin-step 3 --gamma 0.5 --run-id focal_coral_g0.5_s42

# Example: Fast smoke test (caps batches per epoch)
python train.py --loss-fn coral --seed 42 --epochs 1 --max-batches 5 --run-id smoke_test
```

Supported `--loss-fn` choices: `smooth_l1`, `weighted_smooth_l1`, `coral`, `focal_coral`, `focal_r`, `beta_nll`.  
Use `--stream clahe` to train on the CLAHE-preprocessed directory.

**Outputs per run:** `checkpoints/<run_id>/{best_model.pth, summary.json, val_predictions.csv, test_predictions.csv}`, `logs/<run_id>/history.csv`

---

### Step 5: Aggregate Multi-Seed Results & Run Statistical Tests

Computes mean ± SD across seeds for overall, bracket, and tail (`<40` & `70+`) metrics, plus paired patient-level Wilcoxon signed-rank tests against `smooth_l1`:

```bash
python evaluate.py --runs-dir ./checkpoints --out-dir ./results
```

**Outputs:** `results/aggregated_results.csv`, `results/per_run_results.csv`, `results/statistical_tests.csv`

---

### Step 6: Linear Age-Bias Calibration

Fits $\hat{y} = \alpha_{\text{val}} y + \beta_{\text{val}}$ strictly on healthy validation predictions and computes age-corrected Retinal Age Gap $\text{RAG}_{\text{corr}} = \hat{y} - (\alpha_{\text{val}} y + \beta_{\text{val}})$ on the healthy test set:

```bash
# Run across all 5 arms x 3 seeds
bash run_train_age_correction.sh

# Or for a single run
python train-age-correction.py --run-id coral_s42
```

**Outputs per run:** `checkpoints/<run_id>/age_correction.pkl`, `checkpoints/<run_id>/test_age_corrected_predictions.csv`, and updated `alpha`/`beta`/RAG metrics in `summary.json`.

---

### Step 7: Single-Eye Generalization & Inter-Eye Agreement

Evaluates bilateral-trained checkpoints under monocular deployment (Left-only, Right-only, and 1,000× Monte Carlo random single-eye draws) and computes inter-eye Pearson $r$, ICC(2,1), and Bland–Altman agreement:

```bash
# Fast ablation + inter-eye agreement from saved test_predictions.csv (no forward pass)
for loss in coral smooth_l1; do
  for seed in 14 25 42; do
    python eval_single_eye.py --checkpoint checkpoints/${loss}_s${seed}/best_model.pth --skip-tta
  done
done

# Optional: include 5-view Single-Eye TTA and on-the-fly unilateral diseased eye analysis
python eval_single_eye.py --checkpoint checkpoints/coral_s42/best_model.pth --eval-diseased
```

**Outputs:** `results/single_eye_ablation_<run_id>.csv`, `results/inter_eye_agreement_<run_id>.json`, Bland–Altman PNGs, and optional `test_single_eye_tta_<run_id>.csv` / `unilateral_pathology_<run_id>.csv`.

---

### Step 8: Diseased Cohort RAG Clinical Validation (3-Seed Ensemble)

Builds a 3-seed ensemble (automatically running and caching diseased cohort inference if needed), fits linear calibration on the ensemble healthy validation set, and runs:
1. Per-pathology vs. healthy control OLS ($\Delta\text{RAG}$) and Logistic Regression (OR per 1-SD healthy RAG) adjusted for age, age², and sex with BH-FDR (all and isolated single-pathology).
2. Comorbidity burden dose-response (`0`, `1`, `2+` pathologies).
3. Paired within-patient unilateral pathology test (diseased eye vs. healthy fellow eye).
4. Sex and age-strata (`<55` vs. `>=55`) breakdowns.

```bash
# 3-seed CORAL ensemble (residual age-bias correction)
python analyze_diseased_rag.py \
  --run-ids coral_s14 coral_s25 coral_s42 \
  --correction residual

# 3-seed Smooth L1 ensemble (for cross-loss clinical comparison)
python analyze_diseased_rag.py \
  --run-ids smooth_l1_s14 smooth_l1_s25 smooth_l1_s42 \
  --correction residual
```

*(Use `--correction cole` to evaluate Cole/Trofimova-style correction instead of residual correction. For single-checkpoint cohort tables, run `python eval_cohorts.py --checkpoint checkpoints/coral_s42/best_model.pth --split both`.)*

**Outputs:** `results/diseased_rag_<tag>/{summary.json, pathology_rag_all.csv, pathology_rag_isolated.csv, comorbidity_dose_response.csv, unilateral_pathology_within_patient.csv, sex_and_age_strata.csv, fig1_raw_vs_corrected_rag.png, fig2_odds_ratios_forest.png, fig3_comorbidity_dose_response.png}`

---

### Step 9: Interpretability (ViT Grad-CAM) & Summary Figures

Generate ViT Grad-CAM overlays on specific patients, sampled test images, or standalone fundus files:

```bash
# Sampled patients from test split (both eyes)
python gradcam.py \
  --checkpoint checkpoints/coral_s42/best_model.pth \
  --split-csv data/splits/test.csv \
  --patient-ids 2903 2715 2677 \
  --both-eyes \
  --out-dir results/gradcam

# Direct inference on arbitrary preprocessed fundus image(s)
python gradcam.py \
  --checkpoint checkpoints/coral_s42/best_model.pth \
  --image path/to/fundus.jpg \
  --out-dir results/gradcam
```

Generate training convergence, calibration scatter, and age-bracket MAE comparison plots:

```bash
python -m src.visualize --logs-dir ./logs --runs-dir ./checkpoints --results-dir ./results --seed 42
```

**Outputs:** `results/gradcam/*.png`, `results/figures/{convergence_curves,calibration_scatter,bracket_mae_comparison}.png`

---

## Reference Benchmark Results (Healthy OIA-ODIR Test, $N=244$, 3 Seeds)

Reproducing Steps 1–5 should yield metrics consistent with `results/aggregated_results.csv` (mean ± SD across seeds `14, 25, 42`):

| Loss Arm | Overall MAE ↓ | Tail MAE ↓ (`<40` & `70+`) | `<40` MAE ↓ | `70+` MAE ↓ | Cal. Slope $\alpha$ | Pearson $r$ ↑ | $R^2$ ↑ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Dummy Mean (`56.65` yrs) | `8.52` | `19.96` | — | — | `0.000` | — | `0.000` |
| **CORAL** (`step=3`) | **6.20 ± 0.13** | **10.90 ± 0.33** | 15.46 ± 0.56 | **8.10 ± 0.20** | **0.417 ± 0.019** | **0.628 ± 0.016** | **0.389 ± 0.025** |
| Focal-CORAL ($\gamma=1.0$) | 6.32 ± 0.10 | 12.25 ± 0.44 | 16.31 ± 0.59 | 9.76 ± 0.35 | 0.352 ± 0.018 | 0.626 ± 0.017 | 0.386 ± 0.018 |
| $\beta$-NLL ($\beta=0.5$) | 6.36 ± 0.06 | 11.32 ± 0.24 | **14.55 ± 0.27** | 9.34 ± 0.53 | 0.397 ± 0.008 | 0.612 ± 0.004 | 0.373 ± 0.006 |
| Smooth L1 (reference) | 6.44 ± 0.19 | 11.62 ± 0.93 | 14.96 ± 1.05 | 9.57 ± 0.94 | 0.381 ± 0.042 | 0.611 ± 0.017 | 0.372 ± 0.022 |
| Focal-R ($\gamma=0.5$) | 6.49 ± 0.15 | 12.33 ± 0.47 | 15.84 ± 0.67 | 10.17 ± 0.36 | 0.353 ± 0.026 | 0.604 ± 0.010 | 0.363 ± 0.013 |
| Weighted Smooth L1 ($\alpha_w=0.35$) | 6.53 ± 0.08 | 11.91 ± 0.73 | 14.60 ± 0.74 | 10.26 ± 0.77 | 0.377 ± 0.036 | 0.595 ± 0.015 | 0.351 ± 0.018 |

---

## Adapting This Pipeline for New Research

- **New bilateral fundus dataset**: Format your metadata CSV with `ID`, `Patient Age`, `Left-Fundus`, `Right-Fundus`, and a healthy indicator column `N` (`1` = healthy, `0` = diseased), place images in `data/images/`, and start from **Step 2** (AutoMorph M0) and **Step 3** (`src/data_prep.py`).
- **New loss functions or heads**: Add a loss module in `src/losses.py`, register any new head type in `src/models.py` (`RETFoundAgeModel`), and wire its `--loss-fn` choice in `train.py`.
- **Hyperparameter / architecture changes**: Modify defaults in `config.py` (e.g., `unfreeze_from_block`, `coral_bin_step`, `backbone_lr`, `eval_bins`) or override them per run via `train.py` CLI flags.
