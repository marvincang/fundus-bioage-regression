# Project Decisions Log — CSC 8260 Final Project

## 1. Research Question & Hypotheses
- **Research Question:** When adapting a large self-supervised vision foundation model (RETFound ViT-Large, ~303M parameters) to small-sample, tail-imbalanced retinal age estimation (OIA-ODIR), does reformulating continuous regression as focal-modulated ordinal classification (Focal-CORAL) reduce tail-age error and regression-to-the-mean shrinkage compared to continuous Smooth L1 regression—or does the expanded ordinal output space accelerate overfitting?
- **Alternative Hypothesis ($H_1$):** By decomposing age into local binary thresholds and down-weighting easy distant thresholds via $(1 - p_t)^\gamma$, Focal-CORAL improves tail-age MAE (`<40` and `70+` years) and brings the calibration slope $\alpha$ closer to `1.0` without degrading overall MAE relative to Smooth L1.
- **Null Hypothesis ($H_0$):** Under small-sample fine-tuning ($N \approx 1,135$ healthy patients), the expanded ordinal output space and threshold biases in Focal-CORAL increase optimization variance and overfitting, yielding no statistically significant improvement in overall or tail MAE over continuous Smooth L1 (or Frequency-Weighted Smooth L1).

## 2. Dataset & Cohort Protocol
- **Source Dataset:** OIA-ODIR (`./OIA-ODIR`, 5,000 patients / 10,000 bilateral fundus images across Training, Off-site Test, and On-site Test).
- **Collation:** `odir-prep.py` collates all 3 OIA-ODIR splits into `./data/annotations.csv` and `./data/images/`.
- **Cohort Definition (`src/data_prep.py`):**
  - Filter to adult patients with `18 <= Patient Age <= 90` and both left/right fundus images present.
  - **Healthy Cohort (`N == 1`, ~1,622 patients):** Patient-level stratified split (no patient leakage across splits, fixed split seed `42`) into **70% Train / 15% Val / 15% Test**, stratified on age brackets `['<40', '40-49', '50-59', '60-69', '70+']`.
  - **Diseased Cohort (`N == 0`, ~3,350 patients):** Saved separately as `./data/splits/diseased_eval.csv` for downstream **Retinal Age Gap** ($\hat{y} - y$) clinical validation.
  - `AGE_MEAN`, `AGE_STD`, and inverse-frequency smoothed bin weights ($w_i \propto 1/\text{count}_i^{0.35}$, mean-normalized to `1.0`) are computed **strictly on the training split**.

## 3. Image Processing & Preprocessing (`src/preprocess.py`)
- **Primary Stream (`raw`):** Deterministic fundus FOV circle-crop (black border removal via luminance thresholding + bounding square crop) and resize to `256x256` saved to `./data/processed/raw/`. Keeps RGB aligned with RETFound's pretraining distribution and avoids CLAHE background-noise amplification on dense-RPE / defocused eyes.
- **DIP Comparison Stream (`clahe`):** Circle-crop + mild LAB-space CLAHE (`clipLimit=1.5`, `tileGridSize=(8, 8)`) saved to `./data/processed/clahe/` for a controlled Digital Image Processing ablation on the best-performing loss.
- **Training Augmentations:** `RandomResizedCrop(224, scale=(0.8, 1.0))` (preserving optic disc and macula), random horizontal flip (`p=0.5`), mild rotation (`±15°`), mild brightness/contrast jitter (`0.1`), and ImageNet normalization.
- **Validation/Test Transforms:** Deterministic `Resize(224)` + ImageNet normalization.

## 4. Model Architecture (`src/models.py`)
- **Backbone:** Pretrained RETFound ViT-Large MAE (`./RETFound_mae_natureCFP.pth`, 24 blocks, `hidden_size=1024`, `patch_size=16`, `global_pool='avg'`).
- **Partial Freeze (Identical Across All Arms):** Freeze `patch_embed`, `cls_token`, `pos_embed`, and `blocks.0–11`; unfreeze `blocks.12–23` + `fc_norm` (initialized from pretrained `norm`).
- **Shared Projection Neck:** `LayerNorm(1024) -> Linear(1024, 256) -> GELU -> Dropout(0.2)`.
- **Swapped Final Output Layer (Only Architectural Difference Between Arms):**
  - Continuous arms (`smooth_l1`, `weighted_smooth_l1`): `nn.Linear(256, 1)` predicting Z-score normalized age.
  - Ordinal arms (`coral`, `focal_coral`): `CoralLayer(256, K)` (shared weight vector + `K - 1` independent threshold biases with `weight_decay=0.0`).
- **Ordinal Binning:** Default uniform **3-year bins** over `[18, 90]` (`K = 24` classes, 23 binary thresholds); diagnostic ablation with `bin_step = 2` (`K = 36`) and `bin_step = 5` (`K = 15`).

## 5. Controlled Loss-Function Matrix (`src/losses.py`)
All 4 arms share identical backbone freeze, preprocessing stream, augmentations, uniform sampler (`shuffle=True`), optimizer schedule, and random seeds (`14, 25, 42`):
1. `smooth_l1`: Standard `SmoothL1Loss(beta = 2.0 / AGE_STD)` on Z-score normalized age.
2. `weighted_smooth_l1`: Frequency-weighted Smooth L1 using smoothed inverse training-bracket frequency weights ($w_i \propto 1/\text{count}_i^{0.35}$).
3. `coral`: Standard `CoralLoss` (sum of binary cross-entropy across `K - 1` ordinal thresholds).
4. `focal_coral`: Custom `FocalCoralLoss` modulating each binary threshold by $(1 - p_t)^\gamma$ (default $\gamma = 1.0$; diagnostic ablation $\gamma \in \{0.5, 2.0\}$).

## 6. Training & Evaluation Protocol (`train.py`, `evaluate.py`)
- **Bilateral Eye Strategy:** During training, left and right eyes of a batch of `8` patients are concatenated (`16` images/step) and trained independently against the shared patient age. During validation/test, left and right eye predictions are averaged per patient.
- **Optimization:** `AdamW` (`backbone_lr=5e-5`, `head_lr=1e-4`, `weight_decay=0.05`, `0.0` on norms/biases), `CosineAnnealingLR` (`eta_min=5e-6`), max `25` epochs, mixed precision (AMP on MPS/CUDA), early stopping (patience `7`) and best checkpoint selection strictly by **patient-level Validation MAE (years)**.
- **Evaluation Metrics (`src/metrics.py`):**
  1. Overall MAE (years) & RMSE
  2. Tail MAE (`<40` and `70+` brackets) + per-bracket MAE (`<40`, `40-49`, `50-59`, `60-69`, `70+`)
  3. Calibration Slope ($\alpha$) & Intercept ($\beta$) from $\hat{y} = \alpha y + \beta$
  4. Pearson $r$ and $R^2$ (anchored against Dummy Mean Predictor $\hat{y} = \mu_{\text{train}}$)

## 7. Timeline & Deliverables (CSC 8260)
- **Final Presentation:** December 1, 2026 (15–20 min + 5–10 min Q&A).
- **Final Report:** December 15, 2026 (IEEE 2-column conference template, strict 4-page limit including references + supplementary code/data).

## 8. Reproducible Commands
```bash
# 1. Collate OIA-ODIR splits
python odir-prep.py --data-dir ./OIA-ODIR

# 2. Preprocess fundus images (circle-crop + resize to 256x256)
python -m src.preprocess --images-dir ./data/images --out-dir ./data/processed/raw --mode raw
python -m src.preprocess --images-dir ./data/images --out-dir ./data/processed/clahe --mode clahe --clip-limit 1.5

# 3. Create patient-level age-stratified splits
python -m src.data_prep --annotations ./data/annotations.csv --images-dir ./data/processed/raw --out-dir ./data/splits --min-age 18 --max-age 90

# 4. Run 3-seed controlled loss ablation
for loss in smooth_l1 weighted_smooth_l1 coral focal_coral; do
  for seed in 14 25 42; do
    python train.py --loss-fn $loss --seed $seed --run-id "${loss}_s${seed}"
  done
done

# 5. Evaluate all checkpoints & generate figures
python evaluate.py --runs-dir ./checkpoints --out-dir ./results
```
