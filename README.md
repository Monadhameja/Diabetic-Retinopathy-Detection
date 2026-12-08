# Diabetic Retinopathy Detection and Report Generation Using Hybrid ResNet50 + CBAM

Five-grade DR classification (0 No DR, 1 Mild, 2 Moderate, 3 Severe, 4 Proliferative) from retinal fundus
images, with Grad-CAM explanations, auto-generated reports, and mandatory zero-shot external validation on
IDRiD and MESSIDOR-2.

## 1. Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

Training needs a GPU in practice (Kaggle or Colab free GPUs work; set `train.num_workers` to 2 there).
ImageNet weights are downloaded once by torchvision when `model.pretrained: true`.

## 2. Datasets (paths are never assumed)

Edit the `root:` of each dataset in `config.yaml`, or override on the command line with `--set`.
Every script checks that the paths exist and stops with a clear message otherwise.

| Dataset | Role | What you need |
|---|---|---|
| APTOS 2019 (Kaggle) | train / val / internal test | `train.csv` (`id_code`, `diagnosis`) and `train_images/` |
| IDRiD, sub-challenge B | external test only | grading label CSVs + original images (train and test parts both used as unseen data) |
| MESSIDOR-2 | external test only | images + a CSV of verified DR grades 0-4 |

Notes you should verify and cite in your report:
* IDRiD folder/file names in `config.yaml` follow the official download layout; adjust them if yours differ.
* The original MESSIDOR-2 release ships **without** DR grades. You must use a published grade file and
  cite where it came from. Set `id_col`, `label_col`, and (if present) `gradable_col` to match it.
  Ungradable images are dropped when `drop_ungradable: true`.
* Check everything first (no training involved):
  ```bash
  python -m src.check_data --dataset all --set data.aptos.root=/data/aptos --set data.idrid.root=/data/IDRiD --set data.messidor2.root=/data/messidor2
  ```

## 3. Run order

```bash
# A. Train on APTOS 2019, pick the best epoch on the VALIDATION split, test on the held-out TEST split
python -m src.train --set data.aptos.root=/data/aptos

# B. Zero-shot external validation of the frozen checkpoint
python -m src.external_validation --dataset all --checkpoint outputs/aptos/best_model.pt \
    --set data.idrid.root=/data/IDRiD --set data.messidor2.root=/data/messidor2

# C. Cross-dataset tables and figures
python -m src.compare

# D. Report + Grad-CAM for a single image
python -m src.predict --image some_fundus.png --checkpoint outputs/aptos/best_model.pt --out-dir reports/case1
```

(Setting the roots once in `config.yaml` removes the need for `--set`.)

## 4. Outputs (all produced by actual runs)

```
outputs/
  aptos/                    best_model.pt, last_model.pt, history.json, loss_curve.png, accuracy_curve.png,
                            qwk_curve.png, splits/{train,val,test}.csv
  aptos_internal_test/      metrics.json, per_class_metrics.csv, classification_report.txt,
                            confusion_matrix.png, predictions.csv
  external_idrid/           same files + frozen_check.json
  external_messidor2/       same files + frozen_check.json
  comparison/               overall_comparison.csv, per_class_comparison.csv, comparison.md,
                            performance_difference_vs_internal.csv, overall_metrics.png,
                            per_class_{f1,recall,precision}.png, confusion_matrices.png, class_distribution.png
reports/<case>/             report.html, report.md, gradcam_overlay.png, preprocessed.png, prediction.json
```

## 5. Architecture (see `src/model.py`)

| Component | Purpose |
|---|---|
| ResNet50 backbone (conv stem + 4 residual stages) | Deep hierarchical feature extraction; residual connections make a 50-layer net trainable; ImageNet pre-training transfers low-level filters. |
| CBAM channel attention (after each stage) | Learns *what* to emphasise: re-weights channels using avg- and max-pooled descriptors through a shared MLP. |
| CBAM spatial attention (after each stage) | Learns *where* to look: a 7x7 conv over channel-wise mean/max maps highlights lesion regions and suppresses background. |
| Global average pooling | Turns the 2048 x H x W map into a 2048-d descriptor. |
| Custom head: Dropout, Linear(2048,512), BatchNorm, ReLU, Dropout, Linear(512,5) | Learns DR-specific feature combinations with regularisation, then outputs 5 grade logits. |
| Grad-CAM (on final CBAM output) | Explains each prediction by showing the regions that drove the predicted grade. |

`model.cbam_stages` lets you run an ablation (e.g. `[4]` only, or `[]` for plain ResNet50) with the same code.

## 6. Pipeline details

* **Preprocessing (identical for all datasets, `src/preprocessing.py`)**: load, validate (decodes, minimum size,
  exact duplicates removed in APTOS), crop black borders, pad to square, resize, optional Ben Graham
  enhancement, ImageNet normalisation. External runs read these settings **from the checkpoint**, so they
  cannot drift from the training setup.
* **Augmentation (training only)**: flips, rotation, small translation/scale, brightness/contrast/saturation.
* **Splitting**: stratified train/val/test (default 70/15/15), seed-controlled, saved to `outputs/aptos/splits/`.
* **Imbalance**: `train.imbalance` = `none | class_weights | sampler | both` (default: sqrt-inverse class weights).
  Run these as an ablation and report them.
* **Model selection**: best epoch by validation QWK (APTOS validation split only), early stopping on the same metric.
* **Frozen external evaluation**: weights `eval()` + `requires_grad=False`; a SHA-256 fingerprint of all weights
  is taken before and after and must match; there is no optimiser or training code in `external_validation.py`.
* **Metrics**: accuracy, per-class precision/recall/F1/support, macro and weighted averages, QWK, confusion matrix
  (counts and row-normalised), classification report, plus referable-DR (grade >= 2) sensitivity/specificity/AUC.
  Macro averages cover only grades that occur in that dataset's ground truth; per-class values for absent grades are
  reported as n/a, never as zero or invented.

## 7. Honest-reporting notes for your thesis

* Report only numbers from `metrics.json`. This repository contains **no pre-computed results**.
* Expect a performance drop on external data (different cameras, populations, labelling protocols). Discuss it
  using the `comparison/` tables rather than hiding it.
* Rare grades (3, 4) have few samples in IDRiD and MESSIDOR-2, so their per-class metrics are unstable;
  state the support counts next to them.
* APTOS labels are noisy and may contain near-duplicate images from the same patient; only byte-identical
  duplicates are removed automatically. Mention this as a limitation.
* Train with several seeds (`--set project.seed=...`) and report mean +/- std if time allows.
* Grad-CAM shows where the model looked, not a validated lesion segmentation.
* The generated report is educational; the project is a research prototype, not a medical device.

## 8. Tests

```bash
pytest tests -q
```
`tests/test_pipeline.py` (data handling, metrics, comparison, reports) runs without torch using synthetic data.
`tests/test_model.py` (architecture shapes, freezing, Grad-CAM, weight-fingerprint check) needs torch.
