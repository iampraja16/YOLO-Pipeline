# Pothole Detection Training Pipeline

Production-grade training pipeline untuk model deteksi & segmentasi lubang jalan (pothole), dirancang untuk deployment di **NVIDIA Jetson Orin NX** dengan kamera **ZED X** di kendaraan yang bergerak 60–100 km/jam.

---

## Arsitektur Pipeline

```
Raw data (images + annotations)
      │
      ▼
validate_dataset.py        ← wajib sebelum training
      │
      ▼
convert_annotations.py     ← jika input COCO/Roboflow
      │
      ▼
[Pretrain] yolo11n-seg.pt → public pothole data
      │
      ▼
run_hpo.py                 ← cari optimal LR, WD, NWD alpha, aug params
      │
      ▼
[Finetune] HPO best params → data tol lokal
      │
      ▼
evaluate_on_holdout.py     ← test set yang belum pernah disentuh
evaluate_severity_accuracy.py
evaluate_stratified.py
visualize_failures.py
      │
      ▼
regression_gate.py         ← WAJIB PASS sebelum export
      │
      ▼
export_model.py            ← PyTorch → ONNX → TensorRT FP16
```

---

## Prasyarat

- Python 3.10+
- CUDA 12.2+ (atau JetPack 6.x di Jetson)
- TensorRT 8.6+ (pre-installed di Jetson via JetPack; jangan pip install di Jetson)

---

## Quick Start

### On-premise server

```bash
bash scripts/setup_on_prem.sh
```

### Google Colab

```python
# Cell 1: mount Drive
from google.colab import drive
drive.mount('/content/drive')

# Cell 2: clone repo dan setup
!git clone <repo_url> /content/pothole-training
%cd /content/pothole-training
!bash scripts/setup_colab.sh
```

---

## Menjalankan Tiap Tahap

### 1. Validasi Dataset (wajib sebelum training)

```bash
python scripts/validate_dataset.py \
    --data configs/data.yaml \
    --split all
```

Cek: orphan files, invalid polygons, class distribution, resolusi gambar.
**Exit code 1 jika ada error** — training tidak boleh dilanjutkan.

### 2. Konversi Anotasi (jika dari COCO/Roboflow)

```bash
# Dari COCO JSON:
python scripts/convert_annotations.py \
    --input annotations/instances_train.json \
    --format coco \
    --output data/labels/train

# Dari Roboflow YOLO export:
python scripts/convert_annotations.py \
    --input roboflow_export/ \
    --format roboflow_yolo \
    --output data/labels/train
```

### 3. Visualisasi Augmentasi (sanity check)

```bash
python scripts/visualize_augmentations.py \
    --data configs/data.yaml \
    --aug configs/augmentation.yaml \
    --n 8 \
    --output aug_preview/
```

### 4. HPO (sebelum training penuh)

```bash
python scripts/run_hpo.py \
    --hpo configs/hpo_search_space.yaml \
    --training configs/training.yaml \
    --env configs/environment/on_prem.yaml \
    --data configs/data.yaml
```

Output: `hpo_best_params.yaml` → update `configs/training.yaml`.

### 5. Training

#### Pretrain (dari public dataset)

```bash
# Edit configs/training.yaml: stage: pretrain
python -c "
from src.training.trainer import PotholeTrainer
t = PotholeTrainer('configs/training.yaml', 'configs/environment/on_prem.yaml')
t.run()
"
```

#### Finetune (data tol lokal)

```bash
# Edit configs/training.yaml: stage: finetune
# Setelah HPO, update lr0 / weight_decay dari hpo_best_params.yaml

python -c "
from src.training.trainer import PotholeTrainer
t = PotholeTrainer('configs/training.yaml', 'configs/environment/on_prem.yaml')
t.run()
"
```

#### Resume dari checkpoint (Colab-safe)

```bash
# Tambah flag --resume atau set resume: true di training.yaml
python -c "
from src.training.trainer import PotholeTrainer
t = PotholeTrainer('configs/training.yaml', 'configs/environment/colab.yaml', resume=True)
t.run()
"
```

### 6. Evaluasi

```bash
# Holdout test set
python scripts/evaluate_on_holdout.py \
    --model checkpoints/finetune/best.pt \
    --data configs/data.yaml \
    --env configs/environment/on_prem.yaml \
    --output eval_results/holdout/

# Severity accuracy (butuh depth maps + GT measurements)
python scripts/evaluate_severity_accuracy.py \
    --model checkpoints/finetune/best.pt \
    --test-manifest splits/test_split.json \
    --depth-dir data/depth_maps/test \
    --gt-measurements data/gt_measurements.json \
    --output eval_results/severity/

# Stratified per kondisi
python scripts/evaluate_stratified.py \
    --model checkpoints/finetune/best.pt \
    --split splits/test_split.json \
    --data configs/data.yaml \
    --env configs/environment/on_prem.yaml \
    --output eval_results/stratified/

# Error analysis (FP/FN visualization)
python scripts/visualize_failures.py \
    --model checkpoints/finetune/best.pt \
    --split splits/test_split.json \
    --env configs/environment/on_prem.yaml \
    --output eval_results/failures/ \
    --top-k 20
```

### 7. Regression Gate (WAJIB sebelum export)

```bash
python scripts/regression_gate.py \
    --candidate eval_results/holdout/holdout_metrics.json \
    --severity eval_results/severity/severity_eval.json \
    --stratified eval_results/stratified/stratified_results.json \
    --thresholds configs/regression_gate_thresholds.yaml \
    --output regression_gate_report.json
```

**Exit code 1 jika FAIL** → model tidak boleh diexport.

### 8. Export ke TensorRT FP16

```bash
python scripts/export_model.py \
    --model checkpoints/finetune/best.pt \
    --gate-report regression_gate_report.json \
    --metrics eval_results/holdout/holdout_metrics.json \
    --env configs/environment/on_prem.yaml \
    --output export_output/ \
    --precision fp16
```

Deliverable output: `export_output/` berisi `.onnx`, `.engine`, `preprocessing_config.yaml`, `model_metadata.json`.

---

## Unit Tests

```bash
python tests/test_nwd_loss.py
python tests/test_splitter.py
python tests/test_preprocessing.py
python tests/test_annotation_parser.py
```

Semua tests runnable tanpa GPU / data besar.

---

## Data Versioning (DVC)

```bash
# Tambah data ke DVC tracking
dvc add data/
git add data.dvc .gitignore
git commit -m "dataset v1.0"
dvc push

# Pull data di environment lain
dvc pull
```

Remote DVC dikonfigurasi di `configs/environment/*.yaml` (`dvc_remote` field).
**Gunakan cloud remote** (GCS/S3) yang bisa diakses dari kedua environment (on-prem & Colab).

---

## Ablation Study

Buat file `configs/model_ablation_<variant>.yaml` dengan mengcopy `model_baseline.yaml` dan toggle custom modules:

```yaml
# configs/model_ablation_dsconv.yaml
architecture: yolo11n-seg
custom_modules:
  dsconv: true
  simam: false
  ghost_conv: false
```

Jalankan setiap kombinasi sebagai run terpisah di W&B.
Tabel ablation otomatis dihasilkan dari W&B project runs.

---

## Desain Utama

| Keputusan | Alasan |
|---|---|
| Split berbasis segmen geografis | Mencegah leakage dari frame berdekatan |
| Severity dihitung post-processing, bukan class model | Lihat PROMPT §1 — diameter dari kontur + depth |
| FP16 sebagai default, bukan INT8 | INT8 meningkatkan missed detection rate |
| W&B sebagai tracker default | Cloud-native, riwayat survive setelah Colab mati |
| Regression gate wajib sebelum export | High_recall regression = HARD FAIL |

---

## Environment Files

| File | Untuk |
|---|---|
| `configs/environment/on_prem.yaml` | Server dengan multi-GPU, disk persisten |
| `configs/environment/colab.yaml` | Google Colab, Google Drive, single GPU |

Pilih dengan flag `--env configs/environment/<env>.yaml` di setiap script.

---

## Struktur Folder

```
pothole-training/
├── configs/
│   ├── data.yaml
│   ├── augmentation.yaml
│   ├── model_baseline.yaml
│   ├── model_ablation_*.yaml     ← buat per ablation variant
│   ├── training.yaml
│   ├── hpo_search_space.yaml
│   ├── regression_gate_thresholds.yaml
│   ├── preprocessing_config.yaml ← di-bundle dengan setiap export
│   └── environment/
│       ├── on_prem.yaml
│       └── colab.yaml
├── src/
│   ├── data/           (dataset, splitter, preprocessing)
│   ├── models/         (factory, DSConv/SimAM/GhostConv)
│   ├── losses/         (NWD loss, combined loss)
│   ├── training/       (trainer, checkpoint, distillation)
│   ├── hpo/            (Optuna optimizer)
│   ├── evaluation/     (metrics, severity, stratified)
│   └── export/         (ONNX+TRT exporter, validator)
├── scripts/
│   ├── setup_on_prem.sh
│   ├── setup_colab.sh
│   ├── validate_dataset.py
│   ├── convert_annotations.py
│   ├── visualize_augmentations.py
│   ├── run_hpo.py
│   ├── evaluate_on_holdout.py
│   ├── evaluate_severity_accuracy.py
│   ├── evaluate_stratified.py
│   ├── visualize_failures.py
│   ├── regression_gate.py
│   └── export_model.py
├── tests/
│   ├── test_nwd_loss.py
│   ├── test_splitter.py
│   ├── test_preprocessing.py
│   └── test_annotation_parser.py
├── requirements.txt
├── dataset_manifest.yaml
└── .dvc/
```
