# Setup & Running Guide

For traffic/night training, install the pinned `requirements.txt`, then run
`python -m pip check` and `python scripts/check_augmentations.py` inside the training
environment before launch or during image build. See [augmentation setup](docs/augmentation.md)
for stage presets and Linux system dependencies.

---

## Daftar Isi

1. [Google Colab](#1-google-colab)
2. [On-Premise Server (Headless)](#2-on-premise-server-headless)
3. [Komponen Opsional](#3-komponen-opsional)
4. [Referensi Cepat](#4-referensi-cepat)

---

## 1. Google Colab

Cocok untuk eksperimen awal dan training dengan dataset kecil-menengah. Sesi bisa mati kapan saja — pipeline ini resume-safe, training akan lanjut dari checkpoint terakhir.

### 1.1 Persiapan (sekali saja)

**Cell 1 — Mount Google Drive**
```python
from google.colab import drive
drive.mount('/content/drive')
```

**Cell 2 — Clone repo ke Drive** (agar tidak hilang saat sesi mati)
```python
import os

REPO_DIR = '/content/drive/MyDrive/pothole-training'

if not os.path.exists(REPO_DIR):
    !git clone <repo_url> {REPO_DIR}
else:
    !git -C {REPO_DIR} pull   # update kalau sudah ada

%cd {REPO_DIR}
```

**Cell 3 — Install dependencies**
```python
!pip install -q -r requirements.txt
```

**Cell 4 — Konfigurasi path** (jalankan sekali, tersimpan di Drive)
```python
import yaml
from pathlib import Path

cfg_path = Path('configs/environment/colab.yaml')
with open(cfg_path) as f:
    cfg = yaml.safe_load(f)

# Sesuaikan dengan struktur Drive kamu
cfg['base_data_dir']  = '/content/drive/MyDrive/pothole/data'
cfg['base_output_dir']= '/content/drive/MyDrive/pothole/runs'
cfg['checkpoint_dir'] = '/content/drive/MyDrive/pothole/runs/checkpoints'
cfg['log_dir']        = '/content/drive/MyDrive/pothole/logs'

with open(cfg_path, 'w') as f:
    yaml.safe_dump(cfg, f)
print("Config saved.")
```

### 1.2 Struktur data di Google Drive

Susun folder di Drive seperti ini sebelum training:
```
MyDrive/pothole/
├── data/
│   ├── images/
│   │   ├── train/
│   │   ├── val/
│   │   └── test/
│   └── labels/
│       ├── train/
│       ├── val/
│       └── test/
├── runs/           ← output training (dibuat otomatis)
└── logs/           ← dibuat otomatis
```

### 1.3 Setiap sesi baru dimulai dengan ini

Setiap kali membuka Colab baru, jalankan 3 cell ini sebelum apapun:

```python
# Cell A — Mount Drive
from google.colab import drive
drive.mount('/content/drive')

# Cell B — Masuk ke folder repo
%cd /content/drive/MyDrive/pothole-training

# Cell C — Install dependencies (Colab reset tiap sesi)
!pip install -q -r requirements.txt
```

### 1.4 Konversi anotasi (kalau dari Roboflow/COCO)

```python
# Dari Roboflow
!python scripts/convert_annotations.py \
    --input /content/drive/MyDrive/pothole/roboflow_export/ \
    --format roboflow_yolo \
    --output /content/drive/MyDrive/pothole/data/labels/train

# Dari COCO JSON
!python scripts/convert_annotations.py \
    --input /content/drive/MyDrive/pothole/annotations/instances_train.json \
    --format coco \
    --output /content/drive/MyDrive/pothole/data/labels/train
```

### 1.5 Validasi dataset (wajib sebelum training)

```python
!python scripts/validate_dataset.py --data configs/data.yaml --split all
```

✅ Lanjut kalau output: `Validation PASSED`  
❌ Perbaiki dulu kalau ada error

### 1.6 Training

**Pretrain** (pertama kali, dari public weights):
```python
# Edit training.yaml: stage: pretrain
import yaml
with open('configs/training.yaml') as f:
    cfg = yaml.safe_load(f)
cfg['stage'] = 'pretrain'
with open('configs/training.yaml', 'w') as f:
    yaml.safe_dump(cfg, f)

# Jalankan
from src.training.trainer import PotholeTrainer
PotholeTrainer('configs/training.yaml', 'configs/environment/colab.yaml').run()
```

**Finetune** (setelah pretrain selesai):
```python
import yaml
with open('configs/training.yaml') as f:
    cfg = yaml.safe_load(f)
cfg['stage'] = 'finetune'
with open('configs/training.yaml', 'w') as f:
    yaml.safe_dump(cfg, f)

from src.training.trainer import PotholeTrainer
PotholeTrainer('configs/training.yaml', 'configs/environment/colab.yaml').run()
```

**Resume kalau sesi Colab mati di tengah training:**
```python
from src.training.trainer import PotholeTrainer
PotholeTrainer('configs/training.yaml', 'configs/environment/colab.yaml', resume=True).run()
```

### 1.7 Evaluasi

```python
!python scripts/evaluate_on_holdout.py \
    --model /content/drive/MyDrive/pothole/runs/checkpoints/finetune/best.pt \
    --data configs/data.yaml \
    --env configs/environment/colab.yaml \
    --output /content/drive/MyDrive/pothole/runs/eval_results/holdout/
```

### 1.8 Export ke ONNX / TensorRT

> **Catatan**: Export TensorRT hanya bisa dijalankan di mesin yang punya TensorRT ter-install (Jetson atau server dengan TensorRT). Di Colab gratis, export berhenti di ONNX. Untuk TensorRT, lanjutkan di server on-premise.

```python
# Export ONNX (bisa di Colab)
!python scripts/export_model.py \
    --model /content/drive/MyDrive/pothole/runs/checkpoints/finetune/best.pt \
    --gate-report /content/drive/MyDrive/pothole/runs/regression_gate_report.json \
    --metrics /content/drive/MyDrive/pothole/runs/eval_results/holdout/holdout_metrics.json \
    --env configs/environment/colab.yaml \
    --output /content/drive/MyDrive/pothole/models/ \
    --precision fp16 \
    --skip-gate
```

---

## 2. On-Premise Server (Headless)

Server tanpa monitor/GUI. Semua dijalankan via SSH. Pastikan koneksi SSH stabil — gunakan `tmux` atau `screen` agar training tetap jalan kalau koneksi terputus.

### 2.1 Persiapan awal (sekali saja)

**SSH ke server:**
```bash
ssh jmto_lab@<ip-server>
```

**Buat conda environment:**
```bash
conda create -n pothole-yolo python=3.10 -y
conda activate pothole-yolo
```

**Clone repo:**
```bash
cd /home/jmto_lab/projects
git clone <repo_url> pothole-detection
cd pothole-detection
```

**Install dependencies:**
```bash
pip install -r requirements.txt
```

**Verifikasi GPU:**
```bash
python -c "import torch; print(torch.cuda.get_device_name(0))"
```

### 2.2 Konfigurasi path

`configs/environment/on_prem.yaml` sudah dikonfigurasi untuk struktur server kamu:

```yaml
base_data_dir:  /home/jmto_lab/datasets/pothole
base_output_dir: /home/jmto_lab/projects/pothole-detection/runs
checkpoint_dir: /home/jmto_lab/projects/pothole-detection/runs/checkpoints
log_dir:        /home/jmto_lab/logs
device: "0"       # ganti ke "0,1,2,3" kalau multi-GPU
workers: 8
```

Kalau jumlah GPU atau path berbeda, edit file ini. Tidak ada yang lain perlu diubah.

### 2.3 Struktur data di server

Dataset harus sudah ada di:
```
/home/jmto_lab/datasets/pothole/
├── images/
│   ├── train/
│   ├── val/
│   └── test/
└── labels/
    ├── train/
    ├── val/
    └── test/
```

Copy dataset ke server via `scp` atau `rsync`:
```bash
# Dari lokal ke server
rsync -avz --progress ./dataset/ jmto_lab@<ip-server>:/home/jmto_lab/datasets/pothole/

# Atau scp untuk folder kecil
scp -r ./dataset/ jmto_lab@<ip-server>:/home/jmto_lab/datasets/pothole/
```

### 2.4 Konversi anotasi (kalau dari Roboflow/COCO)

```bash
conda activate pothole-yolo
cd /home/jmto_lab/projects/pothole-detection

# Dari Roboflow
python scripts/convert_annotations.py \
    --input /home/jmto_lab/datasets/pothole/roboflow_export/ \
    --format roboflow_yolo \
    --output /home/jmto_lab/datasets/pothole/labels/train

# Dari COCO JSON
python scripts/convert_annotations.py \
    --input /home/jmto_lab/datasets/pothole/annotations/instances_train.json \
    --format coco \
    --output /home/jmto_lab/datasets/pothole/labels/train
```

### 2.5 Validasi dataset (wajib sebelum training)

```bash
python scripts/validate_dataset.py --data configs/data.yaml --split all
```

✅ Lanjut kalau: `Validation PASSED`  
❌ Perbaiki dulu kalau ada error

### 2.6 Training di server headless

**Wajib pakai `tmux`** agar training tetap jalan kalau SSH putus:

```bash
# Buat sesi tmux baru
tmux new -s pothole-train

# Di dalam tmux, aktifkan conda dan jalankan training
conda activate pothole-yolo
cd /home/jmto_lab/projects/pothole-detection
```

**Pretrain** (pertama kali):
```bash
# Set stage ke pretrain
sed -i 's/^stage:.*/stage: pretrain/' configs/training.yaml

# Jalankan
python -c "
from src.training.trainer import PotholeTrainer
PotholeTrainer('configs/training.yaml', 'configs/environment/on_prem.yaml').run()
"
```

**Finetune** (setelah pretrain selesai):
```bash
sed -i 's/^stage:.*/stage: finetune/' configs/training.yaml

python -c "
from src.training.trainer import PotholeTrainer
PotholeTrainer('configs/training.yaml', 'configs/environment/on_prem.yaml').run()
"
```

**Keluar dari tmux tanpa mematikan training:**
```
Ctrl+B, lalu tekan D   (detach)
```

**Kembali ke sesi training:**
```bash
tmux attach -t pothole-train
```

**Monitor GPU usage dari terminal lain:**
```bash
watch -n 1 nvidia-smi
```

### 2.7 Evaluasi

```bash
python scripts/evaluate_on_holdout.py \
    --model /home/jmto_lab/projects/pothole-detection/runs/checkpoints/finetune/best.pt \
    --data configs/data.yaml \
    --env configs/environment/on_prem.yaml \
    --output /home/jmto_lab/projects/pothole-detection/runs/eval_results/holdout/
```

### 2.8 Export ke ONNX + TensorRT FP16

**Pertama kali** (belum ada model baseline):
```bash
python scripts/export_model.py \
    --model /home/jmto_lab/projects/pothole-detection/runs/checkpoints/finetune/best.pt \
    --gate-report regression_gate_report.json \
    --metrics /home/jmto_lab/projects/pothole-detection/runs/eval_results/holdout/holdout_metrics.json \
    --env configs/environment/on_prem.yaml \
    --output /home/jmto_lab/models/weights/pothole-v1/ \
    --precision fp16 \
    --skip-gate
```

**Training berikutnya** (sudah ada model baseline):
```bash
# Jalankan gate dulu
python scripts/regression_gate.py \
    --candidate /home/jmto_lab/projects/pothole-detection/runs/eval_results/holdout/holdout_metrics.json \
    --thresholds configs/regression_gate_thresholds.yaml \
    --output regression_gate_report.json

# Export hanya kalau gate PASS (exit code 0)
python scripts/export_model.py \
    --model /home/jmto_lab/projects/pothole-detection/runs/checkpoints/finetune/best.pt \
    --gate-report regression_gate_report.json \
    --metrics /home/jmto_lab/projects/pothole-detection/runs/eval_results/holdout/holdout_metrics.json \
    --env configs/environment/on_prem.yaml \
    --output /home/jmto_lab/models/weights/pothole-v1/ \
    --precision fp16
```

Output di `/home/jmto_lab/models/weights/pothole-v1/`:
```
model.onnx
model.engine              ← TensorRT FP16, siap ke Jetson
preprocessing_config.yaml ← wajib ikut dibawa ke Jetson
model_metadata.json
```

### 2.9 Ambil hasil dari server ke lokal

```bash
# Download model yang sudah diekspor
scp -r jmto_lab@<ip-server>:/home/jmto_lab/models/weights/pothole-v1/ ./export_output/

# Download hasil evaluasi
scp -r jmto_lab@<ip-server>:/home/jmto_lab/projects/pothole-detection/runs/eval_results/ ./eval_results/
```

---

## 3. Komponen Opsional

Tidak dibutuhkan untuk training pertama. Tambahkan satu per satu sesuai kebutuhan.

| Komponen | Kapan dijalankan | Command |
|---|---|---|
| Cek visual augmentasi | Sebelum training, sanity check | `python scripts/visualize_augmentations.py --data configs/data.yaml --n 8 --output aug_preview/` |
| HPO | Setelah baseline training jalan, ingin optimasi lr/wd | `python scripts/run_hpo.py --hpo configs/hpo_search_space.yaml --training configs/training.yaml --env configs/environment/on_prem.yaml --data configs/data.yaml` |
| Analisis failure (FP/FN) | Setelah evaluasi, cek gambar yang gagal | `python scripts/visualize_failures.py --model runs/checkpoints/finetune/best.pt --split splits/test_split.json --env configs/environment/on_prem.yaml --output runs/eval_results/failures/` |
| Severity eval | Kalau sudah punya depth map + ukuran manual | `python scripts/evaluate_severity_accuracy.py --model best.pt --test-manifest splits/test_split.json --depth-dir datasets/pothole/depth_maps/test --gt-measurements datasets/pothole/gt_measurements.json --output runs/eval_results/severity/` |
| Stratified eval | Kalau manifest sudah dilengkapi tag kondisi | `python scripts/evaluate_stratified.py --model best.pt --split splits/test_split.json --data configs/data.yaml --env configs/environment/on_prem.yaml --output runs/eval_results/stratified/` |

---

## 4. Referensi Cepat

### Alur keseluruhan

```
Pertama kali:
  Siapkan data → Validasi → Pretrain → Finetune → Evaluasi → Export (--skip-gate)

Training berikutnya (data baru / iterasi):
  Validasi → Finetune → Evaluasi → Regression gate → Export
```

### Perintah yang paling sering dipakai (server)

```bash
# Aktifkan environment
conda activate pothole-yolo
cd /home/jmto_lab/projects/pothole-detection

# Validasi dataset
python scripts/validate_dataset.py --data configs/data.yaml --split all

# Buka tmux sebelum training
tmux new -s pothole-train

# Monitor GPU
watch -n 1 nvidia-smi

# Cek log training real-time
tail -f /home/jmto_lab/logs/training.log
```
