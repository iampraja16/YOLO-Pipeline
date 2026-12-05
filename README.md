# Pothole Detection Training Pipeline

Traffic/night augmentation setup, stage presets, image-build checks and validation:
[docs/augmentation.md](docs/augmentation.md). After installing requirements, run
`python scripts/check_augmentations.py` in the training environment before launch.

Production-grade training pipeline untuk model deteksi & segmentasi lubang jalan (pothole), dirancang untuk deployment di **NVIDIA Jetson Orin NX** dengan kamera **ZED X** di kendaraan yang bergerak 60–100 km/jam.

Web menyediakan impor dataset, studio augmentasi, Training dan Detect, serta riwayat dengan log dan unduhan artefak. [Jalankan web dan worker](SETUP.md#training-dan-detect-fase-4).

Konfigurasi systemd dan Nginx, smoke test, backup, dan prosedur rollback tersedia di [runbook pilot on-prem](deploy/web/README.md).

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

## Command Reference (`make`)

Pipeline ini dilengkapi automasi `Makefile` & wizard interaktif yang terhubung langsung ke server training (`172.17.17.18`).

| Perintah | Fungsi & Penggunaan |
|---|---|
| `make help` | Menampilkan seluruh daftar perintah yang tersedia. |
| `make train` | **Interactive Training Wizard**. Memandu end-to-end: input proyek, sinkronisasi dataset, pemilihan model/task (detect/segment), patch config otomatis, remote training (via `tmux`), dan auto-pull hasil. |
| `make sync` | Melakukan `rsync` seluruh source code, scripts, dan konfigurasi dari lokal ke server tanpa menjalankan training. |
| `make reformat-cvat INPUT="<path>" [OUTPUT="<path>"]` | Mengonversi raw dataset ekspor CVAT (format YOLO 1.1) menjadi standar format Ultralytics YOLO (`train/`, `valid/`, `test/`, `data.yaml`). |
| `make merge-datasets SRC1="<path>" SRC2="<path>" OUTPUT="<path>"` | Menggabungkan dua dataset YOLO (agregasi inkremental). |
| `make infer-cvat PROJECT=<nama> INPUT="<path>" [OUTPUT="<path>"] [CONF=0.25]` | **Headless GPU Auto-Annotation**. Upload gambar raw ke server, jalankan batch inference super cepat dengan GPU server (`RTX 5070 Ti`), export langsung ke format CVAT YOLO 1.1, dan otomatis pull hasilnya ke lokal. |
| `make logs PROJECT=<nama_projek>` | Memantau log training yang sedang berjalan secara live di server (`tmux attach` atau `tail -f`). |
| `make status` | Memeriksa seluruh sesi background training (`tmux`) yang aktif di server. |
| `make pull PROJECT=<nama_projek>` | Mengunduh hasil model (`best.pt`, evaluasi, metrik, log) dari server ke folder `output/<nama_projek>/` di lokal. |
| `make shell` | Membuka sesi interaktif terminal SSH langsung di direktori proyek server. |

---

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

## Headless training application

Run on the Linux training server (Python environment with PyTorch/CUDA and tmux):

```bash
pip install -r requirements.txt
python -m src.app tui
# Or: make tui
```

The interactive interface uses sequential menus. Start with `python scripts/app.py`
or `python -m src.app tui`. Use Up/Down and Enter to select, Escape to go back,
and Ctrl+Q to detach. Use Tab inside forms.

1. The main menu offers Training, Log, Detect, and Reformat.
2. Training opens the existing/new project picker and then continues to augmentation.
   Log lists runs across projects. Detect selects an existing project for its model.
   Reformat opens the input/output form directly.
3. Training asks for default/preset/custom augmentation, then first training or
   fine-tuning. Modifikasi preset selects an existing preset and opens its YAML editor.
   Tambah preset accepts a new name and YAML. Both save a new file under
   configs/presets on final training confirmation; existing presets are preserved.
4. Fine-tuning asks for old and new dataset YAML paths, merges them into a new
   project dataset, and selects the project's newest best.pt. Both sources remain
   untouched. Class mismatch is rejected. Review the selected weights before launch.
5. Validate and launch from the final review. Status lists runs without requiring
   typed IDs, shows errors and recent logs, and offers refresh, stop and resume.

Detection uses GPU 0 and defaults to the most recently modified best.pt within the
project, including legacy stage/run directories. Choose "Jelajahi" to browse for
another .pt file directly, starting at /home/jmto_lab on the server.
No path typing is required. The selected model is shown before launch and retained in
the job command. Detect also asks for a confidence threshold between 0 and 1
(initial value 0.25), shows it in the final review, and passes it to the worker.
It exports a CVAT YOLO package using the
existing inference script. Reformat calls the existing CVAT conversion script.
Both show progress and success/failure with an exit code. Choose a new output folder;
existing destinations are rejected. Training, Detect, and Reformat run in detached tmux workers. After the job is
submitted, Ctrl+Q closes the UI without terminating the worker. All three job types
appear in Log with persistent status, output location, exit code, and recent logs.

Noninteractive commands:

```bash
python -m src.app train --config configs/experiment.example.yaml
python -m src.app runs
python -m src.app status RUN_ID
python -m src.app stop RUN_ID
python -m src.app resume RUN_ID
python -m src.app evaluate RUN_ID --split val
python -m src.app evaluate RUN_ID --split test
```

Copy the example configuration and set your absolute dataset path before launch.
Augmentation defaults to Ultralytics. To preserve the existing traffic configuration,
set augmentation to {mode: preset, name: traffic-counting-v1}. Custom mode accepts a
config mapping using the existing augmentation schema. Saved presets can be selected
by name in the CLI configuration. Custom transforms require Albumentations; dependency
failures stop launch instead of silently changing augmentation.

For detection fine-tuning, select **Auto-tune** in the TUI or set
`tuning.enabled: true` in the experiment YAML. It screens three learning rates
(0.1×, 0.3×, and 1× `train.lr0`, default 0.001) for 30 epochs each using the
configured dataset, checkpoint, optimizer, and augmentations. If motion blur
is enabled, it also screens the best LR with blur turned off. The run records
its choice in `summary.yaml` before training for the configured epoch count.

Runs live in output/PROJECT/RUN_ID. Each contains experiment/data snapshots, a dataset
file manifest (paths, sizes, modification times), dependency/Git metadata, status,
metrics, log, and weights. Original dataset files must remain available for resume.
The file manifest is metadata, not a content hash. Workers acquire an exclusive OS
lock; a second worker fails rather than sharing the GPU. External training processes
are outside this lock. Stop waits until an epoch checkpoint is saved. Resume
retries unfinished Auto-tune trials from the original checkpoint and reuses
completed trials. Final training resumes from its most recent saved `last.pt`
with the original snapshot and selected settings.

Validation currently supports directory-based YOLO images/labels layouts. Dataset
YAML image lists and text-file manifests are not supported. GPU/tmux lifecycle and
throughput must be validated on the target Linux server before production operation.
The legacy PowerShell wizard remains available; the new UI is server-local.

Tests: python -m unittest tests.test_training_app tests.test_training_tui -v


### Dataset picker

Training lists discovered datasets instead of requiring a typed dataset path.
The list includes datasets under the repository datasets/data/dataset-test folders,
~/datasets, the configured on-prem dataset location and its siblings, project merge
outputs, and dataset paths recorded by earlier runs. Entries show folder, class
count, and full YAML location; datasets with missing train/val directories are omitted.
Fine-tuning uses the same picker for old and new data, putting the previous project
dataset first. A server directory browser is available for datasets elsewhere.

Choose Upload dataset baru to see an SCP command to run from another terminal on
the laptop. Upload the complete folder, including data.yaml and images/labels, then
choose Scan ulang. This is a guided SCP transfer, not an in-app local file upload.
CVAT exports must first go through the Reformat menu.


### Windows folder uploader for Detect / Reformat

From PowerShell in the repository on Windows:

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\upload-dataset.ps1
```

Choose a folder in the Windows dialog. The script reads the existing server profile
and uses Windows OpenSSH (ssh/scp), without WSL or a URL. SSH may prompt for login
or first-connection host verification. Cancel closes the dialog without uploading.
Transfer failures return an error; incomplete uploads stay in hidden .upload-* folders
and are not offered by the TUI. Successful uploads receive unique folder names and
never replace existing datasets. ZIP archives must be extracted before selection.

On the server choose Detect/Reformat, Upload dari Windows, then Scan ulang after
successful upload. Existing folders and Jelajahi start at /home/jmto_lab/datasets
when available. Detect accepts image folders without data.yaml. Reformat expects
CVAT YOLO images plus obj.names, optionally under obj_train_data.

Output directories are automatic and unique: detections under the project output,
converted datasets under the dataset directory so Training can discover them.
Confirmation shows input/model/output. Utility jobs run independently of the TUI in tmux and appear in Log.

Profile-only check (no dialog or transfer):
`powershell -NoProfile -ExecutionPolicy Bypass -File .\upload-dataset.ps1 -DryRun`

### Rename dataset labels

In dataset lists for Training, Detect, or Reformat, highlight a dataset and press
F2. Enter a display name and press Enter. Escape cancels and returns to the list.
Names persist locally in .dataset-names.json. This changes the displayed label only;
folder names, YAML paths, and existing training/resume references stay unchanged.
The shortcut applies to dataset lists, not the directory browser.


### Detect / Reformat history

Utility runs now persist task.json, status.json and train.log under output/PROJECT/RUN_ID
(Reformat uses the _utilities group). The log filename is shared with training for
compatibility with the existing viewer. Opening Log lists training and utility jobs.
Check running status before detaching. Completed and failed jobs remain visible after
closing or reopening the app. Worker launch failures are recorded too.

Detect/Reformat do not support checkpoint resume or training-style stop. Start a new
job to repeat a utility operation. Workers share the training lock: a conflicting job
fails explicitly rather than competing for resources. Utility operations launched by
older versions had no history records; those cannot be reconstructed automatically.


### Fine-tuning an already merged dataset

Fine-tuning offers two dataset choices: Sudah digabung uses one existing merged
dataset directly; Belum digabung asks for old and new datasets and merges them
only after final confirmation. Both initialize from the project's latest best.pt.
Selecting Sudah digabung never invokes merge again or asks for the source datasets.


### Training output stages

New initial training runs use output/PROJECT/pretrain/run_001, run_002, etc.
New fine-tuning runs use output/PROJECT/finetune/run_001, run_002, etc.
Each stage increments from its highest existing run number without overwriting it.
Resume keeps the original directory. Previously created timestamp directories remain
in place and are still listed in Log; active jobs are not moved.

CLI configurations accept stage: pretrain or stage: finetune (missing stage defaults
to finetune). Run names may repeat across projects/stages, so CLI status/stop/resume
can use PROJECT/STAGE/run_001; a bare run_001 is rejected when ambiguous. Timestamp
IDs remain supported. Detect/Reformat retain their existing utility job directories.


## Deployment weights

Training automatically creates verified `best-inference.pt` for deployment.
Keep `best.pt` / `last.pt` for training. For existing checkpoint conversion and
server instructions, see [Inference checkpoints](docs/inference-checkpoints.md).

## Dataset split

Reformat creates 80% training and 20% validation, with no test split.
Detect exports CVAT annotations; review/export them, then use Reformat.
Training and dataset merging preserve existing splits; they do not reshuffle them.
For older datasets, reformat the source into a new output folder to apply 80/20.
The geographic splitter defaults to 80/20 by segment (image counts may differ).
