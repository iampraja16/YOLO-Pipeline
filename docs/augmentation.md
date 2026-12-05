# Traffic augmentation: installation and validation

These are conservative starting presets for 640px vehicle/plate detection, not
an accuracy guarantee. Fine-tuning requires real night/rain frames from the target
camera. No Flare7K dataset, texture pack or model download is needed by the presets.

## Install before starting the training image/container

Use Python 3.10 or 3.11 and a clean environment. Install the PyTorch/torchvision
build appropriate for the server's CUDA driver first (as in SETUP.md), then:

```sh
python -m pip install -r requirements.txt
python -m pip check
export YOLO_AUTOINSTALL=false
python scripts/check_augmentations.py
python -m unittest tests.test_augmentations tests.test_stratified_evaluation
```

Run these commands in the **training environment**, not just the upload client.
When building a training image, make the first three commands build steps and fail
the build if any fails. This repository has no Dockerfile; the checks can also run
as deployment/startup gates on the existing server. The augmentation check uses
synthetic pixels and does not need a GPU, training dataset, weights, or network.
After syncing updated code to an existing server, repeat the install and checks.
Uploading images alone does not install Python dependencies.
Keep `YOLO_AUTOINSTALL=false` in the training container/server environment to
prevent Ultralytics from attempting package installation during a run. The check
also verifies JPG/PNG encoding and decoding. Uploaded datasets should use these
formats; convert HEIC/HEIF files before uploading.

The factory intentionally requires Albumentations 1.4.3. Newer releases renamed
parameters and changed defaults. Do not upgrade it independently. NumPy, SciPy,
scikit-image, scikit-learn and both OpenCV distributions are pinned in requirements.
Ultralytics and Albumentations declare different OpenCV distributions, so both are
pinned to the same release; use a clean rebuild instead of piecemeal upgrades.
On minimal Linux base images, the Ultralytics-required OpenCV wheel may also need
`libgl1` and `libglib2.0-0` installed by the OS package manager.

## Select the preset

`scripts/train.py` reads `configs/training.yaml`. The stage-specific settings are:

```yaml
pretrain:
  augmentation_config: configs/presets/traffic-pretrain-v1.yaml
finetune:
  augmentation_config: configs/presets/traffic-night-finetune-v1.yaml
```

The global `augmentation_config` remains the fallback for configurations without
a stage override. HPO follows the fine-tuning preset.

For the TUI, choose **Pilih preset tersimpan**, then the appropriate preset. The
**Default Ultralytics** option intentionally retains native Ultralytics behavior;
it does not select a project preset. For the application CLI experiment YAML:

```yaml
stage: finetune
augmentation:
  mode: preset
  name: traffic-night-finetune-v1
```

Keep the other required experiment fields (`weights`, `data`, etc.). The pretrain
preset uses moderate photometric changes and Mosaic 0.3. Night fine-tuning uses
smaller brightness/gamma/color changes, Mosaic 0, no downscale, no synthetic rain,
and no random sun flare. Blur alternatives and sharpening are off to reduce
destructive combinations on small plates. The legacy traffic-counting-v1 remains
available with its original explicit Mosaic setting.

To disable all custom and native augmentation for a baseline:

```yaml
augmentation:
  mode: custom
  config:
    enabled: false
```

This still performs the resizing/letterboxing needed by the model. For preset or
custom mode, set `mosaic`, `mixup`, `cutmix`, `copy_paste`, and `close_mosaic` under
`geometric`; setting them under `train` is rejected rather than silently ignored.
In Ultralytics-default mode those options can be set under `train`.

## Verify what actually runs

Both training entry points and HPO check the actual training dataloader before
the first epoch. They write `augmentation_effective.yaml` into the run directory,
including library versions, serialized transforms, and effective native settings.
Missing or mismatched custom pipelines raise an error. This also runs on resume;
YOLO retains checkpoint native settings on resume, so use a new fine-tuning run
when changing augmentation policy. Do not edit presets mid-run.

Photometric transforms accept BGR input and return BGR output, converting to RGB
internally. The preview script uses the same factory. Its preview is photometric
only; inspect YOLO `train_batch*.jpg` for the complete geometric/Mosaic pipeline.
Gamma below 100 brightens; above 100 darkens. Gaussian noise limits are variance
in uint8 units, not standard deviation.

## Night/rain acceptance experiment

Compare native YOLO, the legacy preset, and the new preset using the same initial
weights, training budget, and dataset splits. Split by camera/recording session,
not neighboring video frames. Evaluate day, dry night, rainy day, rainy night and
heavy glare separately, including object-size and vehicle/plate-class breakdowns.
Measure recall at an operational false-positive limit and plate-color confusion;
if counting is the product, measure counting error on held-out video too. Repeat
the best candidates with multiple seeds. Set acceptance thresholds before testing.

`scripts/evaluate_stratified.py` resolves filenames relative to `data.yaml:test`
under the environment's `base_data_dir`; absolute filenames also work. Split JSON
entries use `filename`, `time_of_day`, `weather`, `road_type`, and optional `glare`
(e.g. `none`, `low`, `high`). Missing files/empty splits fail; any failed condition
is saved in the report and results in a nonzero exit. The placeholder
`src.evaluation.StratifiedEvaluator` is not used by this CLI; use the CLI for real
evaluation. Do not use synthetic validation images to claim real-night accuracy.

Source-conditioned glare synthesis is a separate experiment, not enabled here:
random solar flare is not a calibrated vehicle-headlight model. Real glare data
is the baseline. Future synthesis should be centered on verified light sources
and preserve observable object evidence before its benefit is tested.
