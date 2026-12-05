# Inference checkpoints

Training via the TUI, pretrain/finetune trainer, and HPO produces
`weights/best-inference.pt` after successful training. A graceful TUI stop also
exports the best saved checkpoint. Failed/abruptly killed jobs do not promise an export.

Deploy `best-inference.pt`. Keep `best.pt` and `last.pt` for training/resume.
Original checkpoints are left unchanged by this exporter; Ultralytics may strip
some training state itself during final evaluation. Augmentation configuration
is recorded in `augmentation_effective.yaml`. Inference copies drop only the `augmentations`
configuration in checkpoint `train_args` and model/EMA `args`.

Before publishing, the exporter loads the copy in an isolated Python process
that blocks all imports of the training project's `src` package. It runs CPU
inference on a deterministic 64x64 input, checks class names, and compares raw
model outputs exactly with the original checkpoint. It preserves weight precision
and publishes atomically only after all checks pass. This is a portability smoke
test, not a replacement for validation on real traffic images or in the server's
actual Ultralytics/PyTorch environment.

## Existing checkpoints

Run from the training project, using the environment that trained the model:

```bash
python scripts/prepare_inference.py --weights output/PROJECT/finetune/run_001/weights/best.pt
```

This creates `best-inference.pt` beside the input without overwriting the source.
Repeat for any older run you need to deploy. Optional `--output /path/model.pt`
selects a different destination; it cannot be the source checkpoint.
Only convert trusted checkpoints, since loading them executes Python pickle.
If verification fails, the command fails and leaves any previous export intact.

## Traffic-counter deployment

Copy the verified file to `/home/aicctv/models/traffic-counter/best-inference.pt`,
then test it from the traffic-counter project before changing the active model:

```bash
docker compose run --rm --no-deps --entrypoint python counter-wim-01 \
  -c "from ultralytics import YOLO; YOLO('/app/models/best-inference.pt'); print('Model loaded')"
```

Validate predictions on representative traffic images. Then set the server's
`.env` to `MODEL_PATH=/app/models/best-inference.pt` and `MODEL_FORMAT=pt` and run
`docker compose up -d counter-wim-01` to recreate the service with that environment.
Alternatively use the verified file as `best.pt`, keeping a backup of the previous
active weights, and restart the counter. TensorRT users must rebuild the engine
from the new weights on the target server before selecting engine format.
