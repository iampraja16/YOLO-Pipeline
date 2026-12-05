"""Prepare portable inference weights without changing resume checkpoints."""
import logging
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace

logger = logging.getLogger(__name__)

# Run with -I and block src imports, including editable installations.
_VERIFY = r'''
import importlib.abc
import sys
import torch

class NoTrainingSource(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname == "src" or fullname.startswith("src."):
            raise ModuleNotFoundError("Inference artifact requires training source: " + fullname)

sys.meta_path.insert(0, NoTrainingSource())
from ultralytics import YOLO
torch.set_num_threads(1)
model = YOLO(sys.argv[1]).model.cpu().float().eval()
image = torch.arange(3 * 64 * 64, dtype=torch.float32).reshape(1, 3, 64, 64).remainder(256) / 255
with torch.inference_mode():
    result = model(image)
torch.save({"names": model.names, "prediction": result}, sys.argv[2])
'''


def prepare_inference(weights, output=None):
    """Convert a trusted training checkpoint; publish only after isolated verification."""
    import torch
    from ultralytics import YOLO

    source = Path(weights).resolve()
    target = Path(output).resolve() if output else source.with_name(source.stem + "-inference.pt")
    if source == target:
        raise ValueError("Inference output must differ from the training checkpoint")
    if target.suffix != ".pt":
        raise ValueError("Inference output must end with .pt")
    # Custom augmentation classes are available here, in the training environment.
    checkpoint = torch.load(source, map_location="cpu", weights_only=False)
    checkpoint.get("train_args", {}).pop("augmentations", None)
    for key in ("model", "ema"):
        args = getattr(checkpoint.get(key), "args", None)
        if isinstance(args, dict):
            args.pop("augmentations", None)
        elif isinstance(args, SimpleNamespace) and hasattr(args, "augmentations"):
            del args.augmentations

    target.parent.mkdir(parents=True, exist_ok=True)
    # Same filesystem permits atomic publication and preserves an existing good export on failure.
    with tempfile.TemporaryDirectory(prefix=".inference-", dir=target.parent) as temporary:
        temporary = Path(temporary)
        candidate = temporary / target.name
        result_path = temporary / "verification.pt"
        torch.save(checkpoint, candidate)
        del checkpoint
        process = subprocess.run(
            [sys.executable, "-I", "-c", _VERIFY, str(candidate), str(result_path)],
            cwd=temporary, capture_output=True, text=True, timeout=300,
            env={**os.environ, "YOLO_AUTOINSTALL": "false"},
        )
        if process.returncode:
            raise RuntimeError("Isolated inference verification failed:\n" + process.stdout + process.stderr)
        actual = torch.load(result_path, map_location="cpu", weights_only=True)
        original_threads = torch.get_num_threads()
        try:
            torch.set_num_threads(1)
            original = YOLO(str(source)).model.cpu().float().eval()
            image = torch.arange(3 * 64 * 64, dtype=torch.float32).reshape(1, 3, 64, 64).remainder(256) / 255
            with torch.inference_mode():
                expected = original(image)
            if original.names != actual["names"]:
                raise RuntimeError("Inference class names differ from the original checkpoint")
            torch.testing.assert_close(actual["prediction"], expected, rtol=0, atol=0)
        finally:
            torch.set_num_threads(original_threads)
        candidate.replace(target)
    logger.info("Verified inference weights: %s", target)
    return target


def export_best_inference(trainer):
    """Ultralytics on_train_end callback, also usable after a graceful stop."""
    return prepare_inference(trainer.best)
