#!/usr/bin/env python3
"""Screen learning rates and motion blur from a fixed traffic checkpoint."""
import argparse
from copy import deepcopy
from math import isfinite
from pathlib import Path
import sys

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.app.dataset import load_dataset
from src.data.augmentations import build_training_augmentation, verify_training_augmentation
from src.export.inference import prepare_inference

LEARNING_RATES = (0.0001, 0.0003, 0.001)


def trial_settings(preset, blur):
    config = deepcopy(preset)
    config["motion_blur"]["enabled"] = blur
    return build_training_augmentation(config)


def scores(result, names):
    box = result.box
    return {
        "map50_95": float(box.map),
        "map50": float(box.map50),
        "recall": float(box.mr),
        "classes": {
            names[int(index)]: {
                "labels": int(result.nt_per_class[index]),
                "ap50_95": float(ap.mean()),
                "recall": float(recall),
            }
            for index, ap, recall in zip(box.ap_class_index, box.all_ap, box.r)
        },
    }


def name_list(names):
    return [names[i] for i in range(len(names))]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", required=True, type=Path)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--reference", type=Path, help="Optional candidate to score before tuning")
    parser.add_argument("--test-data", type=Path, help="Independent dataset YAML, using its val split")
    parser.add_argument("--screen-epochs", type=int, default=30)
    parser.add_argument("--epochs", type=int, default=150)
    parser.add_argument("--device", default="0")
    parser.add_argument("--batch", type=int, default=16)
    args = parser.parse_args()
    if min(args.screen_epochs, args.epochs, args.batch) < 1:
        parser.error("Epochs and batch must be positive.")
    for path in (args.weights, args.reference):
        if path is not None and not path.is_file():
            parser.error(f"Checkpoint not found: {path}")

    from ultralytics import YOLO

    data, _ = load_dataset(args.data)
    names = name_list(data["names"])
    baseline = YOLO(str(args.weights.resolve()))
    common = name_list(baseline.names)
    if baseline.task != "detect" or names[:len(common)] != common:
        parser.error("Dataset must start with the detection checkpoint's classes in the same order.")
    test = None
    if args.test_data:
        test, _ = load_dataset(args.test_data)
        test_names = name_list(test["names"])
        if test_names not in (common, names):
            parser.error("Independent evaluation must use the same class IDs.")
        suffixes = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
        seen = {p.stem for split in ("train", "val") for p in Path(data[split]).rglob("*")
                if p.suffix.lower() in suffixes}
        if any(p.stem in seen for p in Path(test["val"]).rglob("*") if p.suffix.lower() in suffixes):
            parser.error("Independent evaluation shares image names with the tuning dataset.")

    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    data_file = out / "data.yaml"
    data_file.write_text(yaml.safe_dump(data), encoding="utf-8")
    preset = yaml.safe_load((ROOT / "configs/presets/traffic-night-finetune-v1.yaml").read_text())
    report = {"weights": str(args.weights.resolve()), "data": str(args.data.resolve()),
              "classes_common": common, "classes_training": names, "trials": {}}

    def save_report():
        pending = out / "summary.tmp"
        pending.write_text(yaml.safe_dump(report, sort_keys=False), encoding="utf-8")
        pending.replace(out / "summary.yaml")

    def evaluate(model, dataset, tag):
        result = model.val(data=str(dataset), classes=list(range(len(common))),
                           device=args.device, imgsz=640, batch=args.batch, workers=4,
                           plots=False, project=str(out), name=tag)
        return scores(result, common)

    report["baseline"] = evaluate(baseline, data_file, "baseline")
    if args.reference:
        reference = YOLO(str(args.reference.resolve()))
        if name_list(reference.names)[:len(common)] != common:
            parser.error("Reference has different class IDs.")
        report["reference"] = evaluate(reference, data_file, "reference")
    save_report()

    def train(tag, lr, blur, epochs):
        model = YOLO(str(args.weights.resolve()))
        warmup = min(3, epochs - 1)
        stability = {"epochs_with_large_val_cls_loss": 0, "rejected": False}
        consecutive = 0

        def check_stability(trainer):
            nonlocal consecutive
            value = trainer.metrics.get("val/cls_loss")
            if value is None:
                return
            value = float(value)
            # The failed run repeatedly jumped above 100 during validation.
            large = value > 100
            stability["epochs_with_large_val_cls_loss"] += int(large)
            consecutive = consecutive + 1 if large else 0
            if not isfinite(value) or (trainer.epoch + 1 > warmup and consecutive >= 3):
                stability["rejected"] = True
                trainer.stop = True

        model.add_callback("on_pretrain_routine_end", verify_training_augmentation)
        model.add_callback("on_fit_epoch_end", check_stability)
        result = model.train(data=str(data_file), project=str(out), name=tag, epochs=epochs,
                             imgsz=640, batch=args.batch, device=args.device, workers=4,
                             seed=42, optimizer="AdamW", lr0=lr, warmup_epochs=warmup,
                             amp=True, plots=False, **trial_settings(preset, blur))
        info = {"lr0": lr, "motion_blur": blur, "checkpoint": str(model.trainer.best),
                **stability}
        if not info["rejected"]:
            info.update(scores(result, names))
        report["trials"][tag] = info
        save_report()
        return info

    screening = [train(f"lr_{lr:g}", lr, True, args.screen_epochs) for lr in LEARNING_RATES]
    stable = [info for info in screening if not info["rejected"]]
    if not stable:
        raise RuntimeError("Every LR trial was rejected. See summary.yaml and individual run logs.")
    best = max(stable, key=lambda info: info["map50_95"])
    without_blur = train("without_blur", best["lr0"], False, args.screen_epochs)
    if not without_blur["rejected"] and without_blur["map50_95"] > best["map50_95"]:
        best = without_blur
    report["selected"] = {"lr0": best["lr0"], "motion_blur": best["motion_blur"]}
    save_report()
    full = train("full", best["lr0"], best["motion_blur"], args.epochs)
    if full["rejected"]:
        raise RuntimeError("Full training was rejected. See summary.yaml and full/results.csv.")
    model = YOLO(full["checkpoint"])
    report["candidate_common_validation"] = evaluate(model, data_file, "candidate_common")
    if test:
        test_file = out / "test.yaml"
        test_file.write_text(yaml.safe_dump(test), encoding="utf-8")
        report["baseline_test"] = evaluate(baseline, test_file, "baseline_test")
        report["candidate_test"] = evaluate(model, test_file, "candidate_test")
    report["deployment_review"] = "Compare on independently reviewed day and night data."
    save_report()
    prepare_inference(full["checkpoint"])


if __name__ == "__main__":
    main()
