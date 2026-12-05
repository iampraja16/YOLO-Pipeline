#!/usr/bin/env python3
"""
infer_cvat.py — Fast GPU batch inference on headless server exporting directly to CVAT YOLO 1.1 format.
Ready to be zipped and imported directly into CVAT as pre-annotations.

Structure of output:
  <output_dir>/
  ├── obj_train_data/   ← original images + txt annotations (class cx cy w h normalized)
  ├── obj.data
  ├── obj.names         ← extracted automatically from model.names
  └── train.txt

Usage:
  python scripts/infer_cvat.py --weights output/project/pretrain/run_001/weights/best.pt \
                               --source data/unlabeled_images \
                               --output output/project/detections \
                               --conf 0.25 --device 0 --batch 16
"""

import argparse
import os
import shutil
import sys
from pathlib import Path
from ultralytics import YOLO


def parse_args():
    parser = argparse.ArgumentParser(description="Headless server inferencing to CVAT YOLO 1.1 format")
    parser.add_argument("--weights", "-w", required=True, help="Path to trained model checkpoint (.pt)")
    parser.add_argument("--source", "-s", required=True, help="Path to input directory containing images")
    parser.add_argument("--output", "-o", required=True, help="Path to output directory for CVAT package")
    parser.add_argument("--conf", "-c", type=float, default=0.25, help="Confidence threshold (default: 0.25)")
    parser.add_argument("--iou", type=float, default=0.45, help="NMS IoU threshold (default: 0.45)")
    parser.add_argument("--imgsz", type=int, default=640, help="Inference image size (default: 640)")
    parser.add_argument("--device", default="0", help="CUDA device index or 'cpu' (default: 0)")
    parser.add_argument("--batch", type=int, default=16, help="Batch size for faster GPU inference (default: 16)")
    return parser.parse_args()


def main():
    args = parse_args()

    weights_path = Path(args.weights).resolve()
    source_path  = Path(args.source).resolve()
    output_path  = Path(args.output).resolve()

    if not weights_path.is_file():
        print(f"Error: Weights file not found: {weights_path}", file=sys.stderr)
        sys.exit(1)

    if not source_path.is_dir():
        print(f"Error: Source image directory not found: {source_path}", file=sys.stderr)
        sys.exit(1)

    valid_exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    # ponytail: exclude plate crop/evidence images (e.g. *_plate_*.jpg or plate keyword)
    images = [
        f for f in source_path.rglob("*")
        if f.is_file()
        and f.suffix.lower() in valid_exts
        and "_plate_" not in f.stem.lower()
    ]
    images.sort()

    if not images:
        print(f"Error: No valid images found in {source_path}", file=sys.stderr)
        sys.exit(1)

    print(f"Loading model: {weights_path}")
    model = YOLO(str(weights_path))

    # Extract class names from model directly
    if isinstance(model.names, dict):
        class_names = [model.names[i] for i in sorted(model.names.keys())]
    elif isinstance(model.names, list):
        class_names = model.names
    else:
        class_names = ["object"]

    print(f"Detected model classes ({len(class_names)}): {class_names}")
    print(f"Running inference on {len(images)} images on device '{args.device}' (conf={args.conf}, batch={args.batch})...")

    obj_dir = output_path / "obj_train_data"
    obj_dir.mkdir(parents=True, exist_ok=True)

    # Run batched inference via generator / batch list
    train_paths = []
    total = len(images)
    processed = 0

    for i in range(0, total, args.batch):
        batch_files = images[i:i + args.batch]
        results = model.predict(
            source=batch_files,
            conf=args.conf,
            iou=args.iou,
            imgsz=args.imgsz,
            device=args.device,
            save=False,
            save_txt=False,
            verbose=False
        )

        for result, img_path in zip(results, batch_files):
            # 1. Copy image to obj_train_data
            dest_img = obj_dir / img_path.name
            shutil.copy2(img_path, dest_img)

            # 2. Write CVAT format annotations: <class_id> <cx> <cy> <w> <th> normalized
            label_file = obj_dir / (img_path.stem + ".txt")
            with open(label_file, "w", encoding="utf-8") as f:
                if result.boxes is not None and len(result.boxes):
                    for box in result.boxes:
                        cls_id = int(box.cls[0])
                        cx, cy, w, h = box.xywhn[0].tolist()
                        f.write(f"{cls_id} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}\n")

            train_paths.append(f"data/obj_train_data/{img_path.name}")
            processed += 1

        pct = processed * 100 // total
        bar = "#" * (processed * 30 // total)
        print(f"\r  [{bar:<30}] {pct:3d}% ({processed}/{total})", end="", flush=True)

    print()

    # Generate CVAT auxiliary descriptor files
    (output_path / "obj.names").write_text("\n".join(class_names) + "\n", encoding="utf-8")
    (output_path / "obj.data").write_text(
        f"classes = {len(class_names)}\n"
        f"train = data/train.txt\n"
        f"names = data/obj.names\n"
        f"backup = backup/\n",
        encoding="utf-8"
    )
    (output_path / "train.txt").write_text("\n".join(train_paths) + "\n", encoding="utf-8")

    print(f"\nInference & CVAT format packaging complete!")
    print(f"Output saved to: {output_path}")
    print(f"Classes: {class_names}")
    print(f"Total annotated images: {len(images)}")
    print("Next: Reformat the reviewed CVAT export into 80% train / 20% validation.")


if __name__ == "__main__":
    main()
