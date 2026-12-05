#!/usr/bin/env python3
"""
reformat_cvat.py — Convert CVAT YOLO 1.1 export format into Ultralytics YOLO dataset format.

Input (CVAT format):
  dataset_dir/
  ├── obj.names (or class list)
  ├── obj.data
  ├── train.txt
  └── obj_train_data/
      ├── image1.jpg
      ├── image1.txt
      └── ...

Output (Ultralytics standard, 80% train / 20% validation):
  output_dir/data.yaml
  output_dir/train/images/ and train/labels/
  output_dir/valid/images/ and valid/labels/
"""

import argparse
import os
import shutil
import sys
from pathlib import Path
import random
import yaml


def find_image_pairs(source_dir: Path):
    valid_exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    pairs = []
    
    # Check in obj_train_data subfolder or root
    search_dirs = [source_dir / "obj_train_data", source_dir]
    target_dir = None
    for d in search_dirs:
        if d.is_dir() and any(d.glob("*.jpg")) or any(d.glob("*.png")):
            target_dir = d
            break
            
    if not target_dir:
        raise FileNotFoundError(f"No image files found in {source_dir} or {source_dir / 'obj_train_data'}")

    for img_file in target_dir.iterdir():
        if img_file.suffix.lower() in valid_exts:
            label_file = img_file.with_suffix(".txt")
            if label_file.is_file():
                pairs.append((img_file, label_file))
            else:
                # Still include as negative sample if no label exists
                pairs.append((img_file, None))
                
    return pairs


def load_class_names(source_dir: Path):
    names_file = source_dir / "obj.names"
    if names_file.is_file():
        with open(names_file, "r", encoding="utf-8") as f:
            names = [line.strip() for line in f if line.strip()]
            return names
    return None


def main():
    parser = argparse.ArgumentParser(description="Reformat CVAT YOLO export to Ultralytics YOLO format")
    parser.add_argument("--input", "-i", required=True, help="Path to CVAT dataset directory")
    parser.add_argument("--output", "-o", required=True, help="Destination directory for reformatted dataset")
    parser.add_argument("--train-ratio", type=float, choices=[0.80], default=0.80, help="Train set ratio (fixed: 0.80)")
    parser.add_argument("--val-ratio", type=float, choices=[0.20], default=0.20, help="Validation set ratio (fixed: 0.20)")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for splitting")
    args = parser.parse_args()

    src_path = Path(args.input).resolve()
    out_path = Path(args.output).resolve()

    if not src_path.exists():
        print(f"Error: Input path not found: {src_path}", file=sys.stderr)
        sys.exit(1)

    print(f"Reading CVAT dataset from: {src_path}")
    pairs = find_image_pairs(src_path)
    print(f"Found {len(pairs)} image-label pairs.")

    class_names = load_class_names(src_path)
    if not class_names:
        print("Warning: obj.names not found. Defaulting class names.")
        class_names = ["class_0"]
    print(f"Classes ({len(class_names)}): {class_names}")

    if len(pairs) < 2:
        parser.error("At least two images are required for train/validation splitting")
    if out_path.exists() and any(out_path.iterdir()):
        parser.error("Output must be empty to avoid mixing previous splits")

    # Shuffle and split
    random.seed(args.seed)
    random.shuffle(pairs)

    n_total = len(pairs)
    n_train = int(n_total * args.train_ratio)

    splits = {
        "train": pairs[:n_train],
        "valid": pairs[n_train:]
    }

    print(f"Splits -> Train: {len(splits['train'])}, Valid: {len(splits['valid'])}")

    # Create destination directories and copy with progress
    total_files = sum(len(p) for p in splits.values())
    done = 0

    for split_name, split_pairs in splits.items():
        img_dir = out_path / split_name / "images"
        lbl_dir = out_path / split_name / "labels"
        img_dir.mkdir(parents=True, exist_ok=True)
        lbl_dir.mkdir(parents=True, exist_ok=True)

        for img_file, lbl_file in split_pairs:
            shutil.copy2(img_file, img_dir / img_file.name)
            if lbl_file and lbl_file.is_file():
                shutil.copy2(lbl_file, lbl_dir / lbl_file.name)
            else:
                (lbl_dir / (img_file.stem + ".txt")).touch()

            done += 1
            bar = "#" * (done * 30 // total_files)
            pct = done * 100 // total_files
            print(f"\r  [{bar:<30}] {pct:3d}%  {done}/{total_files} ({split_name})", end="", flush=True)

    print()  # newline after progress bar

    # Generate data.yaml
    data_yaml = {
        "path": str(out_path.as_posix()),
        "train": "train/images",
        "val": "valid/images",
        "nc": len(class_names),
        "names": class_names
    }

    yaml_file = out_path / "data.yaml"
    with open(yaml_file, "w", encoding="utf-8") as f:
        yaml.dump(data_yaml, f, sort_keys=False)

    print(f"Created data.yaml at {yaml_file}")
    print(f"Reformat complete! Dataset ready at: {out_path}")


if __name__ == "__main__":
    main()
