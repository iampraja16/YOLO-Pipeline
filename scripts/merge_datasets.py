#!/usr/bin/env python3
"""
merge_datasets.py — Merge two Ultralytics YOLO datasets into one.

Both datasets must have the same class list (nc and names must match).
Output preserves train/valid/test splits. Duplicate filenames are
de-duplicated by appending the source index as a suffix.

Usage:
    python scripts/merge_datasets.py --src1 /path/a --src2 /path/b --output /path/merged
"""

import argparse
import shutil
import sys
from pathlib import Path

import yaml


def load_yaml(path: Path) -> dict:
    with open(path) as f:
        return yaml.safe_load(f) or {}


def validate_classes(yaml1: dict, yaml2: dict) -> None:
    if yaml1.get("nc") != yaml2.get("nc") or yaml1.get("names") != yaml2.get("names"):
        print("WARNING: class mismatch between datasets.")
        print(f"  SRC1: nc={yaml1.get('nc')}, names={yaml1.get('names')}")
        print(f"  SRC2: nc={yaml2.get('nc')}, names={yaml2.get('names')}")
        print("  Proceeding with SRC1 class definition.")


def merge_split(src1: Path, src2: Path, out: Path, split: str) -> tuple[int, int]:
    copied1 = copied2 = 0

    # Count total files first for progress
    total = sum(
        sum(1 for f in (src / split / "images").iterdir() if f.is_file())
        for src in [src1, src2]
        if (src / split / "images").exists()
    )
    done = 0

    for src_idx, src_root in enumerate([src1, src2], start=1):
        img_src = src_root / split / "images"
        lbl_src = src_root / split / "labels"
        if not img_src.exists():
            continue

        img_dst = out / split / "images"
        lbl_dst = out / split / "labels"
        img_dst.mkdir(parents=True, exist_ok=True)
        lbl_dst.mkdir(parents=True, exist_ok=True)

        for img in img_src.iterdir():
            if not img.is_file():
                continue
            dst_name = img.name
            if (img_dst / dst_name).exists():
                dst_name = f"{img.stem}_src{src_idx}{img.suffix}"

            shutil.copy2(img, img_dst / dst_name)

            lbl = lbl_src / (img.stem + ".txt")
            lbl_dst_file = lbl_dst / (Path(dst_name).stem + ".txt")
            if lbl.exists():
                shutil.copy2(lbl, lbl_dst_file)
            else:
                lbl_dst_file.touch()

            if src_idx == 1:
                copied1 += 1
            else:
                copied2 += 1

            done += 1
            if total > 0:
                bar = "#" * (done * 30 // total)
                pct = done * 100 // total
                print(f"\r  [{bar:<30}] {pct:3d}%  {done}/{total} ({split})", end="", flush=True)

    if total > 0:
        print()

    return copied1, copied2


def main():
    parser = argparse.ArgumentParser(description="Merge two Ultralytics YOLO datasets")
    parser.add_argument("--src1", required=True, help="Path to first dataset (older)")
    parser.add_argument("--src2", required=True, help="Path to second dataset (newer)")
    parser.add_argument("--output", required=True, help="Output merged dataset path")
    args = parser.parse_args()

    src1 = Path(args.src1)
    src2 = Path(args.src2)
    out  = Path(args.output)

    for p in [src1, src2]:
        if not p.exists():
            print(f"Error: path not found: {p}", file=sys.stderr)
            sys.exit(1)

    # Load and validate class definitions
    yaml1 = load_yaml(src1 / "data.yaml") if (src1 / "data.yaml").exists() else {}
    yaml2 = load_yaml(src2 / "data.yaml") if (src2 / "data.yaml").exists() else {}
    validate_classes(yaml1, yaml2)

    total1 = total2 = 0
    for split in ["train", "valid", "test"]:
        c1, c2 = merge_split(src1, src2, out, split)
        if c1 or c2:
            print(f"  {split}: {c1} from src1, {c2} from src2")
        total1 += c1
        total2 += c2

    # Write merged data.yaml using src1 class definition
    merged_yaml = {
        "path": str(out.as_posix()),
        "train": "train/images",
        "val":   "valid/images",
        "test":  "test/images",
        "nc":    yaml1.get("nc", yaml2.get("nc", 1)),
        "names": yaml1.get("names", yaml2.get("names", ["object"])),
    }
    with open(out / "data.yaml", "w") as f:
        yaml.dump(merged_yaml, f, sort_keys=False)

    print(f"\nMerged: {total1 + total2} total images ({total1} from src1, {total2} from src2)")
    print(f"Output: {out}")
    print(f"data.yaml: nc={merged_yaml['nc']}, names={merged_yaml['names']}")


if __name__ == "__main__":
    main()
