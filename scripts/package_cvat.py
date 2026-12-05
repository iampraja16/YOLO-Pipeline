#!/usr/bin/env python3
"""
package_cvat.py — Package images and existing YOLO txt labels into CVAT YOLO 1.1 format.
Stdlib only (no torch/cv2 needed).

Input:
  folder/
  ├── img1.jpg
  ├── img1.txt
  └── ...

Output (CVAT YOLO 1.1 format):
  output/
  ├── obj_train_data/
  │   ├── img1.jpg
  │   └── img1.txt
  ├── obj.data
  ├── obj.names
  └── train.txt
"""

import argparse
import shutil
import sys
from pathlib import Path

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
COCO_VEHICLES = {2: "car", 5: "bus", 7: "truck"}


def parse_args():
    p = argparse.ArgumentParser(description="Package images + txt labels into CVAT YOLO 1.1 format")
    p.add_argument("--input", "-i", required=True, help="Directory containing images and txt labels")
    p.add_argument("--output", "-o", default=None, help="Output directory (default: <input>_cvat)")
    p.add_argument("--names", "-n", default=None, help="Comma-separated class names or path to names/yaml file")
    p.add_argument("--no-remap", action="store_true", help="Keep original class IDs without remapping to 0..N-1")
    return p.parse_args()


def resolve_names(names_arg: str | None, unique_ids: list[int], src_dir: Path) -> tuple[list[str], dict[int, int]]:
    """Determine class names and class ID mapping."""
    names = []

    # 1. User supplied argument
    if names_arg:
        p = Path(names_arg)
        if p.is_file():
            if p.suffix in (".yaml", ".yml"):
                import yaml  # optional if yaml file passed
                data = yaml.safe_load(p.read_text(encoding="utf-8"))
                names = list(data.get("names", {}).values()) if isinstance(data.get("names"), dict) else data.get("names", [])
            else:
                names = [line.strip() for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]
        else:
            names = [x.strip() for x in names_arg.split(",") if x.strip()]

    # 2. Look for obj.names or classes.txt in source directory
    if not names:
        for candidate in ("obj.names", "classes.txt"):
            f = src_dir / candidate
            if f.is_file():
                names = [line.strip() for line in f.read_text(encoding="utf-8").splitlines() if line.strip()]
                break

    # 3. Known COCO vehicle shortcut if IDs match
    if not names and set(unique_ids).issubset(set(COCO_VEHICLES.keys())):
        names = [COCO_VEHICLES[i] for i in sorted(unique_ids)]

    # 4. Fallback: generic class names
    if not names:
        names = [f"class_{i}" for i in sorted(unique_ids)]

    # Build ID map: old_id -> 0..N-1
    sorted_old = sorted(unique_ids)
    if len(names) == len(sorted_old):
        id_map = {old: idx for idx, old in enumerate(sorted_old)}
    else:
        # If user passed custom full list (e.g. COCO 80 classes)
        id_map = {old: old for old in sorted_old}

    return names, id_map


def main():
    args = parse_args()
    src = Path(args.input).resolve()
    if not src.is_dir():
        print(f"Error: Input directory not found: {src}", file=sys.stderr)
        sys.exit(1)

    dst = Path(args.output).resolve() if args.output else src.parent / f"{src.name}_cvat"
    obj_dir = dst / "obj_train_data"
    obj_dir.mkdir(parents=True, exist_ok=True)

    # Collect images
    images = [f for f in src.iterdir() if f.is_file() and f.suffix.lower() in IMG_EXTS]
    if not images:
        print(f"Error: No images found in {src}", file=sys.stderr)
        sys.exit(1)

    images.sort(key=lambda x: x.name)

    # Scan unique class IDs from txt
    unique_ids = set()
    for img in images:
        txt = img.with_suffix(".txt")
        if txt.is_file():
            for line in txt.read_text(encoding="utf-8", errors="ignore").splitlines():
                parts = line.strip().split()
                if parts and parts[0].isdigit():
                    unique_ids.add(int(parts[0]))

    names, id_map = resolve_names(args.names, sorted(unique_ids), src)
    if args.no_remap:
        id_map = {i: i for i in unique_ids}

    print(f"Input:       {src} ({len(images)} images)")
    print(f"Output:      {dst}")
    print(f"Original IDs: {sorted(unique_ids)}")
    print(f"Class names: {names}")
    print(f"ID mapping:  {id_map}")

    train_lines = []
    total = len(images)

    for i, img in enumerate(images, 1):
        # 1. Copy image
        shutil.copy2(img, obj_dir / img.name)

        # 2. Process / copy annotation txt
        src_txt = img.with_suffix(".txt")
        dst_txt = obj_dir / (img.stem + ".txt")

        if src_txt.is_file():
            out_rows = []
            for line in src_txt.read_text(encoding="utf-8", errors="ignore").splitlines():
                parts = line.strip().split()
                if not parts:
                    continue
                if parts[0].isdigit():
                    old_c = int(parts[0])
                    new_c = id_map.get(old_c, old_c)
                    parts[0] = str(new_c)
                out_rows.append(" ".join(parts))
            dst_txt.write_text("\n".join(out_rows) + ("\n" if out_rows else ""), encoding="utf-8")
        else:
            dst_txt.write_text("", encoding="utf-8")

        train_lines.append(f"data/obj_train_data/{img.name}")

        if i % 100 == 0 or i == total:
            print(f"\rProcessing: {i}/{total} ({i * 100 // total}%)", end="", flush=True)

    print()

    # 3. Write CVAT descriptor files
    (dst / "obj.names").write_text("\n".join(names) + "\n", encoding="utf-8")
    (dst / "obj.data").write_text(
        f"classes = {len(names)}\n"
        f"train = data/train.txt\n"
        f"names = data/obj.names\n"
        f"backup = backup/\n",
        encoding="utf-8",
    )
    (dst / "train.txt").write_text("\n".join(train_lines) + "\n", encoding="utf-8")

    print(f"All done! CVAT YOLO 1.1 format ready at: {dst}")


if __name__ == "__main__":
    main()
