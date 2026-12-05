"""
GeoSegmentSplitter — splits a dataset by geographic road segment,
NOT by random per-image sampling.

Why: consecutive frames from the same road segment are visually near-identical.
Random split would leak these frames between train/val/test and inflate metrics.
The splitter groups images by `segment_key` (e.g., road_segment_id in manifest)
then assigns whole segments to splits.

Usage:
    splitter = GeoSegmentSplitter(manifest_path, segment_key="road_segment_id")
    splits = splitter.split(ratios={"train": 0.80, "val": 0.20}, seed=42)
    splitter.save(splits, output_dir="splits/")
    splitter.check_leakage(splits)   # raises if same segment in multiple splits
"""
from __future__ import annotations

import json
import logging
import random
from collections import defaultdict
from pathlib import Path
from typing import Dict, List

import yaml

logger = logging.getLogger(__name__)


class GeoSegmentSplitter:
    def __init__(self, manifest_path: str | Path, segment_key: str = "road_segment_id"):
        self.manifest_path = Path(manifest_path)
        self.segment_key = segment_key
        self._manifest = self._load_manifest()

    # ------------------------------------------------------------------
    def _load_manifest(self) -> List[dict]:
        with open(self.manifest_path) as f:
            data = yaml.safe_load(f)
        entries = data.get("images", [])
        if not entries:
            raise ValueError(f"Manifest {self.manifest_path} has no 'images' list")
        return entries

    # ------------------------------------------------------------------
    def split(
        self,
        ratios: Dict[str, float] = None,
        seed: int = 42,
    ) -> Dict[str, List[dict]]:
        """Return dict {split_name: [manifest_entry, ...]}."""
        if ratios is None:
            ratios = {"train": 0.80, "val": 0.20}

        total = sum(ratios.values())
        if abs(total - 1.0) > 1e-6:
            raise ValueError(f"Ratios must sum to 1.0, got {total}")

        # Group image entries by segment
        seg_map: Dict[str, List[dict]] = defaultdict(list)
        for entry in self._manifest:
            seg_id = entry.get(self.segment_key)
            if seg_id is None:
                raise KeyError(
                    f"Entry {entry.get('filename', '?')} missing key '{self.segment_key}'. "
                    "Every image must have a segment identifier."
                )
            seg_map[seg_id].append(entry)

        segments = list(seg_map.keys())
        rng = random.Random(seed)
        rng.shuffle(segments)

        # Assign whole segments to splits
        n = len(segments)
        split_names = list(ratios.keys())
        cut_points = []
        acc = 0
        for name in split_names[:-1]:
            acc += ratios[name]
            cut_points.append(round(acc * n))

        splits: Dict[str, List[dict]] = {}
        prev = 0
        for i, name in enumerate(split_names):
            end = cut_points[i] if i < len(cut_points) else n
            segs_in_split = segments[prev:end]
            splits[name] = [entry for s in segs_in_split for entry in seg_map[s]]
            logger.info(
                "Split '%s': %d segments, %d images",
                name, len(segs_in_split), len(splits[name]),
            )
            prev = end

        self.check_leakage(splits)
        return splits

    # ------------------------------------------------------------------
    @staticmethod
    def check_leakage(splits: Dict[str, List[dict]], segment_key: str = "road_segment_id") -> None:
        """Raise ValueError if any segment_id appears in more than one split."""
        seen: Dict[str, str] = {}  # segment_id -> first split name
        for split_name, entries in splits.items():
            for entry in entries:
                seg = entry.get(segment_key)
                if seg is None:
                    continue
                if seg in seen and seen[seg] != split_name:
                    # Only fail if the SAME segment is in DIFFERENT splits
                    raise ValueError(
                        f"LEAKAGE DETECTED: segment '{seg}' appears in both "
                        f"'{seen[seg]}' and '{split_name}'. "
                        "Abort training and fix the split."
                    )
                seen[seg] = split_name
        logger.info("Leakage check passed — all segments are in exactly one split")

    # ------------------------------------------------------------------
    def save(self, splits: Dict[str, List[dict]], output_dir: str | Path) -> None:
        """Persist splits as JSON files for reproducibility."""
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        for name, entries in splits.items():
            path = out / f"{name}_split.json"
            with open(path, "w") as f:
                json.dump({"split": name, "images": entries}, f, indent=2)
            logger.info("Saved %s (%d images)", path, len(entries))

    # ------------------------------------------------------------------
    @staticmethod
    def load(split_file: str | Path) -> List[dict]:
        with open(split_file) as f:
            data = json.load(f)
        return data["images"]
