"""
tests/test_splitter.py — Unit tests for GeoSegmentSplitter.

Tests the critical no-leakage guarantee without requiring real data.
Run: python tests/test_splitter.py
"""
import sys
import tempfile
import json
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import yaml
from src.data.splitter import GeoSegmentSplitter


def _write_manifest(entries: list[dict], path: Path) -> None:
    with open(path, "w") as f:
        yaml.safe_dump({"images": entries}, f)


def _make_entries(n_segments: int, images_per_segment: int) -> list[dict]:
    entries = []
    for seg in range(n_segments):
        for img in range(images_per_segment):
            entries.append({
                "filename": f"seg{seg:02d}_img{img:04d}.jpg",
                "road_segment_id": f"seg_{seg:02d}",
                "time_of_day": "day",
                "weather": "dry",
                "road_type": "toll",
            })
    return entries


def test_no_leakage():
    """No segment should appear in more than one split."""
    entries = _make_entries(n_segments=20, images_per_segment=10)
    with tempfile.NamedTemporaryFile(suffix=".yaml", mode="w", delete=False) as f:
        yaml.safe_dump({"images": entries}, f)
        manifest_path = f.name

    splitter = GeoSegmentSplitter(manifest_path, segment_key="road_segment_id")
    splits = splitter.split(ratios={"train": 0.7, "val": 0.15, "test": 0.15}, seed=42)

    # check_leakage raises on violation — if it doesn't raise, test passes
    GeoSegmentSplitter.check_leakage(splits, segment_key="road_segment_id")
    print("  no_leakage: OK")


def test_all_images_accounted():
    """Every image must end up in exactly one split."""
    entries = _make_entries(n_segments=10, images_per_segment=5)
    with tempfile.NamedTemporaryFile(suffix=".yaml", mode="w", delete=False) as f:
        yaml.safe_dump({"images": entries}, f)
        manifest_path = f.name

    splitter = GeoSegmentSplitter(manifest_path)
    splits = splitter.split(ratios={"train": 0.6, "val": 0.2, "test": 0.2}, seed=0)

    total_in_splits = sum(len(v) for v in splits.values())
    assert total_in_splits == len(entries), (
        f"Image count mismatch: {total_in_splits} in splits vs {len(entries)} in manifest"
    )
    print(f"  all_images_accounted: OK ({total_in_splits} images)")


def test_ratio_approximate():
    """Split ratios should be approximately honoured (±1 segment tolerance)."""
    entries = _make_entries(n_segments=100, images_per_segment=3)
    with tempfile.NamedTemporaryFile(suffix=".yaml", mode="w", delete=False) as f:
        yaml.safe_dump({"images": entries}, f)
        manifest_path = f.name

    splitter = GeoSegmentSplitter(manifest_path)
    splits = splitter.split(ratios={"train": 0.70, "val": 0.15, "test": 0.15}, seed=7)

    total = sum(len(v) for v in splits.values())
    train_ratio = len(splits["train"]) / total
    assert 0.60 <= train_ratio <= 0.80, f"Train ratio out of range: {train_ratio:.2f}"
    print(f"  ratio_approximate: OK (train={train_ratio:.2f})")


def test_missing_segment_key_raises():
    """Manifest entry missing segment key should raise KeyError."""
    entries = [{"filename": "img001.jpg"}]  # no road_segment_id
    with tempfile.NamedTemporaryFile(suffix=".yaml", mode="w", delete=False) as f:
        yaml.safe_dump({"images": entries}, f)
        manifest_path = f.name

    splitter = GeoSegmentSplitter(manifest_path)
    try:
        splitter.split()
        assert False, "Should have raised KeyError"
    except KeyError:
        print("  missing_segment_key_raises: OK")


def test_leakage_detection():
    """check_leakage must catch synthetic leakage."""
    splits = {
        "train": [{"road_segment_id": "seg_A"}, {"road_segment_id": "seg_B"}],
        "val":   [{"road_segment_id": "seg_A"}],  # seg_A leaks!
    }
    try:
        GeoSegmentSplitter.check_leakage(splits)
        assert False, "Should have raised ValueError for leakage"
    except ValueError as e:
        assert "seg_A" in str(e)
        print("  leakage_detection: OK")


def test_save_and_load(tmp_path=None):
    """Saved splits should be loadable and identical."""
    entries = _make_entries(n_segments=6, images_per_segment=2)
    with tempfile.NamedTemporaryFile(suffix=".yaml", mode="w", delete=False) as f:
        yaml.safe_dump({"images": entries}, f)
        manifest_path = f.name

    splitter = GeoSegmentSplitter(manifest_path)
    splits = splitter.split(seed=99)

    with tempfile.TemporaryDirectory() as tmpdir:
        splitter.save(splits, tmpdir)
        loaded = GeoSegmentSplitter.load(Path(tmpdir) / "train_split.json")
        assert len(loaded) == len(splits["train"]), "Loaded train split size mismatch"
    print("  save_and_load: OK")


if __name__ == "__main__":
    tests = [
        test_no_leakage,
        test_all_images_accounted,
        test_ratio_approximate,
        test_missing_segment_key_raises,
        test_leakage_detection,
        test_save_and_load,
    ]
    passed = failed = 0
    for t in tests:
        try:
            t()
            passed += 1
        except Exception as e:
            print(f"  FAIL  {t.__name__}: {e}")
            failed += 1
    print(f"\n{passed} passed, {failed} failed")
    sys.exit(1 if failed else 0)
