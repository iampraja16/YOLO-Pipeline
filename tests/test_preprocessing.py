"""
tests/test_preprocessing.py — Unit tests for preprocessing pipeline.

Requires: numpy, PyYAML, opencv-python-headless (cv2).
If cv2 is not installed, these tests are skipped with a clear message.
Run: python tests/test_preprocessing.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

try:
    import cv2
    _HAS_CV2 = True
except ImportError:
    _HAS_CV2 = False
    print("WARNING: cv2 not installed — preprocessing tests require opencv-python-headless")
    print("Install with: pip install opencv-python-headless")
    print("0 passed, 0 failed (skipped)")
    sys.exit(0)

import numpy as np
from src.data.preprocessing import letterbox_resize, preprocess_image


# Minimal inline config (mirrors preprocessing_config.yaml defaults)
_CONFIG = {
    "input_size": [640, 640],
    "letterbox": {"enabled": True, "fill_color": [114, 114, 114]},
    "normalize": {"scale": 255.0, "mean": None, "std": None},
    "channel_order": "RGB",
    "dtype": "float32",
}


def test_letterbox_output_shape():
    """Output must be exactly the target size."""
    img = np.zeros((1080, 1920, 3), dtype=np.uint8)
    out, scale, pad = letterbox_resize(img, (640, 640))
    assert out.shape == (640, 640, 3), f"Wrong shape: {out.shape}"
    print("  letterbox_output_shape: OK")


def test_letterbox_aspect_ratio_preserved():
    """Letterbox should not distort — the scaled region should maintain aspect ratio."""
    img = np.zeros((100, 200, 3), dtype=np.uint8)  # 2:1 aspect ratio
    out, scale, (pad_w, pad_h) = letterbox_resize(img, (100, 100))
    # Scaled: 200*0.5=100 wide, 100*0.5=50 high → pad_h should be 25 each side
    assert out.shape == (100, 100, 3)
    assert pad_h == 25, f"Expected pad_h=25, got {pad_h}"
    assert pad_w == 0, f"Expected pad_w=0, got {pad_w}"
    print("  letterbox_aspect_ratio_preserved: OK")


def test_letterbox_fill_color():
    """Padding regions should be filled with the specified fill color."""
    img = np.zeros((50, 100, 3), dtype=np.uint8)  # 2:1 → letterboxed to 100x100
    fill = (114, 114, 114)
    out, _, (pw, ph) = letterbox_resize(img, (100, 100), fill_color=fill)
    # Top padding row should be fill color
    if ph > 0:
        top_row = out[0, 50, :]  # middle column, top pad area
        assert tuple(top_row) == fill, f"Fill color wrong: {tuple(top_row)}"
    print("  letterbox_fill_color: OK")


def test_preprocess_output_dtype_shape():
    """preprocess_image should return float32 (1,3,H,W)."""
    img_bgr = np.random.randint(0, 255, (1080, 1920, 3), dtype=np.uint8)
    out = preprocess_image(img_bgr, config=_CONFIG)
    assert out.dtype == np.float32, f"Expected float32, got {out.dtype}"
    assert out.shape == (1, 3, 640, 640), f"Expected (1,3,640,640), got {out.shape}"
    print("  preprocess_output_dtype_shape: OK")


def test_preprocess_value_range():
    """Normalized output should be in [0, 1] with scale=255 and no mean/std."""
    img_bgr = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
    out = preprocess_image(img_bgr, config=_CONFIG)
    assert float(out.min()) >= 0.0, f"Min below 0: {out.min()}"
    assert float(out.max()) <= 1.0, f"Max above 1: {out.max()}"
    print("  preprocess_value_range: OK")


def test_preprocess_deterministic():
    """Same input → same output (no randomness in preprocessing)."""
    img_bgr = np.random.randint(0, 255, (720, 1280, 3), dtype=np.uint8)
    out1 = preprocess_image(img_bgr, config=_CONFIG)
    out2 = preprocess_image(img_bgr, config=_CONFIG)
    assert np.allclose(out1, out2), "Preprocessing is not deterministic"
    print("  preprocess_deterministic: OK")


def test_build_transform_callable():
    """build_transform should return a callable that produces valid output."""
    from src.data.preprocessing import build_transform
    import tempfile, yaml, os

    # Write a temp config to avoid requiring the real file on disk
    cfg = _CONFIG.copy()
    with tempfile.NamedTemporaryFile(suffix=".yaml", mode="w", delete=False) as f:
        yaml.safe_dump(cfg, f)
        tmp_cfg = f.name

    transform = build_transform(tmp_cfg)
    img = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
    out = transform(img)
    assert out.shape == (1, 3, 640, 640)
    os.unlink(tmp_cfg)
    print("  build_transform_callable: OK")


if __name__ == "__main__":
    tests = [
        test_letterbox_output_shape,
        test_letterbox_aspect_ratio_preserved,
        test_letterbox_fill_color,
        test_preprocess_output_dtype_shape,
        test_preprocess_value_range,
        test_preprocess_deterministic,
        test_build_transform_callable,
    ]
    passed = failed = 0
    for t in tests:
        try:
            t()
            passed += 1
        except Exception as e:
            print(f"  FAIL  {t.__name__}: {e}")
            import traceback; traceback.print_exc()
            failed += 1
    print(f"\n{passed} passed, {failed} failed")
    sys.exit(1 if failed else 0)
