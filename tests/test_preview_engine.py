"""Focused checks against the real CPU augmentation pipeline."""

import base64
from importlib.util import find_spec
from io import BytesIO

from PIL import Image
import pytest

from tests.web_fixture import populate_preview_dataset


@pytest.fixture
def preview(tmp_path, monkeypatch):
    if any(find_spec(name) is None for name in ("ultralytics", "albumentations", "torch", "cv2")):
        pytest.skip("Training dependencies unavailable")
    monkeypatch.setenv("YOLO_CONFIG_DIR", str(tmp_path / "ultralytics"))
    from src.app.preview_engine import render_preview

    def render(task="detect", sample=0, **options):
        dataset = tmp_path / task
        if not dataset.exists():
            populate_preview_dataset(dataset, task)
        request = {
            "data_yaml": dataset / "data.yaml",
            "sample": f"train/images/frame-{sample}.png",
            "task": task,
            "selection": {"mode": "custom", "config": {"enabled": False}},
            "seed": 42,
            "imgsz": 320,
            **options,
        }
        return render_preview(**request)

    return render


def mean_intensity(frame):
    data = base64.b64decode(frame["image"].split(",", 1)[1])
    with Image.open(BytesIO(data)) as image:
        return image.getpixel((20, image.height // 2))[0]


def test_disabled_recipe_and_background(preview):
    frames = preview()
    before, after = frames["original"], frames["result"]
    assert before == after
    assert before["annotations"][0]["coordinates"] == pytest.approx([0.4, 0.53125, 0.4, 0.1875])
    assert preview(sample=3)["result"]["annotations"] == []
    assert preview(selection={"mode": "ultralytics"})["result"]["image"].startswith("data:image/")


@pytest.mark.parametrize(
    ("effect", "params"),
    [
        ("gamma", {"gamma_limit": [160, 160]}),
        ("motion_blur", {"blur_limit": [11, 11], "allow_shifted": False}),
    ],
)
def test_forced_photometric_effect_uses_seed_and_preserves_targets(preview, effect, params):
    selection = {"mode": "custom", "config": {
        "enabled": True, effect: {"enabled": True, "p": 0, **params},
    }}
    recipe = preview(selection=selection)
    forced = preview(selection=selection, effect=effect)
    assert forced == preview(selection=selection, effect=effect)
    assert forced["result"]["image"] != recipe["result"]["image"]
    assert forced["result"]["annotations"] == forced["original"]["annotations"]
    if effect == "gamma":
        assert mean_intensity(forced["result"]) < mean_intensity(recipe["result"])
    assert selection["config"][effect]["p"] == 0


def test_native_flip_updates_polygon_and_mosaic_reports_sources(preview):
    selection = {"mode": "custom", "config": {"enabled": True, "geometric": {"fliplr": 1}}}
    flipped = preview(task="segment", selection=selection, effect="fliplr")
    before = flipped["original"]["annotations"][0]["coordinates"]
    after = flipped["result"]["annotations"][0]["coordinates"]
    assert min(after[::2]) == pytest.approx(1 - max(before[::2]))
    assert max(after[::2]) == pytest.approx(1 - min(before[::2]))
    assert (min(after[1::2]), max(after[1::2])) == pytest.approx((min(before[1::2]), max(before[1::2])))

    mosaic = preview(selection={"mode": "ultralytics"}, effect="mosaic")
    assert mosaic["result"]["annotations"]
    assert mosaic["result"]["image"] != mosaic["original"]["image"]
    assert len(set(mosaic["sources"])) > 1
