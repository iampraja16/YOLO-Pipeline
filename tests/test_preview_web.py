"""Contract checks for the preview routes with isolated datasets and presets."""

import shutil
from pathlib import Path

from fastapi.testclient import TestClient

from src.app.web import create_app
from tests.web_fixture import populate_preview_dataset

API = "/api/v1"


def test_lists_training_samples_and_saves_new_preset(tmp_path, monkeypatch):
    root = tmp_path / "datasets"
    populate_preview_dataset(root / "preview-deteksi")
    presets = tmp_path / "presets"
    shutil.copytree(Path(__file__).resolve().parents[1] / "configs" / "presets", presets)
    monkeypatch.setenv("YOLO_WEB_PRESETS", str(presets))
    monkeypatch.setenv("YOLO_CONFIG_DIR", str(tmp_path / "ultralytics"))
    client = TestClient(create_app(tmp_path / "output", dataset_root=root))

    datasets = client.get(API + "/datasets")
    assert datasets.is_success
    assert [item["id"] for item in datasets.json()["items"]] == ["preview-deteksi"]
    assert datasets.json()["items"][0]["task"] == "detect"
    samples = client.get(API + "/datasets/preview-deteksi/samples")
    assert samples.is_success, samples.text
    assert len(samples.json()["items"]) == 4
    assert all(item["id"].startswith("train/") for item in samples.json()["items"])
    assert client.get(API + "/datasets/hilang/samples").status_code == 404
    invalid = client.post(API + "/previews", json={
        "dataset_id": "preview-deteksi", "sample": "val/images/frame-0.png", "task": "detect",
        "selection": {"mode": "ultralytics"},
    })
    assert invalid.status_code == 422
    assert "split train" in invalid.json()["detail"]

    items = client.get(API + "/presets").json()["items"]
    assert "traffic-night-finetune-v1" in {item["name"] for item in items}
    request = {"name": "qa-preview", "config": {"enabled": False}}
    created = client.post(API + "/presets", json=request)
    assert created.is_success, created.text
    assert (presets / "qa-preview.yaml").is_file()
    assert client.post(API + "/presets", json=request).status_code == 409
    items = client.get(API + "/presets").json()["items"]
    assert "qa-preview" in {item["name"] for item in items}
