"""HTTP boundary and process isolation for the augmentation workspace."""
import json
import os
import re
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import BoundedSemaphore
from typing import Literal

import yaml
from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel, Field

from . import augmentation
from .dataset import load_dataset
from .import_web import IMAGE_TYPES, NAME, safe_entry
from .runner import ROOT

API = "/api/v1"
PRESET_NAME = r"^[a-zA-Z0-9_-]{1,64}$"
NATIVE = {"geometric": {
    "rotation": 0.0, "translation": 0.1, "scale_range": [0.5, 1.5],
    "shear": 0.0, "perspective": 0.0, "fliplr": 0.5, "flipud": 0.0,
    "hsv_h": 0.015, "hsv_s": 0.7, "hsv_v": 0.4, "mosaic": 1.0,
    "mixup": 0.0, "cutmix": 0.0, "copy_paste": 0.0, "close_mosaic": 10,
}}


class Selection(BaseModel):
    mode: Literal["ultralytics", "preset", "custom"]
    name: str | None = Field(default=None, pattern=PRESET_NAME)
    config: dict | None = None


class PreviewRequest(BaseModel):
    dataset_id: str = Field(pattern=NAME)
    sample: str = Field(min_length=1, max_length=1024)
    task: Literal["detect", "segment"]
    selection: Selection
    seed: int = Field(default=42, ge=0, le=2**32 - 1)
    imgsz: int = Field(default=640, ge=32, le=1280, multiple_of=32)
    effect: str | None = Field(default=None, pattern=r"^[a-z][a-z0-9_]{0,63}$")
    epoch: int = Field(default=0, ge=0, le=10000)
    epochs: int = Field(default=100, ge=1, le=10001)
    revision: int = Field(default=0, ge=0)


class PresetRequest(BaseModel):
    name: str = Field(pattern=PRESET_NAME)
    config: dict


def dataset_yaml(root: Path, name: str) -> Path:
    if not re.fullmatch(NAME, name):
        raise HTTPException(404, "Dataset tidak ditemukan.")
    path = root / name / "data.yaml"
    if not safe_entry(path) or not path.is_file():
        raise HTTPException(404, "Dataset tidak ditemukan.")
    return path


def client_sample(path: Path, sample: str) -> Path:
    parts = sample.split("/")
    if any(not part or part in {".", ".."} or "\\" in part or ":" in part for part in parts):
        raise HTTPException(422, "Sampel tidak valid.")
    selected = path.parent.joinpath(*parts)
    if selected.suffix.lower() not in IMAGE_TYPES or not safe_entry(selected) or not selected.is_file():
        raise HTTPException(404, "Sampel tidak ditemukan.")
    train = train_images(path)
    if not selected.is_relative_to(train):
        raise HTTPException(422, "Pilih gambar dari split train.")
    return selected


def train_images(path: Path) -> Path:
    try:
        data, _ = load_dataset(path)
        train = Path(data["train"])
        if train.is_relative_to(path.parent) and safe_entry(train):
            return train
    except (ValueError, OSError, TypeError, yaml.YAMLError):
        pass
    raise HTTPException(422, "Split train tidak tersedia di folder dataset.")


def register_preview(app: FastAPI, root: Path) -> None:
    root = root.resolve()
    slots = BoundedSemaphore(1)

    def worker(action: str, payload: dict):
        encoded = json.dumps(payload)
        if len(encoded) > 65536:
            raise HTTPException(413, "Konfigurasi augmentasi terlalu besar.")
        if not slots.acquire(timeout=2):
            raise HTTPException(503, "Preview lain sedang diproses. Coba lagi sebentar.")
        try:
            with TemporaryDirectory(prefix="yolo-preview-settings-") as settings:
                result = subprocess.run(
                    [os.getenv("YOLO_WEB_PREVIEW_PYTHON") or sys.executable, "-m", "src.app.preview_worker", action],
                    cwd=ROOT, input=encoded, capture_output=True, encoding="utf-8", timeout=45,
                    env={**os.environ, "CUDA_VISIBLE_DEVICES": "", "PYTHONIOENCODING": "utf-8",
                         "YOLO_AUTOINSTALL": "false", "YOLO_CONFIG_DIR": settings},
                )
            if result.returncode:
                if result.returncode == 2 and result.stdout:
                    from .web import safe_text

                    raise HTTPException(422, safe_text(json.loads(result.stdout)["error"])[:1200])
                raise HTTPException(503, "Runtime ML untuk preview tidak siap. Periksa konfigurasi server.")
            return json.loads(result.stdout)
        except subprocess.TimeoutExpired:
            raise HTTPException(504, "Preview melewati batas waktu. Kurangi ukuran gambar atau coba kembali.") from None
        except (OSError, ValueError, KeyError):
            raise HTTPException(503, "Runtime ML untuk preview tidak siap. Periksa konfigurasi server.") from None
        finally:
            slots.release()

    @app.get(f"{API}/datasets/{{name}}/samples")
    def samples(name: str, q: str = Query("", max_length=100), offset: int = Query(0, ge=0),
                limit: int = Query(250, ge=1, le=250)):
        path = dataset_yaml(root, name)
        images = [
            item.relative_to(path.parent).as_posix()
            for item in train_images(path).rglob("*")
            if item.suffix.lower() in IMAGE_TYPES and q.casefold() in item.name.casefold()
            and safe_entry(item) and item.is_file()
        ]
        images.sort()
        return {"items": [{"id": item, "name": Path(item).name} for item in images[offset:offset + limit]],
                "total": len(images), "offset": offset}

    @app.get(f"{API}/presets")
    def presets():
        config = augmentation.resolve({"mode": "preset", "name": "traffic-counting-v1"})
        return {"items": [
            {"name": path.stem, "config": augmentation.resolve({"mode": "preset", "name": path.stem})}
            for path in sorted(augmentation.preset_directory().glob("*.yaml"))
            if re.fullmatch(PRESET_NAME, path.stem) and safe_entry(path)
        ], "defaults": config, "native": NATIVE}

    @app.post(f"{API}/presets", status_code=201)
    def save_preset(request: PresetRequest):
        worker("validate", request.config)
        try:
            augmentation.save_preset(request.name, request.config)
        except FileExistsError:
            raise HTTPException(409, "Nama preset sudah dipakai.") from None
        return request.model_dump()

    @app.post(f"{API}/previews")
    def preview(request: PreviewRequest):
        path = dataset_yaml(root, request.dataset_id)
        client_sample(path, request.sample)
        if request.epoch >= request.epochs:
            raise HTTPException(422, "Epoch preview harus lebih kecil dari total epoch.")
        payload = request.model_dump(exclude={"dataset_id", "revision"}, exclude_none=True)
        selection = payload["selection"]
        if selection["mode"] == "preset":
            name = selection.get("name")
            if not name or not safe_entry(augmentation.preset_directory() / f"{name}.yaml"):
                raise HTTPException(404, "Preset tidak ditemukan.")
        if selection["mode"] == "custom" and "config" not in selection:
            raise HTTPException(422, "Konfigurasi resep kustom diperlukan.")
        result = worker("render", {**payload, "data_yaml": str(path)})
        return {**result, "revision": request.revision}


