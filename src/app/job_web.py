"""Browser endpoints for preparing and controlling runner jobs."""

import hashlib
import json
import os
import re
import subprocess
import sys
import time
import uuid
from pathlib import Path
from threading import Thread
from typing import Annotated, Literal

import yaml
from fastapi import FastAPI, Header, HTTPException
from pydantic import BaseModel, Field

from . import augmentation, job_ops, projects, runner
from .preview_web import Selection
from .web import API, describe, find_run, run_token, safe_text

NAME = r"^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$"
PROJECT = r"^[A-Za-z0-9_-]{1,64}$"
KEY = Annotated[str, Header(alias="Idempotency-Key", pattern=r"^[A-Za-z0-9_-]{16,128}$")]
ASSET = Annotated[str, Field(min_length=1, max_length=128)]


class ProjectInput(BaseModel):
    name: str = Field(pattern=PROJECT)


class TrainingInput(BaseModel):
    kind: Literal["training"]
    project: str = Field(pattern=PROJECT)
    stage: Literal["pretrain", "finetune"]
    task: Literal["detect", "segment"]
    dataset_id: ASSET
    merge_dataset_id: ASSET | None = None
    checkpoint_id: ASSET
    epochs: int = Field(default=100, ge=1, le=10000)
    batch: int = Field(default=16, ge=-1, le=4096)
    imgsz: int = Field(default=640, ge=32, le=4096, multiple_of=32)
    seed: int | None = Field(default=None, ge=0, le=2**32 - 1)
    allow_background: bool = False
    tuning: bool = False
    augmentation: Selection = Selection(mode="ultralytics")


class DetectionInput(BaseModel):
    kind: Literal["detection"]
    project: str = Field(pattern=PROJECT)
    source_id: ASSET
    checkpoint_id: ASSET
    confidence: float = Field(default=0.25, ge=0, le=1)
    output_name: str = Field(pattern=NAME)


RunInput = Annotated[TrainingInput | DetectionInput, Field(discriminator="kind")]


def asset_key(path):
    return hashlib.sha256(os.fsencode(path)).hexdigest()[:24]


def recorded_task(path):
    if not job_ops.regular(path):
        return None
    try:
        task = yaml.safe_load(path.read_text(encoding="utf-8")).get("task")
        return task if task in ("detect", "segment") else None
    except (OSError, ValueError, AttributeError, yaml.YAMLError):
        return None


def asset_folder(root, project):
    if project == "_utilities" or not re.fullmatch(PROJECT, project) or not job_ops.directory(root / project):
        raise HTTPException(404, "Proyek tidak ditemukan.")
    return root / project


def child_dirs(path):
    if job_ops.directory(path):
        return [item for item in sorted(path.iterdir()) if not item.name.startswith(".") and job_ops.directory(item)]
    return []


def catalog(output, datasets, import_roots, project):
    dataset_refs = {}
    source_dirs = {}
    for folder in child_dirs(datasets):
        yaml_path = folder / "data.yaml"
        if re.fullmatch(NAME, folder.name) and job_ops.regular(yaml_path):
            dataset_refs[folder.name] = (yaml_path, {
                "id": folder.name, "name": folder.name, "preview_id": folder.name,
                "task": recorded_task(folder / "import-report.json"),
            })
    for root in import_roots:
        for folder in child_dirs(root):
            if folder.is_relative_to(datasets) or folder.is_relative_to(output):
                continue
            key = asset_key(folder)
            source_dirs[key] = (folder, {"id": key, "name": projects.dataset_name(folder)})
            yaml_path = folder / "data.yaml"
            if job_ops.regular(yaml_path) and not any(path == yaml_path for path, _ in dataset_refs.values()):
                dataset_refs[key] = (yaml_path, {"id": key, "name": projects.dataset_name(folder)})
    checkpoints = {}
    if project:
        folder = asset_folder(output, project)
        for merged in child_dirs(folder / "datasets"):
            yaml_path = merged / "data.yaml"
            if job_ops.regular(yaml_path):
                key = asset_key(merged)
                dataset_refs[key] = (yaml_path, {"id": key, "name": merged.name})
        candidates = [*folder.glob("*/weights/best.pt"), *folder.glob("*/*/weights/best.pt")]
        files = sorted((path for path in candidates if job_ops.regular(path)), key=lambda path: path.stat().st_mtime_ns, reverse=True)
        for path in files:
            key = asset_key(path)
            named_run = path.parent.parent
            checkpoints[key] = (str(path), {
                "id": key, "name": f"{named_run.relative_to(folder).as_posix()} · best.pt",
                "family": "checkpoint", "project": project, "task": recorded_task(named_run / "experiment.yaml"),
            })
    roots = os.getenv("YOLO_WEB_WEIGHTS_ROOTS", "")
    for directory in (Path(item).resolve() for item in roots.split(os.pathsep) if item):
        for path in sorted(directory.glob("*.pt")):
            if job_ops.regular(path):
                key = asset_key(path)
                checkpoints[key] = (str(path), {"id": key, "name": path.name, "family": "checkpoint"})
    for task in ("detect", "segment"):
        for size in "nsmlx":
            model = f"yolo11{size}{'-seg' if task == 'segment' else ''}.pt"
            checkpoints[model] = (model, {"id": model, "name": model, "family": "baseline", "task": task})
    return dataset_refs, checkpoints, source_dirs


def run_actions(run, state):
    return job_ops.run_actions(run, state)


def dispatch_operation(output, identifier, worker_python):
    log = job_ops.operation_directory(output) / (identifier + ".log")
    with log.open("ab") as stream:
        process = subprocess.Popen(
            [worker_python, "-m", "src.app.job_ops", identifier],
            cwd=runner.ROOT, start_new_session=True, stdin=subprocess.DEVNULL,
            stdout=stream, stderr=subprocess.STDOUT,
            env={**os.environ, "YOLO_APP_OUTPUT": str(output), "PYTHONIOENCODING": "utf-8"},
        )
    Thread(target=process.wait, daemon=True).start()


def operation_response(row):
    return {
        "id": row["id"], "state": row["state"],
        "run_href": f"/runs/{run_token(row['run'])}" if row["run"] else None,
        "error": safe_text(row["error"]) if row["error"] else None,
    }


def select(mapping, key, label):
    if key not in mapping:
        raise HTTPException(422, f"{label} tidak tersedia.")
    return mapping[key]


def prepare(output, datasets, import_roots, request):
    project = asset_folder(output, request.project)
    data, checkpoints, sources = catalog(output, datasets, import_roots, request.project)
    weights, metadata = select(checkpoints, request.checkpoint_id, "Checkpoint")
    payload = request.model_dump(exclude_none=True)
    payload["weights"] = weights
    if isinstance(request, DetectionInput):
        if metadata.get("task") == "segment" or metadata["family"] == "baseline":
            raise HTTPException(422, "Detect memerlukan checkpoint deteksi yang tersedia di server.")
        payload["source"] = str(select(sources, request.source_id, "Folder gambar")[0])
        target = project / "detections" / request.output_name
        if target.exists() or target.resolve() != target:
            raise HTTPException(409, "Tujuan Detect sudah dipakai atau tidak tersedia. Pilih nama baru.")
    else:
        if request.batch == 0:
            raise HTTPException(422, "Batch harus positif atau -1 untuk otomatis.")
        if metadata.get("task") not in (None, request.task):
            raise HTTPException(422, "Task checkpoint berbeda dari task training.")
        if request.stage == "finetune" and metadata["family"] == "baseline":
            raise HTTPException(422, "Fine-tuning memerlukan checkpoint hasil training.")
        if request.tuning and (request.stage != "finetune" or request.task != "detect"):
            raise HTTPException(422, "Auto-tune tersedia untuk fine-tuning deteksi.")
        dataset, info = select(data, request.dataset_id, "Dataset")
        if info.get("task") not in (None, request.task):
            raise HTTPException(422, "Task dataset berbeda dari task training.")
        payload["dataset"] = str(dataset)
        if request.merge_dataset_id:
            merged, old = select(data, request.merge_dataset_id, "Dataset tambahan")
            if request.stage != "finetune" or merged == dataset or old.get("task") not in (None, request.task):
                raise HTTPException(422, "Penggabungan memerlukan dua dataset berbeda dengan task yang sama untuk fine-tuning.")
            payload["merge"] = str(merged)
        selection = payload["augmentation"]
        if selection["mode"] == "preset":
            name = selection.get("name")
            if not name or not job_ops.regular(augmentation.preset_directory() / f"{name}.yaml"):
                raise HTTPException(422, "Preset augmentasi tidak tersedia.")
        try:
            resolved = augmentation.resolve(selection)
        except (OSError, ValueError, TypeError, KeyError, yaml.YAMLError) as exc:
            raise HTTPException(422, safe_text(str(exc)) or "Konfigurasi augmentasi tidak valid.") from None
        if selection["mode"] == "preset":
            # Freeze contents at submission while preserving the operator's preset label.
            payload["augmentation"] = {"mode": "custom", "config": resolved, "name": selection["name"]}
    return payload


def register_jobs(app: FastAPI, *, output: Path, datasets: Path, import_roots=(), worker_python=None, dispatch=None):
    output, datasets = output.resolve(), datasets.resolve()
    import_roots = tuple(Path(root).resolve() for root in import_roots)
    enabled = dispatch is not None or sys.platform == "linux"
    if enabled:
        job_ops.init(output)

    def require_worker():
        if not enabled:
            raise HTTPException(503, "Job memerlukan worker Linux. Hubungkan perangkat ke backend server.")

    def enqueue(key, request, get_payload):
        require_worker()
        normalized = json.dumps(request, sort_keys=True, separators=(",", ":"))
        if len(normalized) > 65536:
            raise HTTPException(413, "Konfigurasi job terlalu besar.")
        with job_ops.connect(output) as conn:
            conn.execute("BEGIN IMMEDIATE")
            previous = conn.execute("SELECT * FROM operations WHERE key=?", (key,)).fetchone()
            if previous:
                if previous["request"] != normalized:
                    raise HTTPException(409, "Kunci pengiriman sudah dipakai untuk permintaan berbeda.")
                return operation_response(job_ops.read_operation(output, conn, previous))
            preparing = conn.execute("SELECT * FROM operations WHERE state='preparing'").fetchone()
            if preparing and job_ops.read_operation(output, conn, preparing)["state"] == "preparing":
                raise HTTPException(409, "Job lain sedang dipersiapkan. Coba lagi setelah status diperbarui.")
            payload = get_payload()
            identifier = uuid.uuid4().hex
            conn.execute("INSERT INTO operations (id,key,request,payload,state,created) VALUES (?,?,?,?,?,?)",
                         (identifier, key, normalized, json.dumps(payload), "preparing", time.time()))
        try:
            if dispatch:
                dispatch(output, identifier)
            else:
                dispatch_operation(output, identifier, worker_python or os.getenv("YOLO_WEB_WORKER_PYTHON") or sys.executable)
        except OSError:
            with job_ops.connect(output) as conn:
                conn.execute("UPDATE operations SET state='failed',error=? WHERE id=? AND state='preparing'",
                             ("Worker gagal dimulai. Periksa konfigurasi Python server.", identifier))
        return get_operation(identifier)

    @app.post(f"{API}/projects", status_code=201)
    def create_project(request: ProjectInput):
        try:
            name = projects.create_project(request.name, output=output)
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from None
        except FileExistsError:
            raise HTTPException(409, "Nama proyek sudah dipakai.") from None
        return {"id": name, "name": name}

    @app.get(f"{API}/job-assets")
    def job_assets(project: str = ""):
        data, checkpoints, sources = catalog(output, datasets, import_roots, project)
        return {"enabled": enabled, "datasets": [meta for _, meta in data.values()],
                "checkpoints": [meta for _, meta in checkpoints.values()], "sources": [meta for _, meta in sources.values()]}

    @app.post(f"{API}/runs", status_code=202)
    def start(request: RunInput, key: KEY):
        return enqueue(key, request.model_dump(exclude_none=True), lambda: prepare(output, datasets, import_roots, request))

    @app.get(f"{API}/operations/{{identifier}}")
    def get_operation(identifier: str):
        require_worker()
        with job_ops.connect(output) as conn:
            row = conn.execute("SELECT * FROM operations WHERE id=?", (identifier,)).fetchone()
            if not row:
                raise HTTPException(404, "Operasi tidak ditemukan.")
            return operation_response(job_ops.read_operation(output, conn, row))

    @app.post(f"{API}/runs/{{token}}/stop", status_code=202)
    def stop(token: str):
        require_worker()
        run = find_run(output, token)
        summary, _ = describe(output, run)
        if summary.kind != "training" or summary.state not in {"running", "stopping"}:
            raise HTTPException(409, "Hanya training aktif yang dapat dihentikan setelah checkpoint.")
        marker = run / "stop"
        try:
            with marker.open("x"):
                pass
        except FileExistsError:
            if not job_ops.regular(marker):
                raise HTTPException(409, "Lokasi permintaan stop tidak valid.") from None
        return {"state": "stopping"}

    @app.post(f"{API}/runs/{{token}}/resume", status_code=202)
    def resume(token: str, key: KEY):
        def get_payload():
            run = find_run(output, token)
            summary, _ = describe(output, run)
            if summary.kind != "training" or not run_actions(run, summary.state)["can_resume"]:
                raise HTTPException(409, "Run ini belum dapat dilanjutkan.")
            return {"kind": "resume", "run": summary.identity}

        return enqueue(key, {"kind": "resume", "run": token}, get_payload)

    return enabled
