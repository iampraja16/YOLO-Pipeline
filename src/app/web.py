"""HTTP entry point for the operator workspace."""
import base64
import binascii
import hashlib
import json
import math
import os
import re
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, HTTPException, Query, Request, Response
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel
import yaml

from . import projects, runner
from .cvat_archive import ARCHIVE

API = "/api/v1"
ACTIVE = {"starting", "running", "stopping"}
STATES = ACTIVE | {"completed", "failed", "interrupted"}
ARTIFACTS = {
    "best": "weights/best.pt",
    "last": "weights/last.pt",
    "inference": "weights/best-inference.pt",
    "results": "results.csv",
    "results-plot": "results.png",
    "metrics": "metrics.json",
    "val-metrics": "val_metrics.json",
    "test-metrics": "test_metrics.json",
    "augmentation": "augmentation_effective.yaml",
}
DETECTION_ARTIFACTS = {"cvat": ARCHIVE, "cvat-classes": "obj.names", "cvat-config": "obj.data", "cvat-index": "train.txt"}
LOG_BYTES = 32 * 1024
RUN_PATH = re.compile(r"[A-Za-z0-9_-]+(?:/[A-Za-z0-9_-]+){1,2}")
CURSOR = r"^[0-9a-f]{24}\.[0-9]{1,20}\.[01]$"
ANSI = re.compile(r"\x1b(?:\[[0-?]*[ -/]*[@-~]|\][^\x07\x1b]*(?:\x07|\x1b\\))")
SECRET = re.compile(
    r"(?i)private key|\bauthorization\b|\bbearer\s+|"
    r"(?:api[_ -]?key|access[_ -]?key|token|password|passwd|secret|credential)"
    r"[\w-]*[\s\"']*[:=]|(?:--|-)(?:token|password|api-key|secret)\s|"
    r"://[^\s/]+@|https?://[^\s]+\?|"
    r"\b(?:gh[pousr]_|github_pat_|sk-proj-|hf_|AKIA)[A-Za-z0-9_-]{8,}"
)
ABSOLUTE_PATH = re.compile(r"""(?<![\w/:])(?:[A-Za-z]:[\\/]|\\\\|/)[^\s"'<>|,]+""")


class Project(BaseModel):
    id: str
    name: str


class Run(BaseModel):
    id: str
    href: str
    identity: str
    project: str
    stage: str | None
    name: str
    kind: Literal["training", "detection", "reformat", "unknown"]
    state: str
    updated_at: datetime


class Artifact(BaseModel):
    id: str
    name: str
    href: str
    size_bytes: int


class RunDetail(Run):
    phase: str | None
    error: str | None
    exit_code: int | None
    artifacts: list[Artifact]
    can_stop: bool = False
    can_resume: bool = False
    recipe: dict | None = None
    training: dict | None = None


class RunPage(BaseModel):
    items: list[Run]
    total: int


class LogPage(BaseModel):
    available: bool
    text: str = ""
    next_cursor: str | None = None
    has_more: bool = False
    reset: bool = False


class WorkerHealth(BaseModel):
    mode: Literal['tmux', 'fixture', 'disabled']
    status: Literal['reachable', 'unavailable', 'not_checked']


class VolumeHealth(BaseModel):
    status: Literal['available', 'unavailable']
    free_bytes: int | None


class Health(BaseModel):
    status: Literal['ok', 'degraded']
    worker: WorkerHealth
    storage: dict[str, VolumeHealth]


def safe_text(value: str) -> str:
    value = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", "", ANSI.sub("", value))
    if SECRET.search(value):
        return "[Baris disaring]"
    return ABSOLUTE_PATH.sub("[lokasi server]", value)


def clean_path(path: Path) -> bool:
    """Only serve real entries below the resolved, configured root."""
    try:
        return path.resolve(strict=True) == path
    except (OSError, RuntimeError):
        return False


def file_available(path: Path) -> bool:
    return clean_path(path) and path.is_file()


def run_token(identity: str) -> str:
    return base64.urlsafe_b64encode(identity.encode("ascii")).decode("ascii").rstrip("=")


def find_run(root: Path, token: str) -> Path:
    try:
        if not re.fullmatch(r"[A-Za-z0-9_-]{1,1024}", token):
            raise ValueError
        identity = base64.b64decode(token + "=" * (-len(token) % 4), altchars=b"-_", validate=True).decode("ascii")
        if not RUN_PATH.fullmatch(identity) or run_token(identity) != token:
            raise ValueError
        candidate = root / identity / "status.json"
        if not file_available(candidate):
            raise ValueError
        return runner.locate(identity, root)
    except (binascii.Error, ValueError):
        raise HTTPException(404, "Run tidak ditemukan.") from None


def describe(root: Path, run: Path) -> tuple[Run, dict]:
    identity = run.relative_to(root).as_posix()
    parts = identity.split("/")
    token = run_token(identity)
    updated = (run / "status.json").stat().st_mtime
    try:
        status = runner.status(run)
    except FileNotFoundError:
        if not file_available(run / "status.json"):
            raise
        status = {"error": "Status sesi worker tidak dapat diperiksa."}
    except (ValueError, KeyError, TypeError, AttributeError):
        status = {"error": "Catatan status tidak dapat dibaca."}
    state = status.get("state")
    if not isinstance(state, str) or state not in STATES:
        state = "unknown"
    try:
        task = run / "task.json"
        kind = runner.job_kind(run) if file_available(task) else status.get("kind", "training")
    except (OSError, ValueError, TypeError, KeyError, AttributeError):
        kind = "unknown"
    if kind not in ("training", "detection", "reformat"):
        kind = "unknown"
    if kind == "training" and state == "running" and file_available(run / "stop"):
        state = "stopping"
    return Run(
        id=token, href=f"/runs/{token}", identity=identity, project=parts[0],
        stage=parts[1] if len(parts) == 3 else None, name=parts[-1], kind=kind,
        state=state, updated_at=datetime.fromtimestamp(updated, timezone.utc),
    ), status


def artifact_paths(root: Path, run: Path) -> dict[str, Path]:
    files = {key: run / relative for key, relative in ARTIFACTS.items()}
    task = run / "task.json"
    if len(run.relative_to(root).parts) == 2 and file_available(task):
        try:
            metadata = json.loads(task.read_text(encoding="utf-8"))
            if metadata.get("kind") == "detection":
                folder = Path(metadata["output"])
                if folder.parent == run.parent / "detections" and clean_path(folder):
                    files.update({key: folder / name for key, name in DETECTION_ARTIFACTS.items()})
        except (OSError, ValueError, TypeError, KeyError, AttributeError):
            pass
    return {key: path for key, path in files.items() if file_available(path)}


def read_snapshot(path: Path) -> dict:
    try:
        if file_available(path) and path.stat().st_size <= 1024 * 1024:
            parse = json.loads if path.suffix == ".json" else yaml.safe_load
            value = parse(path.read_text(encoding="utf-8"))
            return value if isinstance(value, dict) else {}
    except (OSError, ValueError, yaml.YAMLError):
        pass
    return {}


def training_summary(run: Path, config: dict, phase: str | None) -> dict | None:
    params = config.get("train")
    params = params if isinstance(params, dict) else {}
    data, weights, task = (config.get(key) for key in ("data", "weights", "task"))
    summary = {
        key: params[key] for key in ("epochs", "batch", "imgsz", "seed")
        if type(params.get(key)) is int
    }
    if config:
        summary.setdefault("epochs", 100)
    if task in ("detect", "segment"):
        summary["task"] = task
    for key, path in (("dataset", data), ("checkpoint", weights)):
        if isinstance(path, str) and not SECRET.search(path):
            parts = [part for part in re.split(r"[/\\]+", path) if part]
            if parts:
                label = parts[-2] if key == "dataset" and len(parts) > 1 and parts[-1].endswith((".yaml", ".yml")) else parts[-1]
                if re.fullmatch(r"[\w. ()-]{1,128}", label):
                    summary[key] = label
    if phase in (None, "training"):
        report = read_snapshot(run / "metrics.json")
        epoch = report.get("epoch")
        if type(epoch) is int and epoch > 0:
            summary["epoch"] = epoch
        metrics = report.get("metrics")
        if isinstance(metrics, dict):
            for label, name in (("map50", "mAP50"), ("map50_95", "mAP50-95")):
                for suffix in ("(B)", "(M)"):
                    value = metrics.get(f"metrics/{name}{suffix}")
                    if type(value) in (float, int) and 0 <= value <= 1:
                        summary[label] = value
                        break
    return summary or None


def recipe_summary(run: Path, config: dict) -> dict | None:
    def metrics(item):
        result = {}
        if isinstance(item, dict):
            for key in ("lr0", "map50_95"):
                value = item.get(key)
                if type(value) in (int, float) and math.isfinite(value):
                    result[key] = value
            if isinstance(item.get("remove_motion_blur"), bool):
                result["remove_motion_blur"] = item["remove_motion_blur"]
        return result

    if not config:
        return None
    selection = config.get("augmentation")
    selection = selection if isinstance(selection, dict) else {}
    mode = selection.get("mode", "ultralytics")
    name = selection.get("name")
    tuning = config.get("tuning")
    report = read_snapshot(run / "summary.yaml")
    trials = report.get("trials")
    return {
        "mode": mode if mode in ("ultralytics", "preset", "custom") else "unknown",
        "name": name if isinstance(name, str) and re.fullmatch(r"[A-Za-z0-9_-]{1,64}", name) else None,
        "auto_tune": isinstance(tuning, dict) and tuning.get("enabled") is True,
        "trials": [{"name": key, **metrics(value), "rejected": isinstance(value, dict) and bool(value.get("rejected"))}
                   for key, value in trials.items() if isinstance(key, str) and re.fullmatch(r"lr_[1-3]|without_blur", key)]
                  if isinstance(trials, dict) else [],
        "selected": metrics(report.get("selected")) or None,
    }


def log_page(path: Path, cursor: str | None, terminal: bool, tail: bool = False) -> LogPage:
    if not file_available(path):
        return LogPage(available=False, reset=cursor is not None)
    with path.open("rb") as stream:
        stat = os.fstat(stream.fileno())

        def fingerprint(offset: int) -> str:
            start = max(0, offset - 64)
            stream.seek(start)
            anchor = stream.read(offset - start)
            identity = f"{stat.st_dev}:{stat.st_ino}:{path}:".encode()
            return hashlib.sha256(identity + anchor).hexdigest()[:24]

        offset = 0
        skip_line = reset = False
        if cursor:
            previous, value, skipped = cursor.split(".")
            offset = int(value)
            reset = offset > stat.st_size or previous != fingerprint(offset)
            if reset:
                offset = 0
            else:
                skip_line = skipped == "1"
        elif tail and stat.st_size > LOG_BYTES:
            offset = stat.st_size - LOG_BYTES
            stream.seek(offset - 1)
            skip_line = stream.read(1) not in (b"\r", b"\n")

        stream.seek(offset)
        block = stream.read(min(LOG_BYTES, stat.st_size - offset))
        if offset and block.startswith(b"\n"):
            stream.seek(offset - 1)
            if stream.read(1) == b"\r":
                offset += 1
                block = block[1:]
        at_end = offset + len(block) >= stat.st_size
        last_break = max(block.rfind(b"\n"), block.rfind(b"\r"))
        consumed = len(block) if at_end and terminal else last_break + 1
        output = []
        if consumed:
            lines = re.split(rb"\r\n|[\r\n]", block[:consumed])
            if lines[-1] == b"":
                lines.pop()
            for line in lines[1:] if skip_line else lines:
                output.append(safe_text(line.decode("utf-8", errors="replace")) + "\n")
            skip_line = False
        elif len(block) == LOG_BYTES:
            consumed = len(block)
            if not skip_line:
                output.append("[Baris log terlalu panjang]\n")
            skip_line = True

        offset += consumed
        return LogPage(
            available=True, text="".join(output), reset=reset,
            next_cursor=f"{fingerprint(offset)}.{offset}.{int(skip_line)}",
            has_more=offset < stat.st_size and not at_end,
        )


def create_app(
    output: Path | None = None, *, dataset_root: Path | None = None, import_roots: tuple[Path, ...] = (),
    job_dispatch=None,
) -> FastAPI:
    root = (output if output is not None else Path(os.getenv("YOLO_WEB_OUTPUT") or runner.OUTPUT)).resolve()
    configured_root = os.getenv("YOLO_WEB_DATASETS")
    datasets = dataset_root if dataset_root is not None else Path(configured_root) if configured_root else None
    volumes = {"output": root}
    if datasets is not None:
        volumes["datasets"] = datasets
    app = FastAPI(title="YOLO Pipeline", version="1.0")

    @app.middleware("http")
    async def response_headers(request: Request, call_next):
        response = await call_next(request)
        response.headers["Cache-Control"] = "no-store"
        response.headers["X-Content-Type-Options"] = "nosniff"
        return response

    @app.exception_handler(OSError)
    async def storage_error(_request: Request, _error: OSError):
        return JSONResponse(status_code=503, content={"detail": "Penyimpanan atau status worker tidak dapat diakses."})

    @app.get(f"{API}/health", responses={503: {"model": Health}})
    def health(response: Response) -> Health:
        if datasets is None or (job_dispatch is None and sys.platform != "linux"):
            worker = WorkerHealth(mode="disabled", status="not_checked")
        elif job_dispatch is not None:
            worker = WorkerHealth(mode="fixture", status="not_checked")
        else:
            worker = WorkerHealth(mode="tmux", status="reachable" if runner.tmux_reachable() else "unavailable")

        storage = {}
        for name, path in volumes.items():
            try:
                storage[name] = VolumeHealth(status="available", free_bytes=shutil.disk_usage(path).free)
            except OSError:
                storage[name] = VolumeHealth(status="unavailable", free_bytes=None)

        failed = worker.status == "unavailable" or any(volume.status == "unavailable" for volume in storage.values())
        if failed:
            response.status_code = 503
        return Health(status="degraded" if failed else "ok", worker=worker, storage=storage)

    @app.get(f"{API}/projects")
    def list_projects() -> list[Project]:
        return [Project(id=name, name=name) for name in projects.projects(root) if clean_path(root / name)]

    @app.get(f"{API}/runs")
    def list_runs(
        project: str | None = Query(default=None, max_length=255),
        state: Literal["starting", "running", "stopping", "completed", "failed", "interrupted", "unknown"] | None = None,
        offset: int = Query(default=0, ge=0),
        limit: int = Query(default=30, ge=1, le=100),
    ) -> RunPage:
        entries = []
        for status in runner.history(root):
            identity = status.parent.relative_to(root).as_posix()
            if project is not None and identity.split("/", 1)[0] != project:
                continue
            if RUN_PATH.fullmatch(identity) and file_available(status):
                entries.append((status.stat().st_mtime_ns, status.parent))
        entries.sort(reverse=True)
        if state is None:
            items = [describe(root, run)[0] for _, run in entries[offset:offset + limit]]
            return RunPage(items=items, total=len(entries))
        matches = [item for _, run in entries if (item := describe(root, run)[0]).state == state]
        return RunPage(items=matches[offset:offset + limit], total=len(matches))

    @app.get(f"{API}/runs/{{token}}")
    def run_detail(token: str) -> RunDetail:
        run = find_run(root, token)
        summary, status = describe(root, run)
        assets = []
        for key, path in artifact_paths(root, run).items():
            assets.append(Artifact(
                id=key, name="Paket CVAT" if key == "cvat" else path.name, href=f"{API}/runs/{token}/artifacts/{key}",
                size_bytes=path.stat().st_size,
            ))
        phase, error, exit_code = (status.get(key) for key in ("phase", "error", "exit_code"))
        config = read_snapshot(run / "experiment.yaml") if summary.kind == "training" else {}
        actions = {}
        if (dataset_root is not None or os.getenv("YOLO_WEB_DATASETS")) and (
            job_dispatch is not None or sys.platform == "linux"
        ):
            from .job_web import run_actions

            actions = run_actions(run, summary.state)
        return RunDetail(
            **summary.model_dump(), artifacts=assets,
            phase=safe_text(phase[:256]) if isinstance(phase, str) else None,
            error="\n".join(map(safe_text, error[:4096].splitlines())) if isinstance(error, str) else None,
            exit_code=exit_code if type(exit_code) is int else None,
            recipe=recipe_summary(run, config),
            training=training_summary(run, config, phase) if summary.kind == "training" else None,
            **actions,
        )

    @app.get(f"{API}/runs/{{token}}/log")
    def run_log(token: str, cursor: str | None = Query(default=None, pattern=CURSOR), tail: bool = False) -> LogPage:
        run = find_run(root, token)
        summary, _ = describe(root, run)
        return log_page(run / "train.log", cursor, summary.state in STATES - ACTIVE, tail)

    @app.get(f"{API}/runs/{{token}}/artifacts/{{asset_id}}", response_class=FileResponse)
    def download(token: str, asset_id: str):
        run = find_run(root, token)
        path = artifact_paths(root, run).get(asset_id)
        if path is None:
            raise HTTPException(404, "Artefak tidak tersedia.")
        return FileResponse(path, filename=path.name, media_type="application/octet-stream")

    if datasets is not None:
        from .import_web import register_imports
        from .job_web import register_jobs
        from .preview_web import register_preview

        sources = import_roots or tuple(
            Path(item).resolve() for item in os.getenv("YOLO_WEB_IMPORT_ROOTS", "").split(os.pathsep) if item
        )
        register_imports(
            app, datasets, sources,
            max_upload=int(os.getenv("YOLO_WEB_MAX_UPLOAD_BYTES", str(2 * 1024**3))),
            max_expanded=int(os.getenv("YOLO_WEB_MAX_EXPANDED_BYTES", str(8 * 1024**3))),
            max_files=int(os.getenv("YOLO_WEB_MAX_ARCHIVE_FILES", "100000")),
        )
        register_preview(app, datasets)
        register_jobs(app, output=root, datasets=datasets, import_roots=sources, dispatch=job_dispatch)
    return app
