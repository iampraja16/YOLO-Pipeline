"""Persistent import operations for the web application."""

import json
import os
import re
import sqlite3
import subprocess
import sys
import time
import uuid
from contextlib import contextmanager
from pathlib import Path
from threading import Thread
from typing import Literal

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from .resumable import completed_upload, discard_completed_upload, extract_zip, register_uploads


API = "/api/v1"
NAME = r"^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$"
IMAGE_TYPES = {".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".png": "image/png", ".bmp": "image/bmp"}


class ImportRequest(BaseModel):
    source_id: str | None = None
    upload_id: str | None = None
    format: Literal["auto", "cvat_yolo", "ultralytics_yolo", "coco"] = "auto"
    task: Literal["detect", "segment"] = "detect"
    allow_background: bool = False
    seed: int = Field(default=42, ge=0, le=2**32 - 1)


class PublishRequest(BaseModel):
    name: str = Field(pattern=NAME)


@contextmanager
def database(state: Path):
    connection = sqlite3.connect(state / "imports.sqlite3", timeout=15)
    connection.row_factory = sqlite3.Row
    try:
        with connection:
            yield connection
    finally:
        connection.close()


def fetch(connection, job_id):
    entry = connection.execute("SELECT * FROM imports WHERE id = ?", (job_id,)).fetchone()
    if entry is None:
        raise HTTPException(404, "Impor tidak ditemukan.")
    return entry


def safe_entry(path: Path) -> bool:
    try:
        return path.resolve(strict=True) == path
    except (OSError, RuntimeError):
        return False


def render(entry):
    report = json.loads(entry["report"]) if entry["report"] else None
    if report:
        for index, sample in enumerate(report["samples"]):
            sample["href"] = f'{API}/imports/{entry["id"]}/samples/{index}'
    return {
        "id": entry["id"],
        "state": "ready" if entry["state"] == "publishing" else entry["state"],
        "error": entry["error"],
        "report": report,
        "dataset": {"id": entry["name"], "name": entry["name"]} if entry["state"] == "published" else None,
    }


def inspect_import(state: Path, job_id: str, max_bytes: int, max_files: int):
    import shutil

    from .dataset_import import convert_dataset

    job = state / job_id
    staging = job / "dataset"
    extracted = job / "extracted"
    with database(state) as connection:
        entry = fetch(connection, job_id)
        if entry["state"] != "inspecting":
            return
        connection.execute("UPDATE imports SET pid=? WHERE id=?", (os.getpid(), job_id))
    options = json.loads(entry["options"])
    archive = options.pop("upload_id")
    options.pop("source_id")
    error = report = None
    try:
        source = Path(entry["source"]) if entry["source"] else extracted
        if archive:
            extract_zip(completed_upload(state / "uploads", archive), extracted, max_bytes=max_bytes, max_files=max_files)
        elif not safe_entry(source):
            raise ValueError("Folder sumber sudah dipindah atau tidak tersedia.")
        report = convert_dataset(source, staging, **options)
        report["source_kind"] = "zip" if archive else "server"
        if not archive:
            report["source_name"] = source.name
        (staging / "import-report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        (staging / ".import-id").write_text(job_id, encoding="ascii")
    except ValueError as exc:
        # Paths in conversion diagnostics are relative to the source.
        error = str(exc).strip()[:4096] or "Dataset tidak valid."
    except OSError as exc:
        error = "Ruang disk habis saat menyiapkan dataset." if exc.errno == 28 else "Berkas impor tidak dapat dibaca atau ditulis."
    except Exception:
        error = "Inspeksi dataset gagal. Hubungi pengelola server."
        raise
    finally:
        shutil.rmtree(extracted, ignore_errors=True)
        if error:
            shutil.rmtree(staging, ignore_errors=True)
        with database(state) as connection:
            connection.execute(
                "UPDATE imports SET state=?, error=?, report=? WHERE id=?",
                ("failed" if error else "ready", error, json.dumps(report) if report else None, job_id),
            )


def start_worker(state, job_id, max_expanded, max_files):
    detach = (
        {"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.DETACHED_PROCESS}
        if os.name == "nt" else {"start_new_session": True}
    )
    with (state / job_id / "worker.log").open("ab") as log:
        process = subprocess.Popen(
            [sys.executable, "-m", "src.app.import_web", str(state), job_id, str(max_expanded), str(max_files)],
            stdin=subprocess.DEVNULL, stdout=log, stderr=log, **detach,
        )
    Thread(target=process.wait, daemon=True).start()


def reconcile(connection, entry):
    if entry["state"] == "inspecting":
        try:
            if entry["pid"] is None:
                if time.time() - entry["created"] > 60:
                    raise ProcessLookupError
            elif os.name == "nt":
                import ctypes
                handle = ctypes.windll.kernel32.OpenProcess(0x1000, False, entry["pid"])
                if not handle:
                    raise ProcessLookupError
                ctypes.windll.kernel32.CloseHandle(handle)
            else:
                os.kill(entry["pid"], 0)
        except ProcessLookupError:
            connection.execute(
                "UPDATE imports SET state='failed', error=? WHERE id=? AND state='inspecting'",
                ("Worker inspeksi berhenti. Mulai ulang inspeksi.", entry["id"]),
            )
            return fetch(connection, entry["id"])
        except PermissionError:
            pass
    return entry


def register_imports(app: FastAPI, root: Path, sources: tuple[Path, ...], *, max_upload: int, max_expanded: int, max_files: int):
    root = root.resolve()
    root.mkdir(parents=True, exist_ok=True)
    state = root / ".web-imports"
    state.mkdir(exist_ok=True)
    if not safe_entry(state):
        raise ValueError("Import state must be inside the dataset root")

    with database(state) as connection:
        connection.execute("""CREATE TABLE IF NOT EXISTS imports (
            id TEXT PRIMARY KEY, source TEXT, upload TEXT, options TEXT NOT NULL,
            state TEXT NOT NULL, created REAL NOT NULL, pid INTEGER, report TEXT, error TEXT, name TEXT COLLATE NOCASE UNIQUE
        )""")
    register_uploads(app, state / "uploads", max_upload)

    def source_entries():
        # Only immediate child folders of explicitly configured source roots are offered.
        from hashlib import sha256

        found = {}
        for base in sources:
            if not safe_entry(base) or not base.is_dir():
                continue
            for path in sorted(base.iterdir()):
                if (path.name.startswith(".") or not safe_entry(path) or not path.is_dir()
                        or path.is_relative_to(root) or root.is_relative_to(path)):
                    continue
                found[sha256(os.fsencode(path)).hexdigest()[:24]] = path
        return found

    @app.get(f"{API}/imports/sources")
    def import_sources():
        return {"items": [{"id": key, "name": path.name} for key, path in source_entries().items()]}

    @app.get(f"{API}/datasets")
    def published_datasets():
        items = []
        for path in sorted(root.iterdir()):
            if not re.fullmatch(NAME, path.name) or not safe_entry(path / "data.yaml") or not (path / "data.yaml").is_file():
                continue
            item = {"id": path.name, "name": path.name}
            report = path / "import-report.json"
            if safe_entry(report) and report.is_file():
                try:
                    task = json.loads(report.read_text(encoding="utf-8")).get("task")
                    if task in ("detect", "segment"):
                        item["task"] = task
                except (ValueError, OSError, AttributeError):
                    pass
            items.append(item)
        return {"items": items}

    @app.get(f"{API}/imports")
    def list_imports():
        with database(state) as connection:
            entries = connection.execute("SELECT * FROM imports ORDER BY rowid DESC LIMIT 50").fetchall()
            return {"items": [render(reconcile(connection, entry)) for entry in entries]}

    @app.get(f"{API}/imports/{{job_id}}")
    def import_detail(job_id: str):
        with database(state) as connection:
            return render(reconcile(connection, fetch(connection, job_id)))

    @app.post(f"{API}/imports", status_code=202)
    def create_import(request: ImportRequest):
        if bool(request.source_id) == bool(request.upload_id):
            raise HTTPException(422, "Pilih tepat satu folder atau ZIP.")
        source = source_entries().get(request.source_id) if request.source_id else None
        if request.source_id and source is None:
            raise HTTPException(404, "Folder sumber tidak ditemukan.")
        options = request.model_dump_json()
        with database(state) as connection:
            connection.execute("BEGIN IMMEDIATE")
            if request.upload_id:
                previous = connection.execute(
                    "SELECT * FROM imports WHERE upload=? AND state!='failed' ORDER BY rowid DESC LIMIT 1",
                    (request.upload_id,),
                ).fetchone()
            else:
                previous = connection.execute(
                    "SELECT * FROM imports WHERE options=? AND state IN ('inspecting','ready') ORDER BY rowid DESC LIMIT 1",
                    (options,),
                ).fetchone()
            if previous:
                previous = reconcile(connection, previous)
                if previous["state"] != "failed":
                    if previous["options"] != options and previous["state"] != "published":
                        raise HTTPException(409, "ZIP sudah memiliki inspeksi. Buka hasilnya dari riwayat impor.")
                    return render(previous)
            if request.upload_id:
                try:
                    completed_upload(state / "uploads", request.upload_id)
                except (ValueError, OSError):
                    raise HTTPException(409, "Unggahan belum selesai atau tidak ditemukan.") from None
            job_id = uuid.uuid4().hex
            (state / job_id).mkdir()
            connection.execute(
                "INSERT INTO imports (id, source, upload, options, state, created) VALUES (?, ?, ?, ?, 'inspecting', ?)",
                (job_id, str(source) if source else None, request.upload_id, options, time.time()),
            )
        try:
            start_worker(state, job_id, max_expanded, max_files)
        except OSError:
            with database(state) as connection:
                connection.execute(
                    "UPDATE imports SET state='failed', error=? WHERE id=?",
                    ("Worker impor tidak dapat dijalankan.", job_id),
                )
        with database(state) as connection:
            return render(fetch(connection, job_id))

    @app.post(f"{API}/imports/{{job_id}}/publish")
    def publish(job_id: str, request: PublishRequest):
        with database(state) as connection:
            connection.execute("BEGIN IMMEDIATE")
            entry = fetch(connection, job_id)
            if entry["state"] == "ready":
                if any(path.name.casefold() == request.name.casefold() for path in root.iterdir()):
                    raise HTTPException(409, "Nama tujuan sudah digunakan.")
                try:
                    connection.execute("UPDATE imports SET state='publishing', name=? WHERE id=?", (request.name, job_id))
                except sqlite3.IntegrityError:
                    raise HTTPException(409, "Nama tujuan sudah digunakan.") from None
            elif entry["state"] != "published" and (entry["state"] != "publishing" or entry["name"] != request.name):
                raise HTTPException(409, "Impor belum siap atau sedang dipublikasikan dengan nama lain.")

        with database(state) as connection:
            connection.execute("BEGIN IMMEDIATE")
            entry = fetch(connection, job_id)
            if entry["state"] != "published":
                target = root / entry["name"]
                staged = state / job_id / "dataset"
                marker = target / ".import-id"
                try:
                    if not (safe_entry(marker) and marker.read_text(encoding="ascii") == job_id):
                        if target.exists() or target.is_symlink():
                            raise FileExistsError
                        staged.rename(target)
                except OSError as exc:
                    connection.execute("UPDATE imports SET state='ready', name=NULL WHERE id=?", (job_id,))
                    connection.commit()
                    code = 409 if isinstance(exc, FileExistsError) else 503
                    raise HTTPException(code, "Dataset belum terbit. Periksa nama tujuan dan ruang penyimpanan.") from None
                connection.execute("UPDATE imports SET state='published' WHERE id=?", (job_id,))
                entry = fetch(connection, job_id)
        if entry["upload"]:
            try:
                discard_completed_upload(state / "uploads", entry["upload"])
            except (OSError, sqlite3.Error):
                # A retry can reclaim the upload after publication has already succeeded.
                pass
        return render(entry)

    @app.get(f"{API}/imports/{{job_id}}/samples/{{index}}")
    def sample(job_id: str, index: int):
        with database(state) as connection:
            entry = fetch(connection, job_id)
        samples = json.loads(entry["report"])["samples"] if entry["report"] else []
        if not 0 <= index < len(samples):
            raise HTTPException(404, "Sampel tidak tersedia.")
        folder = root / entry["name"] if entry["state"] == "published" else state / job_id / "dataset"
        path = folder / samples[index]["image"]
        if not path.is_relative_to(folder) or not safe_entry(path) or path.suffix.lower() not in IMAGE_TYPES:
            raise HTTPException(404, "Sampel tidak tersedia.")
        return FileResponse(path, media_type=IMAGE_TYPES[path.suffix.lower()], headers={"X-Content-Type-Options": "nosniff"})


if __name__ == "__main__":
    inspect_import(Path(sys.argv[1]), sys.argv[2], int(sys.argv[3]), int(sys.argv[4]))
