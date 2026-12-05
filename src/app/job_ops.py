"""Persistent web requests executed in the runner's Python environment."""

import json
import os
import re
import sqlite3
import sys
import time
from contextlib import contextmanager
from pathlib import Path

import yaml

from . import projects, runner
from .dataset import load_dataset


def regular(path):
    return path.resolve(strict=False) == path and path.is_file()


def directory(path):
    return path.resolve(strict=False) == path and path.is_dir()


def operation_directory(output):
    return output / ".web-jobs"


@contextmanager
def connect(output):
    conn = sqlite3.connect(operation_directory(output) / "operations.sqlite3", timeout=15)
    conn.row_factory = sqlite3.Row
    try:
        with conn:
            yield conn
    finally:
        conn.close()


def init(output):
    path = operation_directory(output)
    path.mkdir(parents=True, exist_ok=True)
    if not directory(path):
        raise OSError("Direktori operasi tidak valid.")
    with connect(output) as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS operations (
                id TEXT PRIMARY KEY, key TEXT NOT NULL UNIQUE, request TEXT NOT NULL,
                payload TEXT NOT NULL, state TEXT NOT NULL, created REAL NOT NULL,
                pid INTEGER, run TEXT, error TEXT
            )
        """)


def run_actions(run, state):
    try:
        if regular(run / "task.json") and runner.job_kind(run) != "training":
            return {"can_stop": False, "can_resume": False}
        snapshot = run / "experiment.yaml"
        valid = regular(snapshot) and regular(run / "data.yaml")
        checkpoint = regular(run / "weights" / "last.pt")
        if valid and not checkpoint:
            checkpoint = runner.tuning.enabled(yaml.safe_load(snapshot.read_text(encoding="utf-8")))
        return {"can_stop": state == "running", "can_resume": state in {"failed", "interrupted"} and valid and checkpoint}
    except (OSError, ValueError, TypeError, AttributeError, yaml.YAMLError):
        return {"can_stop": False, "can_resume": False}


def checked_tree(path):
    if not directory(path):
        raise ValueError("Folder sumber tidak tersedia.")
    for parent, dirs, files in os.walk(path):
        root = Path(parent)
        if any((root / name).resolve() != root / name for name in (*dirs, *files)):
            raise ValueError("Tautan filesystem tidak diizinkan di sumber job.")


def check_dataset(path):
    if not regular(path):
        raise ValueError("Dataset tidak tersedia.")
    data, _ = load_dataset(path)
    for split in ("train", "val", "test"):
        if split not in data:
            continue
        images = Path(data[split])
        if not images.is_relative_to(path.parent) or "images" not in images.relative_to(path.parent).parts:
            raise ValueError("Split dataset harus berada di folder images di dalam dataset.")
        checked_tree(images)
        parts = list(images.parts)
        parts[len(parts)-1-parts[::-1].index("images")] = "labels"
        labels = Path(*parts)
        if labels.exists() or labels.is_symlink():
            checked_tree(labels)


def training(output, op_id, payload):
    data = Path(payload["dataset"])
    check_dataset(data)
    weights = payload["weights"]
    if Path(weights).is_absolute() and not regular(Path(weights)):
        raise ValueError("Checkpoint tidak tersedia.")
    project = payload["project"]
    stage = payload["stage"]
    stage_path = output / project / stage
    if stage_path.resolve() != stage_path:
        raise ValueError("Folder stage tidak valid.")
    runner.require_idle()
    if payload.get("merge"):
        old = Path(payload["merge"])
        check_dataset(old)
        folder = output / project / "datasets"
        if folder.resolve() != folder:
            raise ValueError("Folder dataset proyek tidak valid.")
        data = projects.merge(old, data, project)
    epochs = payload["epochs"]
    config = {
        "project": project,
        "stage": stage,
        "data": str(data),
        "weights": weights,
        "task": payload["task"],
        "train": {"epochs": epochs, "batch": payload["batch"], "imgsz": payload["imgsz"],
                  "warmup_epochs": min(3, epochs - 1)},
        "allow_background": payload["allow_background"],
        "augmentation": payload["augmentation"],
        "tuning": {"enabled": payload["tuning"]},
    }
    if "seed" in payload:
        config["train"]["seed"] = payload["seed"]
    path = operation_directory(output) / (op_id + ".yaml")
    path.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    try:
        return runner.launch(path, operation=op_id)
    finally:
        path.unlink(missing_ok=True)


def detection(output, op_id, payload):
    source = Path(payload["source"])
    checked_tree(source)
    names = set()
    for item in source.rglob("*"):
        if item.is_file() and item.suffix.lower() in projects.IMAGE_EXTENSIONS and "_plate_" not in item.stem.lower():
            name = item.stem.casefold()
            if name in names:
                raise ValueError("Folder berisi gambar dengan nama dasar yang sama. Ubah nama agar anotasi CVAT tidak tertimpa.")
            names.add(name)
    if not names:
        raise ValueError("Folder tidak berisi gambar untuk Detect.")
    checkpoint = Path(payload["weights"])
    if not regular(checkpoint):
        raise ValueError("Checkpoint tidak tersedia.")
    result = output / payload["project"] / "detections" / payload["output_name"]
    if result.resolve() != result or result.exists():
        raise ValueError("Tujuan Detect tidak tersedia. Pilih nama baru.")
    return runner.launch_tool("detection", payload["project"], str(source), str(result),
                              weights=checkpoint, conf=payload["confidence"], operation=op_id)


def execute_operation(output, op_id):
    if not re.fullmatch(r"[0-9a-f]{32}", op_id):
        raise ValueError("ID operasi tidak valid.")
    with connect(output) as conn:
        claimed = conn.execute("UPDATE operations SET pid=? WHERE id=? AND state='preparing' AND pid IS NULL",
                               (os.getpid(), op_id))
        if claimed.rowcount != 1:
            return
        payload = json.loads(conn.execute("SELECT payload FROM operations WHERE id=?", (op_id,)).fetchone()[0])
    identity = error = None
    try:
        if runner.OUTPUT != output:
            raise ValueError("Output worker tidak sesuai konfigurasi web.")
        if payload["kind"] == "resume":
            run = runner.locate(payload["run"], output)
            if not regular(run / "status.json") or not run_actions(run, runner.status(run)["state"])["can_resume"]:
                raise ValueError("Run tidak lagi memenuhi syarat untuk dilanjutkan.")
            result = runner.launch(None, run, operation=op_id)
        elif payload["kind"] == "training":
            result = training(output, op_id, payload)
        else:
            result = detection(output, op_id, payload)
        identity = result.relative_to(output).as_posix()
    except Exception as exc:
        error = str(exc)[:2500] or type(exc).__name__
    with connect(output) as conn:
        conn.execute("UPDATE operations SET state=?, run=?, error=? WHERE id=?",
                     ("failed" if error else "submitted", identity, error, op_id))


def submitted_run(output, row):
    marker = operation_directory(output) / (row["id"] + ".run.json")
    if not regular(marker):
        return None
    try:
        identity = json.loads(marker.read_text(encoding="utf-8"))
        if not isinstance(identity, str) or "/" not in identity:
            return None
        run = runner.locate(identity, output)
        status = run / "status.json"
        if not regular(status) or status.stat().st_mtime < row["created"]:
            return None
        state = json.loads(status.read_text(encoding="utf-8"))["state"]
        # The runner writes "starting" before sending the new-session command.
        if state == "starting" and sys.platform == "linux" and runner.status(run)["state"] == "interrupted":
            return None
        return identity
    except (OSError, ValueError, TypeError, KeyError):
        return None


def read_operation(output, conn, row):
    if row["state"] != "preparing":
        return row
    worker_alive = time.time() - row["created"] < 30 if row["pid"] is None else True
    if row["pid"] is not None and sys.platform == "linux":
        try:
            command = Path(f'/proc/{row["pid"]}/cmdline').read_bytes().split(b"\0")
            worker_alive = row["id"].encode() in command
        except OSError:
            worker_alive = False
    if not worker_alive:
        identity = submitted_run(output, row)
        conn.execute("UPDATE operations SET state=?, run=?, error=? WHERE id=? AND state='preparing'",
                     ("submitted" if identity else "failed", identity,
                      None if identity else "Worker persiapan berhenti sebelum job dikirim. Cek riwayat sebelum mencoba lagi.",
                      row["id"]))
        return conn.execute("SELECT * FROM operations WHERE id=?", (row["id"],)).fetchone()
    return row


if __name__ == "__main__":
    execute_operation(runner.OUTPUT, sys.argv[1])
