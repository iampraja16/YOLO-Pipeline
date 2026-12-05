import base64
import os
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")

from fastapi.testclient import TestClient

from src.app import runner
from src.app.web import LOG_BYTES, create_app
from tests.web_fixture import populate


@pytest.fixture
def history(tmp_path):
    root = tmp_path / "output"
    populate(root)
    with TestClient(create_app(root)) as client:
        runs = {row["identity"]: row for row in client.get("/api/v1/runs").json()["items"]}
        yield client, root, runs


def api(run, suffix=""):
    return "/api/v1" + run["href"] + suffix


def test_health_read_only(history):
    client, _, _ = history
    response = client.get("/api/v1/health")
    assert response.status_code == 200
    health = response.json()
    assert health["status"] == "ok"
    assert health["worker"] == {"mode": "disabled", "status": "not_checked"}
    assert set(health["storage"]) == {"output"}
    assert health["storage"]["output"]["free_bytes"] >= 0
    assert response.headers["cache-control"] == "no-store"


def test_health_managed_tmux_and_volume_failures(tmp_path, monkeypatch):
    from src.app import job_web, web

    monkeypatch.setattr(web, "sys", SimpleNamespace(platform="linux"))
    monkeypatch.setattr(job_web, "sys", SimpleNamespace(platform="linux"))
    monkeypatch.setenv("YOLO_WEB_TMUX_SOCKET", "/run/yolo-tmux/worker.sock")
    disks = {"output": 100, "private-datasets": 400}
    tmux_reachable = True

    def disk_usage(path):
        if path.name not in disks:
            raise PermissionError(str(path))
        return SimpleNamespace(free=disks[path.name])

    def tmux(command, *, capture_output, timeout):
        assert command == ["tmux", "-S", "/run/yolo-tmux/worker.sock", "-N", "show-options", "-s", "-v", "exit-empty"]
        assert capture_output and timeout == 2
        if not tmux_reachable:
            raise subprocess.TimeoutExpired(command, timeout)
        return subprocess.CompletedProcess(command, 0, stdout=b"off\n")

    monkeypatch.setattr(web.shutil, "disk_usage", disk_usage)
    monkeypatch.setattr(runner.subprocess, "run", tmux)
    app = create_app(tmp_path / "output", dataset_root=tmp_path / "private-datasets")
    with TestClient(app) as client:
        response = client.get("/api/v1/health")
        assert response.status_code == 200
        assert response.json() == {
            "status": "ok", "worker": {"mode": "tmux", "status": "reachable"},
            "storage": {"output": {"status": "available", "free_bytes": 100},
                        "datasets": {"status": "available", "free_bytes": 400}},
        }
        tmux_reachable = False
        del disks["private-datasets"]
        response = client.get("/api/v1/health")
        assert response.status_code == 503
        assert response.json() == {
            "status": "degraded", "worker": {"mode": "tmux", "status": "unavailable"},
            "storage": {"output": {"status": "available", "free_bytes": 100},
                        "datasets": {"status": "unavailable", "free_bytes": None}},
        }
        assert "private-datasets" not in response.text


def test_history_detail_and_download(history):
    client, _, runs = history
    projects = client.get("/api/v1/projects").json()
    assert {item["id"] for item in projects} == {
        "traffic", "proyek-kosong", "proyek-pemeriksaan-jalur-lama-dengan-nama-panjang",
    }
    scoped = client.get("/api/v1/runs", params={"project": "traffic", "limit": 1})
    assert scoped.json()["total"] == 2 and len(scoped.json()["items"]) == 1
    failed = client.get("/api/v1/runs", params={"project": "traffic", "state": "failed", "limit": 1})
    assert failed.json() == {"total": 1, "items": [runs["traffic/finetune/run_001"]]}
    assert client.get("/api/v1/runs", params={"state": "imaginary"}).status_code == 422
    assert client.get("/api/v1/runs", params={"project": "proyek-kosong"}).json()["items"] == []
    assert len({item["id"] for item in runs.values()}) == 4
    for name, state in (("pretrain", "completed"), ("finetune", "failed")):
        row = runs[f"traffic/{name}/run_001"]
        detail = client.get(api(row)).json()
        assert detail["state"] == state and detail["stage"] == name
        assert detail["exit_code"] == (0 if name == "pretrain" else 1)
        if name == "pretrain":
            download = client.get(detail["artifacts"][0]["href"])
            assert download.content == b"phase-one-test-checkpoint"
            assert download.headers["content-disposition"] == 'attachment; filename="best.pt"'
            assert download.headers["cache-control"] == "no-store"
        else:
            assert detail["error"] == "Checkpoint tidak cocok" and detail["artifacts"] == []
    legacy = next(item for item in runs.values() if item["stage"] is None and item["kind"] == "training")
    assert client.get(api(legacy, "/log")).json()["text"] == "Log run lama\n"
    utility = client.get(api(runs["_utilities/reformat_20261205"])).json()
    assert utility["kind"] == "reformat" and "output" not in utility
    assert client.get(api(utility, "/log")).json()["available"] is False
    assert client.post("/api/v1/runs").status_code == 405


def test_training_summary_only_exposes_display_values(history, monkeypatch):
    client, root, runs = history
    identity = "traffic/pretrain/run_001"
    run = root / identity
    (run / "experiment.yaml").write_text(
        "data: /private/path/pelat-malam/data.yaml\n"
        "weights: 'D:\\private\\checkpoints\\yolo11n.pt'\n"
        "task: detect\ntrain: {batch: 16, epochs: 100, imgsz: 640, seed: 42}\n",
        encoding="utf-8",
    )
    runner.write(run / "metrics.json", {"epoch": 42, "metrics": {
        "metrics/mAP50(B)": 0.942, "metrics/mAP50-95(B)": 0.714, "private": "/server/private",
    }})
    response = client.get(api(runs[identity]))
    assert "private" not in response.text
    assert response.json()["training"] == {
        "task": "detect", "dataset": "pelat-malam", "checkpoint": "yolo11n.pt",
        "epochs": 100, "batch": 16, "imgsz": 640, "seed": 42, "epoch": 42,
        "map50": 0.942, "map50_95": 0.714,
    }
    monkeypatch.setattr(runner, "status", lambda _: {"state": "running", "phase": "tuning"})
    assert "epoch" not in client.get(api(runs[identity])).json()["training"]


def test_log_cursors_append_truncate_and_scrub(history):
    client, root, runs = history
    identity = "traffic/pretrain/run_001"
    endpoint = api(runs[identity], "/log")
    first = client.get(endpoint).json()
    assert first["has_more"]
    assert "Ringkasan" not in first["text"]
    second = client.get(endpoint, params={"cursor": first["next_cursor"]}).json()
    assert not second["has_more"] and "Ringkasan pretrain\n" in second["text"]
    assert (first["text"] + second["text"]).count("Epoch 1:") == 2000
    latest = client.get(endpoint, params={"tail": "true"}).json()
    assert not latest["has_more"] and "Ringkasan pretrain\n" in latest["text"]
    assert "Pretrain selesai" not in latest["text"]

    file = root / identity / "train.log"
    with file.open("ab") as stream:
        stream.write("Évaluasi selesai\nwanDB_API_KEY=fixture-secret\nSumber: /fixture/private/image.jpg\n".encode())
    next_page = client.get(endpoint, params={"cursor": second["next_cursor"]}).json()
    assert next_page["text"] == "Évaluasi selesai\n[Baris disaring]\nSumber: [lokasi server]\n"
    assert not next_page["reset"]

    file.write_bytes(b"Log baru\n" + b"label " + b"x" * LOG_BYTES * 2 + b"\nbaris terakhir")
    replaced = client.get(endpoint, params={"cursor": next_page["next_cursor"]}).json()
    assert replaced["reset"] and replaced["text"] == "Log baru\n"
    text = ""
    while replaced["has_more"]:
        replaced = client.get(endpoint, params={"cursor": replaced["next_cursor"]}).json()
        text += replaced["text"]
    assert text == "[Baris log terlalu panjang]\nbaris terakhir\n"
    assert client.get(endpoint, params={"cursor": "bad"}).status_code == 422


def test_active_status_and_partial_log(history, monkeypatch):
    client, root, runs = history
    identity = "traffic/pretrain/run_001"
    detail_url = api(runs[identity])
    monkeypatch.setattr(runner, "status", lambda _run: {"state": "running", "phase": "training"})
    (root / identity / "stop").touch()
    assert client.get(detail_url).json()["state"] == "stopping"
    log = root / identity / "train.log"
    log.write_bytes(b"token=unpublished")
    partial = client.get(detail_url + "/log").json()
    assert partial["text"] == ""
    with log.open("ab") as stream:
        stream.write(b"-secret\nOK\n")
    result = client.get(detail_url + "/log", params={"cursor": partial["next_cursor"]}).json()
    assert result["text"] == "[Baris disaring]\nOK\n"


def test_rejects_unknown_ids(history):
    client, _, runs = history
    detail_url = api(runs["traffic/pretrain/run_001"])
    forged = base64.urlsafe_b64encode(b"../output/traffic/pretrain/run_001").decode().rstrip("=")
    assert client.get(f"/api/v1/runs/{forged}").status_code == 404
    assert client.get("/api/v1/runs/run_001").status_code == 404
    assert client.get(detail_url + "/artifacts/status.json").status_code == 404


def test_rejects_links_outside_root(history, tmp_path):
    client, root, runs = history
    run = root / "traffic/finetune/run_001"
    detail_url = api(runs["traffic/finetune/run_001"])
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "last.pt").write_bytes(b"private")
    for link in (run / "weights", root / "aliased"):
        if os.name == "nt":
            result = subprocess.run(["cmd.exe", "/d", "/c", "mklink", "/J", str(link), str(outside)], capture_output=True)
            assert result.returncode == 0, result.stderr
        else:
            link.symlink_to(outside, target_is_directory=True)
    (outside / "run_001").mkdir()
    runner.write(outside / "run_001/status.json", {"state": "completed"})
    alias = base64.urlsafe_b64encode(b"aliased/run_001").decode().rstrip("=")
    assert client.get(f"/api/v1/runs/{alias}").status_code == 404
    assert "aliased" not in {entry["id"] for entry in client.get("/api/v1/projects").json()}
    assert client.get(detail_url + "/artifacts/last").status_code == 404


def test_detection_artifacts_are_scoped(history, tmp_path):
    client, root, _ = history
    run = root / "traffic/detection_20261205"
    run.mkdir()
    runner.write(run / "status.json", {"state": "completed"})
    folder = root / "traffic/detections/cvat"
    folder.mkdir(parents=True)
    (folder / "obj.names").write_text("car\n", encoding="utf-8")
    runner.write(run / "task.json", {"kind": "detection", "output": folder})
    page = client.get("/api/v1/runs", params={"project": "traffic"}).json()
    row = next(item for item in page["items"] if item["kind"] == "detection")
    artifact, = client.get(api(row)).json()["artifacts"]
    assert artifact["id"] == "cvat-classes"
    assert client.get(artifact["href"]).text.strip() == "car"
    outside = tmp_path / "private"
    outside.mkdir()
    (outside / "obj.names").write_text("private", encoding="utf-8")
    runner.write(run / "task.json", {"kind": "detection", "output": outside})
    assert client.get(api(row)).json()["artifacts"] == []
    assert client.get(artifact["href"]).status_code == 404


def test_empty_and_bad_status(tmp_path: Path):
    with TestClient(create_app(tmp_path)) as client:
        assert client.get("/api/v1/runs").json() == {"items": [], "total": 0}
        status = tmp_path / "traffic/run_001/status.json"
        status.parent.mkdir(parents=True)
        status.write_text("{", encoding="utf-8")
        entry = client.get("/api/v1/runs").json()["items"][0]
        assert entry["state"] == "unknown"
        assert "tidak dapat dibaca" in client.get(api(entry)).json()["error"]
