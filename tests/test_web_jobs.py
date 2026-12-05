"""Run the web job API against the real runner's preparation on disposable data."""
import io
import subprocess
import time
from pathlib import Path
from threading import Event
from importlib.metadata import PackageNotFoundError, version
from types import SimpleNamespace
from zipfile import ZipFile

import pytest
import yaml

pytest.importorskip("fastapi")
pytest.importorskip("httpx")

from fastapi.testclient import TestClient

from src.app import job_ops, runner
from src.app.dataset_import import convert_dataset
from src.app.job_ops import execute_operation
from src.app.web import create_app
from tests.web_fixture import populate, populate_import_sources, populate_preview_dataset, simulate_job_workers


API = "/api/v1"


@pytest.fixture
def jobs(tmp_path):
    output, datasets, sources = (tmp_path / name for name in ("output", "datasets", "sources"))
    populate(output)
    for name, task in (("labeled", "detect"), ("enrichment", "detect"), ("polygons", "segment")):
        populate_preview_dataset(datasets / name, task)
    source = populate_import_sources(sources)
    quit_workers = Event()
    with simulate_job_workers(output, quit_workers):
        with TestClient(create_app(
            output, dataset_root=datasets, import_roots=(sources,), job_dispatch=execute_operation,
        )) as client:
            try:
                yield client, output, source
            finally:
                quit_workers.set()


def submit(client, payload, key):
    response = client.post(API + "/runs", json=payload, headers={"Idempotency-Key": key})
    assert response.status_code == 202, response.text
    return response.json()


def wait_for_state(client, url, state):
    for _ in range(120):
        response = client.get(url)
        assert response.is_success, response.text
        result = response.json()
        if result["state"] == state:
            return result
        if result["state"] == "failed" and state != "failed":
            pytest.fail(str(result))
        time.sleep(0.04)
    pytest.fail(f"{url} did not reach {state}: {result}")


@pytest.mark.parametrize(
    "state,session_exists,expected",
    [(None, False, "failed"), ("starting", False, "failed"),
     ("starting", True, "submitted"), ("completed", False, "submitted")],
)
def test_restart_reconciles_submission_without_redispatch(tmp_path, monkeypatch, state, session_exists, expected):
    output, datasets, sources = (tmp_path / name for name in ("output", "datasets", "sources"))
    populate(output)
    source = populate_import_sources(sources)
    dispatches = []
    key = "fixture-restart-one"

    def app():
        return create_app(output, dataset_root=datasets, import_roots=(sources,),
                          job_dispatch=lambda _output, identifier: dispatches.append(identifier))

    def tmux(command, *, capture_output):
        assert command == ["tmux", "-S", "/run/yolo-tmux/worker.sock", "-N", "has-session", "-t", runner.session_name(run)]
        assert capture_output
        return subprocess.CompletedProcess(command, 0 if session_exists else 1)

    monkeypatch.setattr(job_ops, "sys", SimpleNamespace(platform="linux"))
    monkeypatch.setattr(runner, "sys", SimpleNamespace(platform="linux"))
    monkeypatch.setattr(runner, "OUTPUT", output)
    monkeypatch.setenv("YOLO_WEB_TMUX_SOCKET", "/run/yolo-tmux/worker.sock")
    monkeypatch.setattr(runner.subprocess, "run", tmux)
    with TestClient(app()) as before:
        assert before.get(API + "/health").json()["worker"] == {"mode": "fixture", "status": "not_checked"}
        assets = before.get(API + "/job-assets", params={"project": "traffic"}).json()
        checkpoint = next(item["id"] for item in assets["checkpoints"] if item.get("project") == "traffic")
        asset = next(item["id"] for item in assets["sources"] if item["name"] == source.name)
        payload = {"kind": "detection", "project": "traffic", "source_id": asset,
                   "checkpoint_id": checkpoint, "confidence": 0.37, "output_name": "fixture-restart"}
        pending = submit(before, payload, key)
        assert pending["state"] == "preparing"

    # Persist the partial result left by an interrupted preparation process.
    operation_id = pending["id"]
    with job_ops.connect(output) as conn:
        conn.execute("UPDATE operations SET created=? WHERE id=?", (time.time() - 31, operation_id))
    run = output / "traffic" / "detection_pilot"
    run.mkdir()
    runner.record_operation(run, operation_id)
    if state:
        runner.write(run / "status.json", {"state": state, "run_id": run.name})
        (run / "train.log").write_text("Log pilot.\n", encoding="utf-8")

    with TestClient(app()) as after:
        recovered = after.get(f"{API}/operations/{operation_id}")
        assert recovered.is_success
        result = recovered.json()
        assert result["state"] == expected
        assert submit(after, payload, key) == result
        if expected == "submitted":
            log = after.get(API + result["run_href"] + "/log", params={"tail": True})
            assert log.json()["text"] == "Log pilot.\n"
        else:
            assert result["run_href"] is None and result["error"]
    assert dispatches == [operation_id]


def test_finetune_snapshot_retry_stop_resume_and_detect_download(jobs, tmp_path):
    try:
        pinned_augmentation = version("albumentations") == "1.4.3"
    except PackageNotFoundError:
        pinned_augmentation = False
    if not pinned_augmentation:
        pytest.skip("Custom recipe validation uses the pinned runner dependencies.")
    client, output, source = jobs
    assets = client.get(API + "/job-assets", params={"project": "traffic"}).json()
    project_checkpoint = next(item["id"] for item in assets["checkpoints"] if item.get("project") == "traffic")
    payload = {
        "kind": "training", "project": "traffic", "stage": "finetune", "task": "detect",
        "dataset_id": "labeled", "merge_dataset_id": "enrichment", "checkpoint_id": project_checkpoint,
        "epochs": 5, "batch": 2, "imgsz": 640, "seed": 87, "allow_background": True, "tuning": True,
        "augmentation": {"mode": "custom", "config": {
            "gamma": {"enabled": False, "gamma_limit": [76, 122], "p": 0.33},
        }},
    }
    first = submit(client, payload, "fixture-finetune")
    duplicate = submit(client, payload, "fixture-finetune")
    assert first["id"] == duplicate["id"]
    conflict = client.post(API + "/runs", json={**payload, "epochs": 6},
                           headers={"Idempotency-Key": "fixture-finetune"})
    assert conflict.status_code == 409

    sent = wait_for_state(client, f"{API}/operations/{first['id']}", "submitted")
    endpoint = API + sent["run_href"]
    active = wait_for_state(client, endpoint, "running")
    run = output / active["identity"]
    snapshot = yaml.safe_load((run / "experiment.yaml").read_text(encoding="utf-8"))
    assert snapshot["augmentation_resolved"]["gamma"]["gamma_limit"] == [76, 122]
    assert snapshot["augmentation_resolved"]["gamma"]["p"] == 0.33
    assert snapshot["tuning"]["enabled"] is True
    assert snapshot["train"]["seed"] == 87
    assert Path(snapshot["data"]).is_file()
    assert len(runner.validate(run / "data.yaml", "detect", True)[1]) == 10
    assert len(list((output / "traffic" / "finetune").glob("run_*"))) == 2

    rejected = submit(client, {**payload, "merge_dataset_id": None}, "fixture-competing")
    failed = wait_for_state(client, f"{API}/operations/{rejected['id']}", "failed")
    assert failed["error"]
    assert client.post(endpoint + "/stop").is_success
    wait_for_state(client, endpoint, "interrupted")
    headers = {"Idempotency-Key": "fixture-resume-one"}
    first_resume = client.post(endpoint + "/resume", headers=headers)
    assert first_resume.is_success, first_resume.text
    retried = client.post(endpoint + "/resume", headers=headers)
    assert retried.json()["id"] == first_resume.json()["id"]
    wait_for_state(client, endpoint, "completed")
    assert not (run / "stop").exists()

    asset = next(item["id"] for item in assets["sources"] if item["name"] == source.name)
    detect = submit(client, {
        "kind": "detection", "project": "traffic", "source_id": asset, "checkpoint_id": project_checkpoint,
        "confidence": 0.37, "output_name": "fixture-cvat",
    }, "fixture-detect-one")
    sent = wait_for_state(client, f"{API}/operations/{detect['id']}", "submitted")
    detail = wait_for_state(client, API + sent["run_href"], "completed")
    package = next(item for item in detail["artifacts"] if item["id"] == "cvat")
    downloaded = client.get(package["href"])
    assert downloaded.is_success
    with ZipFile(io.BytesIO(downloaded.content)) as archive:
        files = set(archive.namelist())
        assert any(Path(name).name == "obj.names" for name in files)
        assert any(name.endswith("obj_train_data/0.png") for name in files)
        archive.extractall(tmp_path / "detected")
    prepared = tmp_path / "reformatted"
    convert_dataset(tmp_path / "detected", prepared, format="cvat_yolo", task="detect")
    assert len(runner.validate(prepared / "data.yaml", "detect")[1]) == 2


def test_segment_pretrain_and_tuning_gate(jobs):
    client, output, _ = jobs
    assets = client.get(API + "/job-assets", params={"project": "traffic"}).json()
    starter = next(item["id"] for item in assets["checkpoints"] if item.get("task") == "segment")
    payload = {
        "kind": "training", "project": "traffic", "stage": "pretrain", "task": "segment",
        "dataset_id": "polygons", "checkpoint_id": starter, "epochs": 2, "batch": 2, "imgsz": 640,
        "allow_background": True, "tuning": False, "augmentation": {"mode": "ultralytics"},
    }
    response = client.post(API + "/runs", json={**payload, "tuning": True},
                           headers={"Idempotency-Key": "fixture-invalid-tuning"})
    if response.status_code == 202:
        wait_for_state(client, f"{API}/operations/{response.json()['id']}", "failed")
    else:
        assert response.status_code == 422, response.text
    accepted = submit(client, payload, "fixture-pretrain")
    sent = wait_for_state(client, f"{API}/operations/{accepted['id']}", "submitted")
    detail = wait_for_state(client, API + sent["run_href"], "running")
    snapshot = yaml.safe_load((output / detail["identity"] / "experiment.yaml").read_text(encoding="utf-8"))
    assert snapshot["stage"] == "pretrain" and snapshot["task"] == "segment"
    assert snapshot["augmentation_resolved"] == {}
