"""Exercise dataset import with the real HTTP app and detached worker."""
import errno
import io
import json
import time
from pathlib import Path
from zipfile import ZipFile

from fastapi.testclient import TestClient

from src.app import import_web, projects, runner
from src.app.web import create_app
from tests.web_fixture import populate_import_sources


def get_result(client, job):
    for _ in range(120):
        result = client.get(f"/api/v1/imports/{job['id']}").json()
        if result["state"] != "inspecting":
            return result
        time.sleep(0.1)
    raise AssertionError(f"Worker did not return a result: {result}")


def test_folder_and_resumed_zip_publish_for_trainer(tmp_path):
    sources = tmp_path / "sources"
    source = populate_import_sources(sources)
    datasets = tmp_path / "datasets"
    settings = dict(dataset_root=datasets, import_roots=(sources,))
    client = TestClient(create_app(tmp_path / "output", **settings))
    base = "/api/v1"
    folders = client.get(base + "/imports/sources").json()["items"]
    assert [folder["name"] for folder in folders] == ["CVAT contoh"]
    assert client.post(base + "/imports", json={"source_id": "../../"}).status_code == 404
    folder_response = client.post(base + "/imports", json={"source_id": folders[0]["id"]})
    assert folder_response.status_code == 202
    folder = get_result(client, folder_response.json())
    assert folder["state"] == "ready", folder
    assert folder["report"]["classes"] == ["pelat"]
    assert len(folder["report"]["samples"]) == 2
    sample = client.get(folder["report"]["samples"][0]["href"])
    assert sample.headers["content-type"] == "image/png"
    assert client.get(base + "/datasets").json() == {"items": []}
    folder_url = f"{base}/imports/{folder['id']}/publish"
    assert client.post(folder_url, json={"name": "../outside"}).status_code == 422
    assert client.post(folder_url, json={"name": "folder-data"}).json()["state"] == "published"
    assert client.get(folder["report"]["samples"][0]["href"]).is_success

    archive = io.BytesIO()
    with ZipFile(archive, "w") as output:
        for path in source.rglob("*"):
            if path.is_file():
                output.write(path, "export/" + path.relative_to(source).as_posix())
    data = archive.getvalue()
    protocol = {"Tus-Resumable": "1.0.0"}
    created = client.post(base + "/uploads/", headers={**protocol, "Upload-Length": str(len(data))})
    assert created.status_code == 201
    location = created.headers["Location"]
    upload_id = location.rsplit("/", 1)[-1]
    assert client.post(base + "/imports", json={"upload_id": upload_id}).status_code == 409

    def send_chunk(api, offset, chunk):
        return api.patch(location, headers={
            **protocol, "Upload-Offset": str(offset), "Content-Type": "application/offset+octet-stream",
        }, content=chunk)

    half = len(data) // 2
    assert send_chunk(client, 0, data[:half]).status_code == 204
    resumed = TestClient(create_app(tmp_path / "output", **settings))
    assert int(resumed.head(location, headers=protocol).headers["Upload-Offset"]) == half
    assert send_chunk(resumed, 0, data[:half]).status_code == 409
    assert send_chunk(resumed, half, data[half:]).status_code == 204
    request = {"upload_id": upload_id}
    first = resumed.post(base + "/imports", json=request).json()
    assert resumed.post(base + "/imports", json=request).json()["id"] == first["id"]
    uploaded = get_result(resumed, first)
    assert uploaded["state"] == "ready", uploaded
    url = f"{base}/imports/{uploaded['id']}/publish"
    assert resumed.post(url, json={"name": "folder-data"}).status_code == 409
    assert resumed.post(url, json={"name": "zip-data"}).json()["state"] == "published"
    assert resumed.head(location, headers=protocol).status_code == 404
    assert resumed.post(url, json={"name": "zip-data"}).json()["dataset"]["id"] == "zip-data"
    assert resumed.post(base + "/imports", json=request).json()["id"] == first["id"]
    names = {item["name"] for item in resumed.get(base + "/datasets").json()["items"]}
    assert names == {"folder-data", "zip-data"}

    discovered = {Path(path).parent.name for path, _ in projects.discover_datasets(roots=[datasets])}
    assert names <= discovered
    for name in names:
        config, manifest = runner.validate(datasets / name / "data.yaml", "detect")
        assert len(manifest) == 2 and config["names"] in (["pelat"], {0: "pelat"})
        assert (datasets / name / "import-report.json").is_file()
    assert sorted(path.name for path in (source / "obj_train_data").iterdir()) == ["0.png", "0.txt", "1.png", "1.txt"]


def test_lossy_annotation_cannot_publish(tmp_path):
    source = tmp_path / "sources" / "COCO"
    source.mkdir(parents=True)
    annotation = {
        "images": [{"id": 1, "file_name": "frame.png", "width": 40, "height": 30}],
        "categories": [{"id": 9, "name": "pelat"}],
        "annotations": [{
            "id": 77, "image_id": 1, "category_id": 9,
            "segmentation": [[1, 1, 8, 1, 8, 8], [12, 12, 20, 12, 20, 20]], "iscrowd": 0,
        }],
    }
    from PIL import Image

    Image.new("RGB", (40, 30)).save(source / "frame.png")
    (source / "instances.json").write_text(json.dumps(annotation), encoding="utf-8")
    datasets = tmp_path / "datasets"
    client = TestClient(create_app(tmp_path / "output", dataset_root=datasets, import_roots=(source.parent,)))
    source_id = client.get("/api/v1/imports/sources").json()["items"][0]["id"]
    request = {"source_id": source_id, "format": "coco", "task": "segment"}
    response = client.post("/api/v1/imports", json=request)
    assert response.status_code == 202
    job = get_result(client, response.json())
    assert job["state"] == "failed"
    assert "instances.json" in job["error"] and "77" in job["error"]
    assert client.post(f"/api/v1/imports/{job['id']}/publish", json={"name": "coco"}).status_code == 409
    assert client.get("/api/v1/datasets").json() == {"items": []}
    assert not (datasets / ".web-imports" / job["id"] / "dataset").exists()


def test_disk_full_during_zip_extraction_keeps_upload_retriable(tmp_path, monkeypatch):
    datasets = tmp_path / "datasets"
    source = populate_import_sources(tmp_path / "sources")
    archive = io.BytesIO()
    with ZipFile(archive, "w") as bundle:
        for file in sorted(source.rglob("*")):
            if file.is_file():
                bundle.write(file, file.relative_to(source).as_posix())
    data = archive.getvalue()
    protocol = {"Tus-Resumable": "1.0.0"}
    monkeypatch.setattr(import_web, "start_worker", import_web.inspect_import)
    with TestClient(create_app(tmp_path / "output", dataset_root=datasets)) as client:
        created = client.post("/api/v1/uploads/", headers={**protocol, "Upload-Length": str(len(data))})
        assert created.status_code == 201
        location = created.headers["Location"]
        patched = client.patch(location, headers={
            **protocol, "Upload-Offset": "0", "Content-Type": "application/offset+octet-stream",
        }, content=data)
        assert patched.status_code == 204

        original_open = Path.open
        started: list[Path] = []

        def quota(path, mode="r", *args, **kwargs):
            if mode == "xb" and "extracted" in path.parts:
                if started:
                    assert started[0].stat().st_size > 0
                    raise OSError(errno.ENOSPC, "Fixture disk full", str(path))
                started.append(path)
            return original_open(path, mode, *args, **kwargs)

        request = {"upload_id": location.rsplit("/", 1)[1]}
        with monkeypatch.context() as simulation:
            simulation.setattr(Path, "open", quota)
            response = client.post("/api/v1/imports", json=request)
        assert response.status_code == 202
        failed = get_result(client, response.json())
        assert failed["state"] == "failed" and "Ruang disk habis" in failed["error"]
        assert not started[0].exists()
        assert client.get("/api/v1/datasets").json() == {"items": []}
        assert client.head(location, headers=protocol).headers["Upload-Offset"] == str(len(data))

        retry = client.post("/api/v1/imports", json=request)
        assert retry.status_code == 202
        ready = get_result(client, retry.json())
        assert ready["id"] != failed["id"] and ready["state"] == "ready"
