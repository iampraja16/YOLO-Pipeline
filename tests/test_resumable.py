import sqlite3
import stat
from concurrent.futures import ThreadPoolExecutor
from zipfile import ZipFile, ZipInfo

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")

from fastapi import FastAPI
from fastapi.testclient import TestClient

from src.app import resumable


def client_for(store):
    app = FastAPI()
    resumable.register_uploads(app, store, 100)
    return TestClient(app)


def create(client, size):
    response = client.post(
        "/api/v1/uploads/", headers={**resumable.TUS, "Upload-Length": str(size)},
    )
    assert response.status_code == 201
    return response.headers["Location"]


def patch(client, path, offset, chunk):
    return client.patch(path, content=chunk, headers={
        **resumable.TUS, "Upload-Offset": str(offset), "Content-Type": "application/offset+octet-stream",
    })


def test_resume_after_restart_and_reconcile_uncommitted_tail(tmp_path):
    with client_for(tmp_path) as first:
        location = create(first, 6)
        key = location.rsplit("/", 1)[-1]
        assert patch(first, location, 0, b"abc").headers["Upload-Offset"] == "3"
        with pytest.raises(ValueError, match="belum selesai"):
            resumable.completed_upload(tmp_path, key)
    # Simulate a process that wrote data but stopped before committing the offset.
    with (tmp_path / f"{key}.zip").open("ab") as stream:
        stream.write(b"stale")
    with client_for(tmp_path) as restarted:
        head = restarted.head(location, headers=resumable.TUS)
        assert head.headers["Upload-Offset"] == "3"
        assert head.headers["Upload-Length"] == "6"
        assert patch(restarted, location, 0, b"abc").status_code == 409
        assert patch(restarted, location, 3, b"longer").status_code == 413
        assert patch(restarted, location, 3, b"def").headers["Upload-Offset"] == "6"
    assert resumable.completed_upload(tmp_path, key).read_bytes() == b"abcdef"


def test_concurrent_offsets_only_commit_once(tmp_path):
    with client_for(tmp_path) as first, client_for(tmp_path) as second:
        location = create(first, 3)
        with ThreadPoolExecutor(2) as pool:
            a = pool.submit(patch, first, location, 0, b"abc")
            b = pool.submit(patch, second, location, 0, b"abc")
    assert sorted([a.result().status_code, b.result().status_code]) == [204, 409]


def test_disk_failure_keeps_committed_offset(tmp_path, monkeypatch):
    def disk_full(_descriptor):
        raise OSError(28, "test disk exhausted")

    with client_for(tmp_path) as client:
        location = create(client, 4)
        with monkeypatch.context() as local:
            local.setattr(resumable.os, "fsync", disk_full)
            assert patch(client, location, 0, b"abcd").status_code == 503
        assert client.head(location, headers=resumable.TUS).headers["Upload-Offset"] == "0"
        assert patch(client, location, 0, b"efgh").status_code == 204
    assert resumable.completed_upload(tmp_path, location.rsplit("/", 1)[-1]).read_bytes() == b"efgh"


def test_cancel_and_expire_partial_uploads(tmp_path):
    with client_for(tmp_path) as client:
        old = create(client, 5)
        key = old.rsplit("/", 1)[-1]
        assert patch(client, old, 0, b"a").status_code == 204
        with sqlite3.connect(tmp_path / "uploads.sqlite3") as db:
            db.execute("UPDATE uploads SET updated = 0 WHERE id = ?", (key,))
        assert client.head(old, headers=resumable.TUS).status_code == 404
        current = create(client, 5)  # Starting another upload purges expired content.
        assert not (tmp_path / f"{key}.zip").exists()
        assert client.delete(current, headers=resumable.TUS).status_code == 204
        assert client.head(current, headers=resumable.TUS).status_code == 404


def test_reclaim_completed_archive_after_publish(tmp_path, monkeypatch):
    with client_for(tmp_path) as client:
        location = create(client, 3)
        key = location.rsplit("/", 1)[-1]
        resumable.discard_completed_upload(tmp_path, key)
        assert patch(client, location, 0, b"abc").status_code == 204
        archive = resumable.completed_upload(tmp_path, key)
        assert archive.exists()

        def fail_unlink(*args, **kwargs):
            raise OSError("test unlink interrupted")

        with monkeypatch.context() as local:
            local.setattr(type(archive), "unlink", fail_unlink)
            with pytest.raises(OSError, match="unlink interrupted"):
                resumable.discard_completed_upload(tmp_path, key)
        assert client.head(location, headers=resumable.TUS).status_code == 404
        resumable.discard_completed_upload(tmp_path, key)
        resumable.discard_completed_upload(tmp_path, key)
        assert not archive.exists()
    with sqlite3.connect(tmp_path / "uploads.sqlite3") as db:
        assert db.execute("SELECT count(*) FROM uploads").fetchone() == (0,)


@pytest.mark.parametrize("names", [
    ("../escape.txt",),
    ("folder\\escape.txt",),
    ("folder/a.txt", "Folder/b.txt"),
    ("folder/aux.txt",),
    ("folder/a", "folder/a/b"),
])
def test_zip_extract_rejects_unsafe_paths(tmp_path, names):
    archive = tmp_path / "archive.zip"
    with ZipFile(archive, "w") as output:
        for name in names:
            output.writestr(name, "x")
    if "\\" in names[0]:
        # Windows zipfile normalizes backslashes when writing an entry.
        original = names[0].encode()
        archive.write_bytes(archive.read_bytes().replace(original.replace(b"\\", b"/"), original))
    dest = tmp_path / "staging"
    with pytest.raises(ValueError, match="ZIP"):
        resumable.extract_zip(archive, dest, max_bytes=100, max_files=5)
    assert not any(dest.iterdir())
    assert not (tmp_path / "escape.txt").exists()


def test_zip_extract_checks_links_and_limits(tmp_path):
    archive = tmp_path / "archive.zip"
    with ZipFile(archive, "w") as output:
        output.writestr("images/frame.jpg", b"frame")
    dest = tmp_path / "staging"
    with pytest.raises(ValueError, match="melebihi batas"):
        resumable.extract_zip(archive, dest, max_bytes=4, max_files=1)
    resumable.extract_zip(archive, dest, max_bytes=5, max_files=1)
    assert (dest / "images" / "frame.jpg").read_bytes() == b"frame"

    with ZipFile(archive, "w") as output:
        link = ZipInfo("frame.jpg")
        link.create_system = 3
        link.external_attr = (stat.S_IFLNK | 0o777) << 16
        output.writestr(link, "untrusted.jpg")
    with pytest.raises(ValueError, match="tautan"):
        resumable.extract_zip(archive, tmp_path / "second", max_bytes=100, max_files=5)
