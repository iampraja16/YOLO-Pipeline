"""Local persistent ZIP staging and the tus upload operations used by the web UI."""

import os
import re
import sqlite3
import stat
import tempfile
import time
import unicodedata
import uuid
from contextlib import closing
from pathlib import Path
from zipfile import BadZipFile, ZipFile

from fastapi import FastAPI, HTTPException, Request, Response
from starlette.concurrency import run_in_threadpool
from starlette.requests import ClientDisconnect


BASE = "/api/v1/uploads"
TUS = {"Tus-Resumable": "1.0.0"}
CHUNK_LIMIT = 8 * 1024 * 1024
BUFFER = 1024 * 1024
WINDOWS_RESERVED = re.compile(r"(?i)(?:CON|PRN|AUX|NUL|COM[0-9¹²³]|LPT[0-9¹²³])$")


def _db(store: Path) -> sqlite3.Connection:
    store.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(store / "uploads.sqlite3")
    try:
        connection.execute(
            "CREATE TABLE IF NOT EXISTS uploads ("
            "id TEXT PRIMARY KEY, length INTEGER NOT NULL, offset INTEGER NOT NULL, updated REAL NOT NULL, "
            "discarded INTEGER NOT NULL DEFAULT 0)"
        )
    except BaseException:
        connection.close()
        raise
    return connection


def _state(connection: sqlite3.Connection, upload_id: str) -> tuple[int, int, float]:
    if not re.fullmatch(r"[a-f0-9]{32}", upload_id):
        raise FileNotFoundError
    state = connection.execute(
        "SELECT length, offset, updated FROM uploads WHERE id = ? AND discarded = 0", (upload_id,),
    ).fetchone()
    if state is None:
        raise FileNotFoundError
    return state


def completed_upload(store: Path, upload_id: str) -> Path:
    with closing(_db(store)) as connection:
        length, offset, _ = _state(connection, upload_id)
    path = store / f"{upload_id}.zip"
    if offset != length or path.stat().st_size != length:
        raise ValueError("Unggahan ZIP belum selesai.")
    return path


def _purge(store: Path, connection: sqlite3.Connection, keys: list[str]) -> None:
    # A committed tombstone hides the bytes before unlink. A later call can
    # finish cleanup after an interrupted unlink or metadata commit.
    with connection:
        for key in keys:
            (store / f"{key}.zip").unlink(missing_ok=True)
            connection.execute("DELETE FROM uploads WHERE id = ? AND discarded = 1", (key,))


def discard_completed_upload(store: Path, upload_id: str) -> None:
    """Reclaim a finished archive after its import has been published."""
    if not re.fullmatch(r"[a-f0-9]{32}", upload_id):
        return
    with closing(_db(store)) as connection:
        with connection:
            result = connection.execute(
                "UPDATE uploads SET discarded = 1 WHERE id = ? AND offset = length", (upload_id,),
            )
        if result.rowcount:
            _purge(store, connection, [upload_id])


def _create(store: Path, length: int, expiration_seconds: int) -> str:
    key = uuid.uuid4().hex
    with closing(_db(store)) as connection:
        with connection:
            connection.execute(
                "UPDATE uploads SET discarded = 1 WHERE offset < length AND updated <= ?",
                (time.time() - expiration_seconds,),
            )
        expired = connection.execute("SELECT id FROM uploads WHERE discarded = 1").fetchall()
        _purge(store, connection, [upload_id for (upload_id,) in expired])
        with connection:
            connection.execute(
                "INSERT INTO uploads (id, length, offset, updated) VALUES (?, ?, 0, ?)",
                (key, length, time.time()),
            )
    return key


def _append(store: Path, key: str, expected: int, body, size: int, expiration_seconds: int) -> int:
    with closing(_db(store)) as connection, connection:
        connection.execute("BEGIN IMMEDIATE")
        length, offset, updated = _state(connection, key)
        if offset < length and updated <= time.time() - expiration_seconds:
            raise FileNotFoundError
        if expected != offset:
            raise _error(409, "Offset unggahan berubah. Periksa ulang progres.")
        if size > length - offset:
            raise _error(413, "Data melebihi ukuran ZIP yang didaftarkan.")
        path = store / f"{key}.zip"
        if offset == 0:
            path.touch(exist_ok=True)
        with path.open("r+b") as stream:
            if stream.seek(0, os.SEEK_END) < offset:
                raise OSError("Committed upload data is missing")
            # Roll back bytes from an interrupted append whose offset never committed.
            stream.truncate(offset)
            stream.seek(offset)
            for block in iter(lambda: body.read(BUFFER), b""):
                stream.write(block)
            stream.flush()
            os.fsync(stream.fileno())
        connection.execute("UPDATE uploads SET offset = ?, updated = ? WHERE id = ?", (offset + size, time.time(), key))
        return offset + size


def _error(status: int, detail: str, **headers: str) -> HTTPException:
    return HTTPException(status, detail, headers={**TUS, **headers})


def _version(request: Request) -> None:
    if request.headers.get("Tus-Resumable") != TUS["Tus-Resumable"]:
        raise _error(412, "Versi protokol unggahan tidak didukung.", **{"Tus-Version": "1.0.0"})


def _integer(request: Request, name: str) -> int:
    value = request.headers.get(name, "")
    if not re.fullmatch(r"[0-9]{1,18}", value):
        raise _error(400, f"Header {name} tidak valid.")
    return int(value)


def register_uploads(app: FastAPI, store: Path, max_bytes: int, *, expiration_seconds: int = 86400) -> None:
    @app.options(BASE + "/")
    @app.options(BASE, include_in_schema=False)
    def options():
        return Response(status_code=204, headers={
            **TUS, "Tus-Version": "1.0.0", "Tus-Extension": "creation", "Tus-Max-Size": str(max_bytes),
        })

    @app.post(BASE + "/", status_code=201)
    @app.post(BASE, status_code=201, include_in_schema=False)
    def create_upload(request: Request):
        _version(request)
        length = _integer(request, "Upload-Length")
        if not 0 < length <= max_bytes:
            raise _error(413, "Ukuran ZIP di luar batas server.")
        try:
            key = _create(store, length, expiration_seconds)
        except (OSError, sqlite3.Error) as exc:
            raise _error(503, "Penyimpanan unggahan belum tersedia.") from exc
        return Response(status_code=201, headers={**TUS, "Location": f"{BASE}/{key}"})

    @app.head(BASE + "/{key}")
    def upload_offset(key: str, request: Request):
        _version(request)
        try:
            with closing(_db(store)) as connection:
                length, offset, updated = _state(connection, key)
                if offset < length and updated <= time.time() - expiration_seconds:
                    raise FileNotFoundError
        except FileNotFoundError:
            raise _error(404, "Unggahan tidak ditemukan.") from None
        except (OSError, sqlite3.Error) as exc:
            raise _error(503, "Penyimpanan unggahan belum tersedia.") from exc
        return Response(status_code=200, headers={
            **TUS, "Upload-Length": str(length), "Upload-Offset": str(offset), "Cache-Control": "no-store",
        })

    @app.patch(BASE + "/{key}", status_code=204)
    async def upload_chunk(key: str, request: Request):
        _version(request)
        if request.headers.get("Content-Type") != "application/offset+octet-stream":
            raise _error(415, "Tipe konten potongan unggahan tidak valid.")
        offset = _integer(request, "Upload-Offset")
        size = 0
        try:
            store.mkdir(parents=True, exist_ok=True)
            with tempfile.SpooledTemporaryFile(max_size=BUFFER, dir=store) as body:
                async for block in request.stream():
                    size += len(block)
                    if size > CHUNK_LIMIT:
                        raise _error(413, "Potongan unggahan melebihi 8 MiB.")
                    await run_in_threadpool(body.write, block)
                body.seek(0)
                committed = await run_in_threadpool(_append, store, key, offset, body, size, expiration_seconds)
        except FileNotFoundError:
            raise _error(404, "Unggahan tidak ditemukan.") from None
        except ClientDisconnect:
            raise _error(400, "Koneksi terputus sebelum potongan diterima.") from None
        except (OSError, sqlite3.Error) as exc:
            raise _error(503, "Penyimpanan unggahan belum tersedia.") from exc
        return Response(status_code=204, headers={**TUS, "Upload-Offset": str(committed)})

    @app.delete(BASE + "/{key}", status_code=204)
    def cancel_upload(key: str, request: Request):
        _version(request)
        try:
            with closing(_db(store)) as connection:
                with connection:
                    connection.execute("BEGIN IMMEDIATE")
                    length, offset, _ = _state(connection, key)
                    if offset == length:
                        raise _error(409, "Unggahan selesai dan sudah tersedia untuk impor.")
                    connection.execute("UPDATE uploads SET discarded = 1 WHERE id = ?", (key,))
                _purge(store, connection, [key])
        except FileNotFoundError:
            raise _error(404, "Unggahan tidak ditemukan.") from None
        except (OSError, sqlite3.Error) as exc:
            raise _error(503, "Penyimpanan unggahan belum tersedia.") from exc
        return Response(status_code=204, headers=TUS)


def _archive_parts(name: str) -> list[str]:
    parts = name.removesuffix("/").split("/")
    if any(
        not part or part in (".", "..") or part.endswith((" ", "."))
        or re.search(r'[<>:"\\|?*\x00-\x1f]', part)
        or WINDOWS_RESERVED.fullmatch(part.partition(".")[0])
        for part in parts
    ):
        raise ValueError("ZIP memuat nama atau lokasi file yang tidak didukung.")
    return parts


def extract_zip(archive: Path, target: Path, *, max_bytes: int, max_files: int) -> None:
    """Extract to a new, private staging directory owned by the caller."""
    target.mkdir(parents=True, exist_ok=True)
    if target.resolve() != target.absolute() or any(target.iterdir()):
        raise ValueError("Folder staging ZIP harus kosong dan tidak boleh berupa tautan.")
    paths: dict[str, tuple[str, bool]] = {}
    try:
        with ZipFile(archive) as source:
            entries = source.infolist()
            if len(entries) > max_files or sum(item.file_size for item in entries) > max_bytes:
                raise ValueError("Isi ZIP melebihi batas ukuran atau jumlah entri server.")
            files = []
            entry_paths: set[tuple[str, ...]] = set()
            for entry in entries:
                parts = _archive_parts(entry.orig_filename)
                entry_path = tuple(parts)
                if entry_path in entry_paths:
                    raise ValueError("ZIP memuat entri file duplikat.")
                entry_paths.add(entry_path)
                mode = stat.S_IFMT(entry.external_attr >> 16)
                if mode not in (0, stat.S_IFDIR if entry.is_dir() else stat.S_IFREG):
                    raise ValueError("ZIP memuat tautan atau jenis file yang tidak didukung.")
                if entry.flag_bits & 1:
                    raise ValueError("ZIP terenkripsi tidak didukung.")
                for depth in range(1, len(parts) + 1):
                    relative = "/".join(parts[:depth])
                    folded = unicodedata.normalize("NFC", relative).casefold()
                    is_directory = depth < len(parts) or entry.is_dir()
                    previous = paths.setdefault(folded, (relative, is_directory))
                    if previous != (relative, is_directory):
                        raise ValueError("ZIP memuat nama file yang bertabrakan.")
                if not entry.is_dir():
                    files.append((entry, target.joinpath(*parts)))
            total = 0
            for entry, path in files:
                path.parent.mkdir(parents=True, exist_ok=True)
                with source.open(entry) as reader, path.open("xb") as writer:
                    for block in iter(lambda: reader.read(BUFFER), b""):
                        total += len(block)
                        if total > max_bytes:
                            raise ValueError("Hasil ekstraksi ZIP melebihi batas server.")
                        writer.write(block)
    except FileExistsError as exc:
        raise ValueError("ZIP memuat nama file yang bertabrakan.") from exc
    except (BadZipFile, RuntimeError, NotImplementedError) as exc:
        raise ValueError("ZIP rusak atau metode kompresinya tidak didukung.") from exc
