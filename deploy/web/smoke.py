"""Run read-only acceptance checks against the deployed YOLO pilot."""

import argparse
from base64 import b64encode
import getpass
from http.client import HTTPException, HTTPSConnection
import json
import re
import ssl
import subprocess
import sys
from urllib.parse import urlsplit
import warnings


class SmokeFailure(Exception):
    pass


def probe(host, port, context, authorization, run_id):
    def get(path, *, anonymous=False):
        connection = HTTPSConnection(host, port, timeout=20, context=context)
        try:
            headers = {} if anonymous else {"Authorization": authorization}
            connection.request("GET", path, headers=headers)
            response = connection.getresponse()
            expected = 401 if anonymous else 200
            if response.status != expected:
                mode = "tanpa autentikasi" if anonymous else "dengan autentikasi"
                raise SmokeFailure(f"{path} {mode} menerima HTTP {response.status}, seharusnya {expected}.")
            if anonymous and not response.getheader("WWW-Authenticate", "").lower().startswith("basic "):
                raise SmokeFailure(f"{path} tidak mengirim tantangan Basic Auth.")
            return response.getheader("Content-Type", ""), b"" if anonymous else response.read(2 * 1024**2)
        finally:
            connection.close()

    def read_json(path):
        content_type, body = get(path)
        if "application/json" not in content_type:
            raise SmokeFailure(f"{path} tidak mengembalikan JSON.")
        try:
            return json.loads(body)
        except ValueError as exc:
            raise SmokeFailure(f"{path} mengembalikan JSON yang tidak valid.") from exc

    deep_link = "/runs/" + (run_id or "pilot-smoke")
    health_path, projects_path = "/api/v1/health", "/api/v1/projects"
    for path in ("/", deep_link, health_path, projects_path):
        get(path, anonymous=True)

    content_type, home = get("/")
    if "text/html" not in content_type or b'id="root"' not in home:
        raise SmokeFailure("Halaman utama tidak mengembalikan HTML aplikasi.")
    link_type, link_html = get(deep_link)
    if "text/html" not in link_type or link_html != home:
        raise SmokeFailure("Tautan langsung run tidak mengembalikan HTML aplikasi.")
    assets = set(re.findall(rb'\b(?:href|src)="(/assets/[\w.-]+\.(?:js|css))"', home))
    if not any(path.endswith(b".js") for path in assets):
        raise SmokeFailure("HTML aplikasi tidak menunjuk ke bundle produksi Vite.")
    for asset in sorted(assets):
        path = asset.decode("ascii")
        get(path, anonymous=True)
        asset_type, body = get(path)
        expected = "javascript" if path.endswith(".js") else "text/css"
        if expected not in asset_type or not body:
            raise SmokeFailure(f"Aset web {path} kosong atau tipe kontennya salah.")
    print("Lulus — TLS, autentikasi, halaman utama, tautan langsung dan aset web.")

    health = read_json(health_path)
    if not isinstance(health, dict) or health.get("status") != "ok" or health.get("worker") != {
        "mode": "tmux", "status": "reachable",
    }:
        raise SmokeFailure("API pilot belum melaporkan worker tmux yang dapat dihubungi.")
    storage = health.get("storage", {})
    for name in ("output", "datasets"):
        volume = storage.get(name, {}) if isinstance(storage, dict) else {}
        free = volume.get("free_bytes") if isinstance(volume, dict) else None
        if type(free) is not int or free <= 0 or volume.get("status") != "available":
            raise SmokeFailure(f"Volume {name} tidak tersedia atau tidak memiliki ruang kosong.")
        print(f"Lulus — volume {name}, {free / 1024**3:.2f} GiB kosong.")
    projects = read_json(projects_path)
    if not isinstance(projects, list):
        raise SmokeFailure("API proyek tidak mengembalikan daftar.")
    print(f"Lulus — worker tmux dapat dihubungi dan API membaca {len(projects)} proyek.")

    if run_id is not None:
        run_path = "/api/v1" + deep_link
        for path, key in ((run_path, "identity"), (run_path + "/log", "available")):
            get(path, anonymous=True)
            data = read_json(path)
            if not isinstance(data, dict) or key not in data:
                raise SmokeFailure(f"Respons {path} tidak memuat {key}.")
        print("Lulus — rincian dan endpoint log run terpilih.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("origin", help="Origin HTTPS pilot, tanpa path.")
    parser.add_argument("--user", required=True, help="Nama pengguna Basic Auth.")
    parser.add_argument("--ca-file", help="CA internal PEM jika belum dipercaya sistem.")
    parser.add_argument("--run-id", help="ID dari URL /runs/<id> untuk memeriksa API detail dan log.")
    parser.add_argument("--ml-python", help="Python ML lokal untuk menguji CUDA. Jalankan sebagai akun worker.")
    args = parser.parse_args()
    try:
        origin = urlsplit(args.origin)
        host, port = origin.hostname, origin.port or 443
    except ValueError:
        parser.error("Origin HTTPS tidak valid.")
    if (origin.scheme != "https" or not host or origin.username is not None or origin.password is not None
            or origin.path not in ("", "/") or origin.query or origin.fragment):
        parser.error("Masukkan origin HTTPS tanpa kredensial, path, query, atau fragment.")
    if not args.user or ":" in args.user:
        parser.error("Nama pengguna Basic Auth harus diisi dan tidak boleh mengandung titik dua.")
    if args.run_id is not None and re.fullmatch(r"[A-Za-z0-9_-]+", args.run_id) is None:
        parser.error("Masukkan ID buram dari URL /runs/<id>.")

    try:
        context = ssl.create_default_context(cafile=args.ca_file)
        with warnings.catch_warnings():
            warnings.simplefilter("error", getpass.GetPassWarning)
            password = getpass.getpass("Kata sandi operator: ")
        token = b64encode(f"{args.user}:{password}".encode("utf-8")).decode("ascii")
        probe(host, port, context, "Basic " + token, args.run_id)
        if args.ml_python:
            subprocess.run([args.ml_python, "-c", (
                "import torch; torch.empty(1, device='cuda'); torch.cuda.synchronize(); "
                "print(f'Lulus — PyTorch {torch.__version__}, CUDA {torch.version.cuda}, {torch.cuda.get_device_name()}')"
            )], check=True, timeout=45)
    except (EOFError, getpass.GetPassWarning):
        print("Gagal — masukkan kata sandi dari terminal interaktif.", file=sys.stderr)
        return 1
    except (SmokeFailure, HTTPException, OSError, subprocess.SubprocessError) as exc:
        print(f"Gagal — {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
