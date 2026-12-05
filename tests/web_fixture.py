"""Start an isolated web demo or populate test-owned datasets and run output."""
import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event, Thread
from types import SimpleNamespace
from unittest.mock import patch

from src.app import runner


def populate(root: Path) -> None:
    pretrain = root / "traffic" / "pretrain" / "run_001"
    finetune = root / "traffic" / "finetune" / "run_001"
    legacy = root / "proyek-pemeriksaan-jalur-lama-dengan-nama-panjang" / "run_001"
    utility = root / "_utilities" / "reformat_20261205"
    (root / "proyek-kosong").mkdir(parents=True)
    for run, status in (
        (pretrain, {"state": "completed", "phase": "training", "exit_code": 0}),
        (finetune, {"state": "failed", "phase": "training", "error": "Checkpoint tidak cocok", "exit_code": 1}),
        (legacy, {"state": "interrupted", "exit_code": 0}),
        (utility, {"state": "completed", "exit_code": 0, "kind": "reformat"}),
    ):
        run.mkdir(parents=True)
        runner.write(run / "status.json", status)
    runner.write(utility / "task.json", {"kind": "reformat", "output": "/fixture/private/output"})
    (pretrain / "weights").mkdir()
    (pretrain / "weights/best.pt").write_bytes(b"phase-one-test-checkpoint")
    (pretrain / "experiment.yaml").write_text(
        "data: /fixture/traffic-dataset/data.yaml\nweights: yolo11n.pt\n"
        "task: detect\ntrain: {epochs: 100, batch: 16, imgsz: 640, seed: 42}\n",
        encoding="utf-8",
    )
    runner.write(pretrain / "metrics.json", {"epoch": 100, "metrics": {
        "metrics/mAP50(B)": 0.942, "metrics/mAP50-95(B)": 0.714,
    }})
    (pretrain / "train.log").write_text("Pretrain selesai\n" + "Epoch 1: loss=0.25\n" * 2000 + "Ringkasan pretrain\n", encoding="utf-8")
    (finetune / "train.log").write_text("Fine-tune gagal: checkpoint tidak cocok\n", encoding="utf-8")
    (legacy / "train.log").write_text("Log run lama\n", encoding="utf-8")


def populate_import_sources(root: Path) -> Path:
    from PIL import Image

    source = root / "CVAT contoh"
    images = source / "obj_train_data"
    images.mkdir(parents=True)
    (source / "obj.names").write_text("pelat\n", encoding="utf-8")
    for index in range(2):
        Image.new("RGB", (40, 30), (20, index * 30, 70)).save(images / f"{index}.png")
        (images / f"{index}.txt").write_text("0 0.5 0.5 0.3 0.2\n", encoding="utf-8")
    return source


def populate_preview_dataset(root: Path, task: str = "detect") -> Path:
    """Create distinct train frames, with one background and one held-out image."""
    from PIL import Image, ImageDraw
    import yaml

    colors = [(77, 151, 177), (162, 89, 48), (72, 110, 142), (99, 88, 148)]
    for split, count in (("train", 4), ("val", 1)):
        images, labels = root / split / "images", root / split / "labels"
        images.mkdir(parents=True)
        labels.mkdir()
        for index in range(count):
            image = Image.new("RGB", (480, 300), colors[index])
            draw = ImageDraw.Draw(image)
            draw.polygon([(170, 140), (310, 140), (480, 300), (0, 300)], fill=(39, 56, 71))
            draw.line([(240, 145), (240, 300)], fill=(229, 191, 121), width=4)
            annotation = ""
            if split == "val" or index != 3:
                draw.rounded_rectangle((96, 120, 288, 210), radius=14, fill=(21, 28, 40))
                draw.rectangle((156, 172, 228, 191), fill=(239, 232, 204))
                draw.text((162, 175), f"B 10{index} QA", fill=(26, 30, 36))
                annotation = (
                    "0 0.4 0.55 0.4 0.3\n" if task == "detect"
                    else "0 0.2 0.4 0.6 0.4 0.6 0.7 0.2 0.7\n"
                )
            image.save(images / f"frame-{index}.png")
            (labels / f"frame-{index}.txt").write_text(annotation, encoding="utf-8")
    path = root / "data.yaml"
    path.write_text(yaml.safe_dump({
        "train": "train/images", "val": "val/images", "names": {0: "kendaraan"},
    }), encoding="utf-8")
    (root / "import-report.json").write_text(json.dumps({"task": task}), encoding="utf-8")
    return path


def simulate_job_workers(output: Path, quit_workers: Event):
    """Leave runner validation and snapshots intact. Replace tmux and GPU work."""
    def tmux(*args, **kwargs):
        command = args[0]
        if command[0] in ("tmux", "git"):
            return subprocess.CompletedProcess(command, 0, stdout="")
        return subprocess.run(*args, **kwargs)

    def spawn(run: Path, command):
        kind = runner.job_kind(run)
        log = run / "train.log"
        runner.write(run / "status.json", {
            "state": "running", "kind": kind, **({"phase": "training"} if kind == "training" else {}),
        })
        if kind == "detection":
            from src.app.cvat_archive import write_cvat_archive

            task = json.loads((run / "task.json").read_text(encoding="utf-8"))
            source, destination = Path(task["source"]), Path(task["output"])
            images = destination / "obj_train_data"
            images.mkdir(parents=True)
            names = []
            for path in sorted(source.rglob("*.png")):
                shutil.copyfile(path, images / path.name)
                (images / f"{path.stem}.txt").write_text("0 0.5 0.5 0.3 0.2\n", encoding="utf-8")
                names.append(f"data/obj_train_data/{path.name}")
            (destination / "obj.names").write_text("pelat\n", encoding="utf-8")
            (destination / "obj.data").write_text(
                "classes = 1\ntrain = data/train.txt\nnames = data/obj.names\nbackup = backup/\n",
                encoding="utf-8",
            )
            (destination / "train.txt").write_text("\n".join(names) + "\n", encoding="utf-8")
            write_cvat_archive(destination)
            log.write_text("Paket CVAT selesai (fixture)\n", encoding="utf-8")
            runner.write(run / "status.json", {"state": "completed", "kind": kind, "exit_code": 0})
            return

        log.write_text("Training dimulai (fixture)\n", encoding="utf-8")
        runner.write(run / "metrics.json", {"epoch": 1, "metrics": {}})

        def checkpoint():
            # The fixture stops only after the application writes its stop request.
            while "--resume" not in command and not (run / "stop").exists():
                if quit_workers.wait(0.04):
                    return
            weights = run / "weights"
            weights.mkdir(exist_ok=True)
            (weights / "last.pt").write_bytes(b"phase-four-test-checkpoint")
            (weights / "best.pt").write_bytes(b"phase-four-test-checkpoint")
            state = "completed" if "--resume" in command else "interrupted"
            with log.open("a", encoding="utf-8") as stream:
                stream.write("Checkpoint tersimpan (fixture)\n")
            runner.write(run / "status.json", {"state": state, "kind": kind, "exit_code": 0})

        Thread(target=checkpoint, daemon=True).start()

    return patch.multiple(
        runner, OUTPUT=output, sys=SimpleNamespace(platform="linux", executable=sys.executable),
        subprocess=SimpleNamespace(run=tmux), spawn_worker=spawn,
    )


if __name__ == "__main__":
    import uvicorn

    from src.app.job_ops import execute_operation
    from src.app.web import create_app

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--stop-on-stdin", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    with TemporaryDirectory(prefix="yolo-web-fixture-") as temp:
        root = Path(temp) / "output"
        populate(root)
        sources = Path(temp) / "sources"
        cvat = populate_import_sources(sources)
        shutil.copytree(cvat, sources / "Training CVAT")
        detect_images = sources / "Contoh Detect"
        detect_images.mkdir()
        for path in (cvat / "obj_train_data").glob("*.png"):
            shutil.copyfile(path, detect_images / path.name)
        datasets = Path(temp) / "datasets"
        populate_preview_dataset(datasets / "preview-deteksi")
        populate_preview_dataset(datasets / "preview-segmentasi", "segment")
        presets = Path(temp) / "presets"
        shutil.copytree(Path(__file__).resolve().parents[1] / "configs" / "presets", presets)
        os.environ["YOLO_WEB_PRESETS"] = str(presets)
        os.environ.setdefault("YOLO_CONFIG_DIR", str(Path(temp) / "ultralytics"))
        def dispatch(output, operation_id):
            Thread(target=execute_operation, args=(output, operation_id), daemon=True).start()

        app = create_app(root, dataset_root=datasets, import_roots=(sources,), job_dispatch=dispatch)
        server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=args.port, access_log=False))
        if args.stop_on_stdin:
            def wait_for_stop():
                sys.stdin.buffer.read(1)
                server.should_exit = True

            Thread(target=wait_for_stop, daemon=True).start()
        quit_workers = Event()
        with simulate_job_workers(root, quit_workers):
            try:
                server.run()
            finally:
                quit_workers.set()
