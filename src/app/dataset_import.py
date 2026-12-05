"""Convert supported annotation sources into a trainer-readable staging directory."""

import json
import math
import random
import re
import shutil
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

import yaml

from .dataset import load_dataset
from .runner import validate

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
SPLITS = ("train", "val", "test")
FORMATS = ("cvat_yolo", "ultralytics_yolo", "coco")


@dataclass
class ImageRecord:
    image: Path
    labels: list[tuple[int, list[float]]]
    width: int
    height: int
    missing_label: bool = False


def _relative(root, path):
    return path.relative_to(root).as_posix()


def _inside(root, path):
    resolved = path.resolve()
    if not resolved.is_relative_to(root) or resolved != path:
        raise ValueError(f"Referensi di luar direktori sumber atau melalui symlink: {path.name}")
    return path


def _reference(value):
    if not isinstance(value, str):
        raise ValueError("Referensi berkas harus berupa teks")
    relative = PurePosixPath(value.replace("\\", "/"))
    if not relative.parts or relative.is_absolute() or ".." in relative.parts or ":" in value:
        raise ValueError(f"Referensi berkas tidak valid: {relative.name}")
    return relative


def _files(root):
    pending = [root]
    while pending:
        folder = pending.pop()
        for path in sorted(folder.iterdir()):
            _inside(root, path)
            if path.is_dir():
                pending.append(path)
            elif path.is_file():
                yield path


def _image_size(root, image):
    from PIL import Image

    location = _relative(root, image)
    try:
        with Image.open(image) as opened:
            size = opened.size
            frames = getattr(opened, "n_frames", 1)
            opened.load()
        if image.suffix.lower() in (".jpg", ".jpeg"):
            with image.open("rb") as stream:
                stream.seek(-2, 2)
                if stream.read() != b"\xff\xd9":
                    raise ValueError("JPEG tidak berakhir dengan penanda gambar")
    except (OSError, ValueError, Image.DecompressionBombError) as exc:
        raise ValueError(f"Citra rusak atau tidak dapat dibaca: {location}") from exc
    if min(size) < 10:
        raise ValueError(f"Trainer memerlukan citra minimal 10 × 10 piksel: {location}")
    if frames != 1:
        raise ValueError(f"Citra animasi tidak didukung: {location}")
    return size


def _names(names):
    if isinstance(names, dict):
        keys = list(names)
        if any(type(key) is not int and not (isinstance(key, str) and key.isascii() and key.isdecimal()) for key in keys):
            raise ValueError("ID kelas YOLO harus berupa bilangan bulat")
        if sorted(map(int, keys)) != list(range(len(names))):
            raise ValueError("ID kelas YOLO harus berurutan mulai dari 0")
        names = [names[key] for key in sorted(keys, key=int)]
    if not isinstance(names, list) or not names or any(not isinstance(name, str) or not name.strip() for name in names):
        raise ValueError("Daftar nama kelas kosong atau rusak")
    if len({name.strip() for name in names}) != len(names):
        raise ValueError("Nama kelas berulang")
    return [name.strip() for name in names]


def _coordinates(values, task, location):
    if any(not math.isfinite(value) or not 0 <= value <= 1 for value in values):
        raise ValueError(f"Koordinat di luar batas gambar: {location}")
    if task == "detect":
        if len(values) != 4:
            raise ValueError(f"Bounding box memerlukan empat nilai: {location}")
        x, y, w, h = values
        if min(w, h) <= 0 or min(x - w / 2, y - h / 2) < -1e-6 or max(x + w / 2, y + h / 2) > 1 + 1e-6:
            raise ValueError(f"Bounding box kosong atau melewati batas gambar: {location}")
    else:
        if len(values) < 6 or len(values) % 2:
            raise ValueError(f"Polygon memerlukan minimal tiga pasangan koordinat: {location}")
        points = list(zip(values[::2], values[1::2]))
        area = sum(x1 * y2 - x2 * y1 for (x1, y1), (x2, y2) in zip(points, points[1:] + points[:1]))
        if not area:
            raise ValueError(f"Polygon tidak mempunyai luas: {location}")
    return values


def _read_yolo(root, pairs, task, count):
    records = []
    seen = set()
    for image, label in pairs:
        if label in seen:
            raise ValueError(f"Beberapa citra memakai label yang sama: {_relative(root, label)}")
        seen.add(label)
        missing = not label.is_file()
        annotations = []
        if not missing:
            try:
                lines = label.read_text(encoding="utf-8-sig").splitlines()
            except UnicodeError as exc:
                raise ValueError(f"Label YOLO harus menggunakan UTF-8: {_relative(root, label)}") from exc
            for index, line in enumerate(lines, 1):
                if not line.strip():
                    continue
                cls, *raw = line.split()
                location = f"{_relative(root, label)}:{index}"
                try:
                    cls = int(cls)
                    values = list(map(float, raw))
                except ValueError as exc:
                    raise ValueError(f"Label YOLO rusak: {location}") from exc
                if not 0 <= cls < count:
                    raise ValueError(f"ID kelas tidak dikenal: {location}")
                annotations.append((cls, _coordinates(values, task, location)))
        records.append(ImageRecord(image, annotations, *_image_size(root, image), missing))
    return records


def _orphan_labels(root, candidates, expected):
    orphans = sorted(set(candidates) - set(expected))
    if orphans:
        raise ValueError(f"Label tidak mempunyai citra: {_relative(root, orphans[0])}")


def _candidates(files):
    by_format = {
        "cvat_yolo": [path for path in files if path.name.lower() == "obj.names"],
        "ultralytics_yolo": [path for path in files if path.name.lower() in ("data.yaml", "data.yml")],
        "coco": [],
    }
    for path in files:
        if path.suffix.lower() != ".json":
            continue
        name = path.name.lower()
        if name.startswith("instances") or name.endswith(".coco.json"):
            by_format["coco"].append(path)
            continue
        try:
            doc = json.loads(path.read_text(encoding="utf-8-sig"))
        except (ValueError, UnicodeError):
            continue
        if isinstance(doc, dict) and {"images", "annotations", "categories"} <= doc.keys():
            by_format["coco"].append(path)
    return by_format


def _dataset_yaml(root, path, files, task):
    try:
        config = yaml.safe_load(path.read_text(encoding="utf-8-sig"))
    except yaml.YAMLError as exc:
        raise ValueError(f"YAML rusak: {_relative(root, path)}") from exc
    if not isinstance(config, dict):
        raise ValueError(f"YAML dataset harus berisi mapping: {_relative(root, path)}")
    names = _names(config.get("names"))
    splits = {}
    if not any(key in config for key in ("train", "val", "test")):
        splits["unsplit"] = _inside(root, path.parent / "images")
    elif set(config) & {"train", "val", "test"} == {"train"}:
        value = _reference(config["train"])
        splits["unsplit"] = _inside(root, path.parent.joinpath(*value.parts))
    else:
        try:
            resolved, _ = load_dataset(path)
        except ValueError as exc:
            raise ValueError(f"Direktori train dan val tidak lengkap: {_relative(root, path)}") from exc
        for split in SPLITS:
            if split in config:
                if split not in resolved or not isinstance(config[split], str) or not config[split]:
                    raise ValueError(f"Referensi split {split} tidak valid: {_relative(root, path)}")
                splits[split] = _inside(root, Path(resolved[split]))
    dataset = {}
    for split, images in splits.items():
        if images.name != "images" or not images.is_dir():
            raise ValueError(f"Split {split} memerlukan direktori images: {_relative(root, images)}")
        labels = images.with_name("labels")
        pairs = [(file, labels / file.relative_to(images).with_suffix(".txt")) for file in files
                 if file.is_relative_to(images) and file.suffix.lower() in IMAGE_EXTENSIONS]
        _orphan_labels(root, (file for file in files if file.is_relative_to(labels) and file.suffix.lower() == ".txt"),
                       (label for _, label in pairs))
        dataset[split] = _read_yolo(root, pairs, task, len(names))
    return names, dataset, list(range(len(names)))


def _cvat_manifest(root, base, path):
    output = []
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        if not line.strip():
            continue
        parts = _reference(line.strip()).parts
        if parts[0] == "data":
            parts = parts[1:]
        image = _inside(root, base.joinpath(*parts))
        if not image.is_file() or image.suffix.lower() not in IMAGE_EXTENSIONS:
            raise ValueError(f"Citra dalam daftar {_relative(root, path)} hilang: {_relative(root, image)}")
        output.append(image)
    return output


def _cvat(root, path, files, task):
    if task != "detect":
        raise ValueError("CVAT YOLO 1.1 mendukung task detect dengan bounding box")
    names = _names([line for line in path.read_text(encoding="utf-8-sig").splitlines() if line.strip()])
    base = path.parent
    descriptors = {}
    data = base / "obj.data"
    if data.is_file():
        for line in data.read_text(encoding="utf-8-sig").splitlines():
            key, _, value = line.partition("=")
            key = key.strip()
            if key == "classes" and value.strip() != str(len(names)):
                raise ValueError(f"Jumlah kelas CVAT berbeda dari obj.names: {_relative(root, data)}")
            if key == "names":
                reference = _reference(value.strip()).parts
                if base.joinpath(*(reference[1:] if reference[0] == "data" else reference)) != path:
                    raise ValueError(f"Referensi daftar nama CVAT rusak: {_relative(root, data)}")
            if key in ("train", "val", "valid", "test"):
                parts = _reference(value.strip()).parts
                descriptors["val" if key == "valid" else key] = _inside(
                    root, base.joinpath(*(parts[1:] if parts[0] == "data" else parts))
                )
    split_images = {}
    for split, aliases in (("train", ("train",)), ("val", ("val", "valid")), ("test", ("test",))):
        folder = next((base / f"obj_{alias}_data" for alias in aliases if (base / f"obj_{alias}_data").is_dir()), None)
        manifest = descriptors.get(split)
        if manifest is None:
            manifest = next((base / f"{alias}.txt" for alias in aliases if (base / f"{alias}.txt").is_file()), None)
        folder_images = [file for file in files if folder and file.is_relative_to(folder) and file.suffix.lower() in IMAGE_EXTENSIONS]
        if manifest is not None:
            if not manifest.is_file():
                raise ValueError(f"Daftar split {split} hilang: {_relative(root, manifest)}")
            images = _cvat_manifest(root, base, manifest)
            omitted = sorted(set(folder_images) - set(images))
            if omitted:
                raise ValueError(f"Citra tidak terdaftar pada split {split}: {_relative(root, omitted[0])}")
        else:
            images = folder_images
        if manifest is not None or folder is not None:
            split_images[split] = images
    if not split_images:
        split_images["unsplit"] = [file for file in files if file.parent == base and file.suffix.lower() in IMAGE_EXTENSIONS]
    elif split_images.keys() == {"train"}:
        split_images["unsplit"] = split_images.pop("train")
    pairs = {split: [(image, image.with_suffix(".txt")) for image in images] for split, images in split_images.items()}
    _orphan_labels(root, (file for file in files if file.suffix.lower() == ".txt" and
                         (file.parent == base or (file.is_relative_to(base) and
                          re.fullmatch(r"obj_(train|val|valid|test)_data", file.relative_to(base).parts[0]))) and
                         file.name not in ("train.txt", "val.txt", "valid.txt", "test.txt") and file not in descriptors.values()),
                   (label for group in pairs.values() for _, label in group))
    return names, {split: _read_yolo(root, group, task, len(names)) for split, group in pairs.items()}, list(range(len(names)))


def _split_hint(*parts):
    aliases = {"training": "train", "valid": "val", "validation": "val"}
    for part in parts:
        match = re.fullmatch(r"(?:instances[_-])?(train|training|val|valid|validation|test)\d*", part.lower())
        if match:
            return aliases.get(match[1], match[1])
    return None


def _coco_document(root, path):
    try:
        data = json.loads(path.read_text(encoding="utf-8-sig"))
    except ValueError as exc:
        raise ValueError(f"JSON COCO rusak: {_relative(root, path)}") from exc
    if not isinstance(data, dict):
        raise ValueError(f"Struktur COCO rusak: {_relative(root, path)}")
    for key in ("images", "annotations", "categories"):
        entries = data.get(key)
        if not isinstance(entries, list) or any(not isinstance(entry, dict) for entry in entries):
            raise ValueError(f"Daftar {key} COCO rusak: {_relative(root, path)}")
    return data


def _coco_path(root, annotation, reference, images, by_name, split):
    parts = _reference(reference).parts
    for folder in (annotation.parent, annotation.parent / "images", root, root / "images"):
        candidate = folder.joinpath(*parts)
        if candidate in images:
            return candidate
    relative = PurePosixPath(*parts)
    matches = [path for path in by_name.get(parts[-1], ()) if path.relative_to(root).parts[-len(parts):] == parts]
    if split:
        partition = [path for path in matches if _split_hint(*path.relative_to(root).parts[:-1]) == split]
        if partition:
            matches = partition
    if len(matches) != 1:
        reason = "ambigu" if matches else "hilang"
        raise ValueError(f"Citra COCO {reason}: {_relative(root, annotation)} → {relative}")
    return matches[0]


def _coco_geometry(annotation, record, task, location):
    if annotation.get("iscrowd", 0) not in (0, False):
        raise ValueError(f"Anotasi crowd COCO tidak dapat dipertahankan: {location}")
    raw = annotation.get("bbox")
    if task == "segment":
        segmentation = annotation.get("segmentation")
        if isinstance(segmentation, dict):
            raise ValueError(f"Mask COCO RLE belum didukung: {location}")
        if not isinstance(segmentation, list) or len(segmentation) != 1 or not isinstance(segmentation[0], list):
            raise ValueError(f"COCO memerlukan satu polygon utuh (multipart tidak didukung): {location}")
        raw = segmentation[0]
    if not isinstance(raw, list) or any(type(value) not in (int, float) for value in raw):
        raise ValueError(f"Koordinat COCO rusak: {location}")
    if task == "detect":
        if len(raw) != 4:
            raise ValueError(f"COCO bbox harus berisi empat nilai: {location}")
        x, y, w, h = raw
        raw = [x + w / 2, y + h / 2, w, h]
    dimensions = (record.width, record.height)
    try:
        values = [value / dimensions[index % 2] for index, value in enumerate(raw)]
    except OverflowError as exc:
        raise ValueError(f"Koordinat COCO terlalu besar: {location}") from exc
    return _coordinates(values, task, location)


def _coco(root, paths, files, task):
    documents = [(path, _coco_document(root, path)) for path in paths]
    categories = {}
    for path, data in documents:
        for category in data["categories"]:
            key = category.get("id")
            name = category.get("name")
            if type(key) is not int or not isinstance(name, str) or not name.strip():
                raise ValueError(f"Kategori COCO tidak valid: {_relative(root, path)}")
            if key in categories and categories[key] != name:
                raise ValueError(f"ID kategori COCO {key} mempunyai nama berbeda: {_relative(root, path)}")
            categories[key] = name
    category_ids = sorted(categories)
    names = _names([categories[key] for key in category_ids])
    indices = {key: index for index, key in enumerate(category_ids)}
    images = {path for path in files if path.suffix.lower() in IMAGE_EXTENSIONS}
    by_name = defaultdict(list)
    for image in images:
        by_name[image.name].append(image)
    dataset = {}
    for path, data in documents:
        document_split = _split_hint(path.stem, *reversed(path.relative_to(root).parts[:-1]))
        if not data["images"]:
            raise ValueError(f"Daftar citra COCO kosong: {_relative(root, path)}")
        records = {}
        for image in data["images"]:
            key = image.get("id")
            if type(key) is not int or key in records:
                raise ValueError(f"ID citra COCO tidak valid atau berulang: {_relative(root, path)} (ID {key!r})")
            split = image.get("split")
            if split is not None and (not isinstance(split, str) or not _split_hint(split)):
                raise ValueError(f"Split COCO tidak dikenal: {_relative(root, path)} (citra {key})")
            split = _split_hint(split) if split is not None else None
            file = _coco_path(root, path, image.get("file_name"), images, by_name, split or document_split)
            directory_split = _split_hint(*file.relative_to(root).parts[:-1])
            hints = {value for value in (split, document_split, directory_split) if value}
            if len(hints) > 1:
                raise ValueError(f"Split COCO bertentangan: {_relative(root, path)} (citra {key})")
            split = next(iter(hints), "unsplit")
            size = _image_size(root, file)
            if (image.get("width"), image.get("height")) != size:
                raise ValueError(f"Dimensi COCO berbeda dari citra: {_relative(root, path)} (citra {key}, {_relative(root, file)})")
            record = ImageRecord(file, [], *size)
            records[key] = record
            dataset.setdefault(split, []).append(record)
        seen_annotations = set()
        for index, annotation in enumerate(data["annotations"], 1):
            key = annotation.get("id")
            location = f"{_relative(root, path)} objek {key!r} (baris anotasi {index})"
            if key is not None:
                if type(key) is not int or key in seen_annotations:
                    raise ValueError(f"ID objek COCO tidak valid atau berulang: {location}")
                seen_annotations.add(key)
            image_id, category = annotation.get("image_id"), annotation.get("category_id")
            if type(image_id) is not int or image_id not in records:
                raise ValueError(f"Referensi citra COCO tidak dikenal: {location}")
            if type(category) is not int or category not in indices:
                raise ValueError(f"ID kategori COCO tidak dikenal: {location}")
            record = records[image_id]
            record.labels.append((indices[category], _coco_geometry(annotation, record, task, location)))
    return names, dataset, category_ids


def _write_dataset(source, destination, dataset, names, allow_background):
    counts = {}
    samples = []
    seen = set()
    config = {"names": names, "nc": len(names)}
    for split in SPLITS:
        if split not in dataset:
            continue
        if not dataset[split]:
            raise ValueError(f"Split {split} kosong")
        images = destination / split / "images"
        labels = destination / split / "labels"
        images.mkdir(parents=True)
        labels.mkdir(parents=True)
        config[split] = _relative(destination, images)
        class_counts = {str(index): 0 for index in range(len(names))}
        counts[split] = {
            "images": len(dataset[split]), "objects": 0, "background": 0,
            "missing_labels": 0, "classes": class_counts,
        }
        for index, record in enumerate(dataset[split]):
            original = _relative(source, record.image)
            if record.image in seen:
                raise ValueError(f"Citra tercantum lebih dari sekali: {original}")
            seen.add(record.image)
            if not record.labels:
                if not allow_background:
                    reason = "Label hilang" if record.missing_label else "Citra tanpa objek"
                    raise ValueError(f"{reason}: {original}. Konfirmasi penggunaan sebagai background jika disengaja.")
                counts[split]["background"] += 1
            counts[split]["missing_labels"] += record.missing_label
            counts[split]["objects"] += len(record.labels)
            seen_bounds = set()
            for class_id, points in record.labels:
                class_counts[str(class_id)] += 1
                bounds = tuple(points)
                if len(points) > 4:
                    x, y = points[::2], points[1::2]
                    bounds = (min(x), min(y), max(x), max(y))
                key = (class_id, bounds)
                if key in seen_bounds:
                    raise ValueError(f"Trainer akan membuang anotasi dengan kotak dan kelas sama: {original}")
                seen_bounds.add(key)
            key = f"{index:08d}"
            extension = record.image.suffix.lower()
            image = images / (key + (".png" if extension == ".webp" else extension))
            label = labels / (key + ".txt")
            if extension == ".webp":
                from PIL import Image

                with Image.open(record.image) as opened:
                    opened.save(image, format="PNG")
            else:
                shutil.copyfile(record.image, image)
            label.write_text("".join(
                f"{class_id} " + " ".join(map(str, points)) + "\n" for class_id, points in record.labels
            ), encoding="utf-8")
            if index < 2:
                samples.append({
                    "split": split, "image": _relative(destination, image), "labels": _relative(destination, label),
                    "source_image": original, "width": record.width, "height": record.height,
                    "annotations": [{"class_id": cls, "coordinates": points} for cls, points in record.labels],
                })
    (destination / "data.yaml").write_text(yaml.safe_dump(config, sort_keys=False, allow_unicode=True), encoding="utf-8")
    return counts, samples


def convert_dataset(source: Path, destination: Path, *, format: str = "auto", task: str = "detect",
                    allow_background: bool = False, seed: int = 42) -> dict:
    """Stage a dataset without changing its sources. The caller owns publication and cleanup."""
    source, destination = source.resolve(strict=True), destination.resolve()
    if not source.is_dir():
        raise ValueError("Sumber impor harus berupa direktori")
    if destination.is_relative_to(source) or source.is_relative_to(destination):
        raise ValueError("Direktori staging dan sumber harus terpisah")
    if destination.exists() and (not destination.is_dir() or any(destination.iterdir())):
        raise ValueError("Direktori staging harus kosong")
    if format not in (*FORMATS, "auto") or task not in ("detect", "segment"):
        raise ValueError("Format atau task impor tidak didukung")
    files = sorted(_files(source))
    candidates = _candidates(files)
    detected = [name for name, matches in candidates.items() if matches]
    if format == "auto":
        if len(detected) != 1:
            raise ValueError("Format ambigu. Pilih format secara eksplisit: " + ", ".join(detected)
                             if detected else "Format tidak terdeteksi. Periksa berkas deskriptor dataset.")
        format = detected[0]
    paths = candidates[format]
    if not paths:
        raise ValueError(f"Deskriptor dataset tidak ditemukan untuk format {format}")
    if len(paths) > 1 and format != "coco":
        raise ValueError("Beberapa dataset ditemukan. Pilih direktori dengan satu deskriptor: " +
                         ", ".join(_relative(source, path) for path in paths[:4]))
    if format == "coco":
        names, dataset, class_ids = _coco(source, paths, files, task)
    elif format == "cvat_yolo":
        names, dataset, class_ids = _cvat(source, paths[0], files, task)
    else:
        names, dataset, class_ids = _dataset_yaml(source, paths[0], files, task)
    split_seed = None
    if set(dataset) in ({"unsplit"}, {"train"}):
        records = list(next(iter(dataset.values())))
        if len(records) < 2:
            raise ValueError("Pembagian 80/20 memerlukan minimal dua gambar")
        records.sort(key=lambda record: record.image)
        random.Random(seed).shuffle(records)
        boundary = len(records) * 8 // 10
        dataset = {"train": records[:boundary], "val": records[boundary:]}
        split_seed = seed
    elif "unsplit" in dataset or not {"train", "val"} <= dataset.keys():
        raise ValueError("Dataset dengan split memerlukan train dan val serta referensi yang lengkap")
    counts, samples = _write_dataset(source, destination, dataset, names, allow_background)
    validate(destination / "data.yaml", task, allow_background)
    return {
        "format": format, "task": task, "classes": names, "splits": counts, "samples": samples,
        "class_mapping": [{"source_id": key, "class_id": index, "name": names[index]} for index, key in enumerate(class_ids)],
        "seed": split_seed,
    }
