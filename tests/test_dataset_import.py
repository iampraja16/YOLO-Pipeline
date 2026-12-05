import json
from pathlib import Path

import pytest
from PIL import Image

from src.app.dataset import load_dataset
from src.app.dataset_import import convert_dataset
from src.app.runner import validate


BOX = "0 0.5 0.5 0.4 0.4"
POLYGON = "0 0.1 0.1 0.9 0.1 0.9 0.9 0.1 0.9"


def image(path, size=(24, 16)):
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", size).save(path)


def txt(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(value, encoding="utf-8")


def snapshot(root):
    return {path.relative_to(root): path.read_bytes() for path in root.rglob("*") if path.is_file()}


@pytest.mark.parametrize("task,label", [("detect", BOX), ("segment", POLYGON)])
def test_yolo_preserves_split_and_nested_same_names(tmp_path, task, label):
    source = tmp_path / "source"
    txt(source / "data.yaml", "train: ../train/images\nval: ../valid/images\ntest: ../test/images\nnames: {0: vehicle}\n")
    for split in ("train", "valid", "test"):
        for folder in ("cam1", "cam2"):
            image(source / split / "images" / folder / "same.jpg")
            txt(source / split / "labels" / folder / "same.txt", label)
    before = snapshot(source)
    destination = tmp_path / "staging"
    report = convert_dataset(source, destination, task=task)
    assert report["format"] == "ultralytics_yolo"
    assert report["seed"] is None
    assert {split: counts["objects"] for split, counts in report["splits"].items()} == {"train": 2, "val": 2, "test": 2}
    assert report["samples"][0]["source_image"] == "train/images/cam1/same.jpg"
    assert report["samples"][0]["annotations"][0]["coordinates"] == list(map(float, label.split()[1:]))
    assert snapshot(source) == before
    published = destination.rename(tmp_path / "dataset")
    cfg, _ = load_dataset(published / "data.yaml")
    assert Path(cfg["test"]) == published / "test/images"
    assert len(validate(published / "data.yaml", task)[1]) == 4


def test_cvat_reproducible_split_and_background(tmp_path):
    source = tmp_path / "cvat"
    txt(source / "obj.names", "vehicle\n")
    txt(source / "obj.data", "classes = 1\ntrain = data/train.txt\nnames = data/obj.names\n")
    txt(source / "train.txt", "".join(f"data/obj_train_data/{index}.png\n" for index in range(5)))
    for index in range(5):
        image(source / "obj_train_data" / f"{index}.png")
        if index:
            txt(source / "obj_train_data" / f"{index}.txt", BOX)
    with pytest.raises(ValueError, match="Label hilang.*0.png"):
        convert_dataset(source, tmp_path / "blocked")
    first = convert_dataset(source, tmp_path / "first", seed=11, allow_background=True)
    second = convert_dataset(source, tmp_path / "second", seed=11, allow_background=True)
    assert first == second
    assert first["seed"] == 11
    assert [item["images"] for item in first["splits"].values()] == [4, 1]
    assert sum(item["missing_labels"] for item in first["splits"].values()) == 1
    assert sum(item["background"] for item in first["splits"].values()) == 1


def coco_export(source, split, geometry=None):
    folder = source / split
    image(folder / "same.png")
    doc = {
        "images": [{"id": 1, "file_name": "same.png", "width": 24, "height": 16}],
        "categories": [{"id": 41, "name": "plate"}, {"id": 7, "name": "vehicle"}],
        "annotations": [{"id": 12, "image_id": 1, "category_id": 41, "bbox": [6, 4, 12, 8],
                         "segmentation": [[6, 4, 18, 4, 18, 12, 6, 12]], **(geometry or {})}],
    }
    txt(folder / "_annotations.coco.json", json.dumps(doc))


@pytest.mark.parametrize("task,coordinates", [
    ("detect", [0.5, 0.5, 0.5, 0.5]),
    ("segment", [0.25, 0.25, 0.75, 0.25, 0.75, 0.75, 0.25, 0.75]),
])
def test_coco_mapping_coordinates_and_named_splits(tmp_path, task, coordinates):
    source = tmp_path / "coco"
    for split in ("train", "valid", "test"):
        coco_export(source, split)
    report = convert_dataset(source, tmp_path / "ready", task=task)
    assert report["classes"] == ["vehicle", "plate"]
    assert report["class_mapping"][1] == {"class_id": 1, "source_id": 41, "name": "plate"}
    assert set(report["splits"]) == {"train", "val", "test"}
    assert report["samples"][1]["annotations"] == [{"class_id": 1, "coordinates": coordinates}]
    assert report["samples"][1]["source_image"] == "valid/same.png"


def test_coco_instances_split_disambiguates_same_name(tmp_path):
    source = tmp_path / "coco"
    (source / "annotations").mkdir(parents=True)
    for split in ("train2017", "val2017"):
        coco_export(source, split)
        (source / split / "_annotations.coco.json").rename(source / "annotations" / f"instances_{split}.json")
    report = convert_dataset(source, tmp_path / "ready")
    assert [sample["source_image"] for sample in report["samples"]] == [
        "train2017/same.png", "val2017/same.png",
    ]


@pytest.mark.parametrize("geometry,error", [
    ({"segmentation": [[1, 1, 2, 1, 2, 2], [4, 4, 6, 4, 6, 6]]}, "multipart"),
    ({"segmentation": {"size": [16, 24], "counts": "encoded"}}, "RLE"),
    ({"iscrowd": 1}, "crowd"),
    ({"category_id": 99}, "kategori"),
    ({"image_id": 22}, "Referensi citra"),
])
def test_invalid_coco_names_file_and_object(tmp_path, geometry, error):
    source = tmp_path / "coco"
    coco_export(source, "train", geometry)
    coco_export(source, "valid")
    with pytest.raises(ValueError, match=error) as caught:
        convert_dataset(source, tmp_path / "stage", task="segment")
    assert "_annotations.coco.json objek 12" in str(caught.value)


def test_ambiguous_descriptor_requires_choice(tmp_path):
    source = tmp_path / "source"
    txt(source / "data.yaml", "names: [vehicle]\n")
    txt(source / "obj.names", "vehicle\n")
    with pytest.raises(ValueError, match="ambigu.*cvat_yolo.*ultralytics_yolo"):
        convert_dataset(source, tmp_path / "stage")


def test_invalid_yolo_split_and_orphan_are_blocked(tmp_path):
    source = tmp_path / "source"
    txt(source / "data.yaml", "names: [vehicle]\ntrain: train/images\nval: val/images\ntest: missing/images\n")
    for split in ("train", "val"):
        image(source / split / "images/sample.png")
        txt(source / split / "labels/sample.txt", BOX)
    with pytest.raises(ValueError, match="Split test"):
        convert_dataset(source, tmp_path / "stage")
    txt(source / "data.yaml", "names: [vehicle]\ntrain: train/images\nval: val/images\n")
    txt(source / "train/labels/orphan.txt", BOX)
    with pytest.raises(ValueError, match="Label tidak mempunyai citra: train/labels/orphan.txt"):
        convert_dataset(source, tmp_path / "stage")
