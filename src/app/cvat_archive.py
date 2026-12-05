"""Package a completed Detect result for CVAT YOLO 1.1."""
from pathlib import Path
from tempfile import NamedTemporaryFile
from zipfile import ZIP_STORED, ZipFile


ARCHIVE = "cvat.zip"
DESCRIPTORS = ("obj.names", "obj.data", "train.txt")


def write_cvat_archive(output: Path) -> Path | None:
    output = output.absolute()
    images = output / "obj_train_data"
    descriptors = [output / name for name in DESCRIPTORS]
    if not images.is_dir() or not all(path.is_file() for path in descriptors):
        return None
    if any(path.resolve() != path for path in [output, images, *descriptors]):
        raise ValueError("Folder hasil Detect berisi tautan yang tidak didukung.")
    entries = [*descriptors, *(item for item in sorted(images.iterdir()) if item.is_file())]
    if any(path.resolve() != path for path in entries):
        raise ValueError("Folder hasil Detect berisi tautan yang tidak didukung.")

    with NamedTemporaryFile(dir=output, prefix=".cvat-", suffix=".zip", delete=False) as stream:
        staging = Path(stream.name)
    try:
        with ZipFile(staging, "w", compression=ZIP_STORED) as archive:
            for entry in entries:
                archive.write(entry, entry.relative_to(output).as_posix())
        target = output / ARCHIVE
        staging.replace(target)
        return target
    finally:
        staging.unlink(missing_ok=True)
