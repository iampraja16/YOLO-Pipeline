"""Copy the web SQLite databases to a new directory using SQLite's backup API."""

import argparse
from contextlib import closing
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory


def backup(output: Path, datasets: Path, destination: Path) -> None:
    sources = {
        "operations.sqlite3": output / ".web-jobs" / "operations.sqlite3",
        "imports.sqlite3": datasets / ".web-imports" / "imports.sqlite3",
        "uploads.sqlite3": datasets / ".web-imports" / "uploads" / "uploads.sqlite3",
    }
    if destination.exists() or destination.is_symlink():
        raise FileExistsError(destination)
    if not output.is_dir() or not datasets.is_dir():
        raise ValueError("Output and dataset roots must exist")
    if any(destination.is_relative_to(root) for root in (output, datasets)):
        raise ValueError("Use a backup directory outside both data roots")

    # Stage and check the entire set before exposing it as a usable backup.
    with TemporaryDirectory(prefix=".sqlite-backup-", dir=destination.parent) as temporary:
        staged = Path(temporary) / "backup"
        staged.mkdir(mode=0o700)
        copied = []
        for name, source in sources.items():
            if source.resolve() != source:
                raise ValueError(f"Database path uses a symlink: {name}")
            if not source.exists():
                continue
            with (
                closing(sqlite3.connect(source.as_uri() + "?mode=ro", uri=True)) as live,
                closing(sqlite3.connect(staged / name)) as snapshot,
            ):
                live.backup(snapshot)
                if snapshot.execute("PRAGMA quick_check").fetchall() != [("ok",)]:
                    raise ValueError(f"SQLite integrity check failed: {name}")
            copied.append(name)
        if not copied:
            raise ValueError("No web SQLite database has been created on these roots")
        staged.rename(destination)
    print("Backed up " + ", ".join(copied))
    for name in sorted(sources.keys() - set(copied)):
        print(f"Skipped absent database: {name}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="YOLO_WEB_OUTPUT root")
    parser.add_argument("datasets", type=Path, help="YOLO_WEB_DATASETS root")
    parser.add_argument("destination", type=Path, help="new backup directory under an existing parent")
    args = parser.parse_args()
    try:
        destination = args.destination.parent.resolve(strict=True) / args.destination.name
        backup(args.output.resolve(), args.datasets.resolve(), destination)
    except (OSError, ValueError, sqlite3.Error) as error:
        parser.exit(1, f"Backup failed: {error}\n")
