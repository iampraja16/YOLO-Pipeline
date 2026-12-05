"""Render one preview using the training Python environment."""
import argparse
import contextlib
import json
import sys
from pathlib import Path

from . import augmentation


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("render", "validate"))
    args = parser.parse_args()
    payload = json.load(sys.stdin)
    try:
        with contextlib.redirect_stdout(sys.stderr):
            if args.action == "validate":
                augmentation.kwargs(augmentation.resolve({"mode": "custom", "config": payload}))
                output = {}
            else:
                from .preview_engine import render_preview

                payload["data_yaml"] = Path(payload["data_yaml"])
                output = render_preview(**payload)
    except (ValueError, TypeError, KeyError) as error:
        print(json.dumps({"error": str(error)[:1200] or "Konfigurasi preview tidak valid."}))
        return 2
    print(json.dumps(output, allow_nan=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
