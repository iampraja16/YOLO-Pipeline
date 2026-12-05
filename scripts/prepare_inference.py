#!/usr/bin/env python3
"""Convert existing trusted checkpoints in their original training environment."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", required=True, type=Path, help="Existing best.pt or last.pt")
    parser.add_argument("--output", type=Path, help="Default: <input stem>-inference.pt beside input")
    args = parser.parse_args()
    from src.export.inference import prepare_inference
    print(f"Verified inference weights: {prepare_inference(args.weights, args.output)}")


if __name__ == "__main__":
    main()
