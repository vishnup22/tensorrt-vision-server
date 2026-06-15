#!/usr/bin/env python3
"""Simple HTTP client for the TensorRT vision server."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import requests

DEFAULT_SERVER = "http://127.0.0.1:8080"


def predict(image_path: Path, server_url: str) -> dict:
    if not image_path.exists():
        raise FileNotFoundError(f"Image not found: {image_path}")

    url = f"{server_url.rstrip('/')}/predict"
    with open(image_path, "rb") as image_file:
        response = requests.post(
            url,
            files={"image": (image_path.name, image_file, "application/octet-stream")},
            timeout=30,
        )
    response.raise_for_status()
    return response.json()


def main() -> int:
    parser = argparse.ArgumentParser(description="TensorRT vision server test client")
    parser.add_argument("--image", type=Path, required=True, help="Path to input image")
    parser.add_argument(
        "--server",
        type=str,
        default=DEFAULT_SERVER,
        help=f"Server base URL (default: {DEFAULT_SERVER})",
    )
    args = parser.parse_args()

    try:
        result = predict(args.image, args.server)
        print(json.dumps(result, indent=2))
        return 0
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
