#!/usr/bin/env python3
"""Evaluate PyTorch FP32 vs TensorRT FP16 accuracy on CIFAR-10 test set.

Sends each of the 10,000 CIFAR-10 test images through:
  1. PyTorch FP32 model — direct GPU inference, raw logits captured.
  2. TRT FP16 server   — POST /logits_raw, same preprocessed tensor bytes.

Both models receive identical input tensors (preprocessed in Python once),
so logit differences reflect only precision and kernel differences, not
preprocessing variation.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import requests
import torch
import torch.nn as nn
from tabulate import tabulate
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from torchvision.models import resnet50

MODEL_DIR = Path(__file__).resolve().parent
PROJECT_DIR = MODEL_DIR.parent
RESULTS_PATH = PROJECT_DIR / "benchmark" / "accuracy_results.json"
DATA_ROOT = MODEL_DIR / "data"

SERVER_LOGITS_URL = "http://127.0.0.1:8080/logits_raw"
SERVER_HEALTH_URL = "http://127.0.0.1:8080/health"

INPUT_SIZE = 224
NUM_CLASSES = 10

CIFAR10_LABELS = [
    "airplane",
    "automobile",
    "bird",
    "cat",
    "deer",
    "dog",
    "frog",
    "horse",
    "ship",
    "truck",
]


def load_model(device: torch.device) -> nn.Module:
    checkpoint = torch.load(MODEL_DIR / "resnet50.pth", map_location=device, weights_only=False)
    model = resnet50(weights=None)
    model.fc = nn.Linear(model.fc.in_features, checkpoint.get("num_classes", NUM_CLASSES))
    model.load_state_dict(checkpoint["model_state_dict"])
    return model.to(device).eval()


def get_test_loader() -> DataLoader:
    transform = transforms.Compose(
        [
            transforms.Resize((INPUT_SIZE, INPUT_SIZE)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )
    dataset = datasets.CIFAR10(root=str(DATA_ROOT), train=False, download=True, transform=transform)
    return DataLoader(dataset, batch_size=1, shuffle=False, num_workers=2, pin_memory=True)


def tensor_to_bytes(tensor: torch.Tensor) -> bytes:
    return tensor.squeeze(0).contiguous().cpu().numpy().astype(np.float32).tobytes()


def get_trt_logits(raw_bytes: bytes) -> np.ndarray:
    resp = requests.post(
        SERVER_LOGITS_URL,
        data=raw_bytes,
        headers={"Content-Type": "application/octet-stream"},
        timeout=30,
    )
    resp.raise_for_status()
    return np.array(resp.json()["logits"], dtype=np.float32)


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    print("Checking TRT server...")
    requests.get(SERVER_HEALTH_URL, timeout=5).raise_for_status()
    print("  Server OK")

    model = load_model(device)
    test_loader = get_test_loader()
    total_images = len(test_loader.dataset)  # type: ignore[arg-type]
    print(f"Evaluating on {total_images} CIFAR-10 test images...")

    pytorch_correct = 0
    trt_correct = 0
    total = 0
    per_image_max_diffs: list[float] = []
    per_image_mean_diffs: list[float] = []

    with torch.no_grad():
        for batch_idx, (images, labels) in enumerate(test_loader):
            label = int(labels[0])
            images = images.to(device)

            pytorch_logits: np.ndarray = model(images).cpu().numpy().squeeze(0)

            raw_bytes = tensor_to_bytes(images)
            trt_logits = get_trt_logits(raw_bytes)

            pytorch_pred = int(np.argmax(pytorch_logits))
            trt_pred = int(np.argmax(trt_logits))

            pytorch_correct += int(pytorch_pred == label)
            trt_correct += int(trt_pred == label)
            total += 1

            diff = np.abs(pytorch_logits - trt_logits)
            per_image_max_diffs.append(float(diff.max()))
            per_image_mean_diffs.append(float(diff.mean()))

            if (batch_idx + 1) % 1000 == 0:
                print(
                    f"  [{batch_idx + 1:5d}/{total_images}]  "
                    f"PyTorch: {pytorch_correct / total * 100:.2f}%  "
                    f"TRT FP16: {trt_correct / total * 100:.2f}%"
                )

    pytorch_acc = pytorch_correct / total * 100
    trt_acc = trt_correct / total * 100
    acc_delta = trt_acc - pytorch_acc
    max_logit_delta = float(np.max(per_image_max_diffs))
    avg_logit_delta = float(np.mean(per_image_mean_diffs))

    results = {
        "pytorch_top1_accuracy": round(pytorch_acc, 4),
        "trt_fp16_top1_accuracy": round(trt_acc, 4),
        "accuracy_delta": round(acc_delta, 4),
        "max_logit_delta": round(max_logit_delta, 6),
        "avg_logit_delta": round(avg_logit_delta, 6),
        "total_images": total,
        "methodology": (
            "Both models receive identical preprocessed float32 tensors. "
            "PyTorch: direct GPU inference (FP32). "
            "TRT: POST /logits_raw to C++ server (FP16 engine). "
            "Logit delta = |pytorch_logits - trt_logits| per image."
        ),
    }
    RESULTS_PATH.write_text(json.dumps(results, indent=2))
    print(f"\nSaved to {RESULTS_PATH}")

    table = [
        ["Top-1 Accuracy", f"{pytorch_acc:.2f}%", f"{trt_acc:.2f}%"],
        ["Accuracy Delta", "—", f"{acc_delta:+.2f}%"],
        ["Max Logit Delta", "—", f"{max_logit_delta:.4f}"],
        ["Avg Logit Delta", "—", f"{avg_logit_delta:.4f}"],
    ]
    print(
        "\n"
        + tabulate(
            table,
            headers=["Metric", "PyTorch FP32", "TensorRT FP16"],
            tablefmt="grid",
        )
    )


if __name__ == "__main__":
    main()
