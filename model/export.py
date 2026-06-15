#!/usr/bin/env python3
"""Fine-tune ResNet-50 on CIFAR-10 (10 classes) and export to ONNX."""

from __future__ import annotations

import argparse
import random
from pathlib import Path

import numpy as np
import onnx
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from torchvision.models import ResNet50_Weights, resnet50

random.seed(42)
np.random.seed(42)
torch.manual_seed(42)
torch.cuda.manual_seed(42)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False

NUM_CLASSES = 10
INPUT_SIZE = 224
BATCH_SIZE = 64
EPOCHS = 1
MODEL_DIR = Path(__file__).resolve().parent


def build_model(num_classes: int = NUM_CLASSES) -> nn.Module:
    weights = ResNet50_Weights.DEFAULT
    model = resnet50(weights=weights)
    in_features = model.fc.in_features
    model.fc = nn.Linear(in_features, num_classes)
    return model


def get_dataloaders(data_root: Path) -> tuple[DataLoader, DataLoader]:
    train_transform = transforms.Compose(
        [
            transforms.Resize((INPUT_SIZE, INPUT_SIZE)),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )
    eval_transform = transforms.Compose(
        [
            transforms.Resize((INPUT_SIZE, INPUT_SIZE)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )

    full_train = datasets.CIFAR10(
        root=str(data_root), train=True, download=True, transform=train_transform
    )
    full_test = datasets.CIFAR10(
        root=str(data_root), train=False, download=True, transform=eval_transform
    )

    # Use a 10-class subset: CIFAR-10 already has exactly 10 classes.
    train_loader = DataLoader(
        full_train,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=2,
        pin_memory=True,
        worker_init_fn=lambda w: np.random.seed(42),
        generator=torch.Generator().manual_seed(42),
    )
    test_loader = DataLoader(
        full_test, batch_size=BATCH_SIZE, shuffle=False, num_workers=2, pin_memory=True
    )
    return train_loader, test_loader


def fine_tune(model: nn.Module, train_loader: DataLoader, device: torch.device) -> None:
    model.train()
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=1e-4)

    for epoch in range(EPOCHS):
        running_loss = 0.0
        correct = 0
        total = 0
        for inputs, labels in train_loader:
            inputs, labels = inputs.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * inputs.size(0)
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()

        epoch_loss = running_loss / total
        epoch_acc = 100.0 * correct / total
        print(f"Epoch {epoch + 1}/{EPOCHS} - loss: {epoch_loss:.4f} - acc: {epoch_acc:.2f}%")


@torch.no_grad()
def evaluate(model: nn.Module, test_loader: DataLoader, device: torch.device) -> float:
    model.eval()
    correct = 0
    total = 0
    for images, labels in test_loader:
        images, labels = images.to(device), labels.to(device)
        outputs = model(images)
        _, predicted = outputs.max(1)
        total += labels.size(0)
        correct += predicted.eq(labels).sum().item()
    accuracy = 100.0 * correct / total
    print(f"Test accuracy: {accuracy:.2f}%")
    return accuracy


def export_onnx(model: nn.Module, onnx_path: Path) -> None:
    model.eval()
    dummy_input = torch.randn(1, 3, INPUT_SIZE, INPUT_SIZE)

    torch.onnx.export(
        model,
        dummy_input,
        str(onnx_path),
        opset_version=17,
        input_names=["input"],
        output_names=["output"],
        dynamic_axes=None,
    )

    onnx_model = onnx.load(str(onnx_path))
    onnx.checker.check_model(onnx_model)

    for inp in onnx_model.graph.input:
        shape = [d.dim_value for d in inp.type.tensor_type.shape.dim]
        print(f"ONNX input '{inp.name}' shape: {shape}")

    for out in onnx_model.graph.output:
        shape = [d.dim_value for d in out.type.tensor_type.shape.dim]
        print(f"ONNX output '{out.name}' shape: {shape}")

    print(f"ONNX model verified and saved to {onnx_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Train ResNet-50 and export ONNX")
    parser.add_argument("--data-root", type=Path, default=MODEL_DIR / "data")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    model = build_model(NUM_CLASSES)
    model = model.to(device)
    train_loader, test_loader = get_dataloaders(args.data_root)

    fine_tune(model, train_loader, device)
    evaluate(model, test_loader, device)

    weights_path = MODEL_DIR / "resnet50.pth"
    onnx_path = MODEL_DIR / "resnet50.onnx"

    torch.save({"model_state_dict": model.state_dict(), "num_classes": NUM_CLASSES}, weights_path)
    print(f"Saved PyTorch weights to {weights_path}")

    export_onnx(model.cpu(), onnx_path)


if __name__ == "__main__":
    main()
