#!/usr/bin/env python3
"""Quantize ONNX and build a TensorRT engine."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import onnx
import tensorrt as trt
from onnxruntime.quantization import CalibrationDataReader, QuantFormat, QuantType, quantize_static
from PIL import Image

MODEL_DIR = Path(__file__).resolve().parent
ONNX_PATH = MODEL_DIR / "resnet50.onnx"
QUANTIZED_ONNX_PATH = MODEL_DIR / "resnet50_quantized.onnx"
INT8_ENGINE_PATH = MODEL_DIR / "resnet50_int8.engine"
FP16_ENGINE_PATH = MODEL_DIR / "resnet50_fp16.engine"
DEFAULT_ENGINE_PATH = MODEL_DIR / "resnet50.engine"
CALIB_DIR = MODEL_DIR / "calibration_data"

TRT_LOGGER = trt.Logger(trt.Logger.WARNING)

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
INPUT_H = 224
INPUT_W = 224


def preprocess_image(image_path: Path) -> np.ndarray:
    img = Image.open(image_path).convert("RGB")
    img = img.resize((INPUT_W, INPUT_H), Image.BILINEAR)
    arr = np.asarray(img, dtype=np.float32) / 255.0
    arr = (arr - IMAGENET_MEAN) / IMAGENET_STD
    arr = arr.transpose(2, 0, 1)  # CHW
    return np.ascontiguousarray(arr[np.newaxis, ...], dtype=np.float32)


class ImageNetCalibrationDataReader(CalibrationDataReader):
    """ONNX Runtime calibration reader using real images from calibration_data/."""

    def __init__(self, image_dir: Path) -> None:
        extensions = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
        self.image_paths = sorted(p for p in image_dir.iterdir() if p.suffix.lower() in extensions)
        if not self.image_paths:
            raise FileNotFoundError(
                f"No calibration images found in {image_dir}. "
                "Run setup.sh to download calibration data."
            )
        self.current_index = 0

    def get_next(self) -> dict[str, np.ndarray] | None:
        if self.current_index >= len(self.image_paths):
            return None
        image = preprocess_image(self.image_paths[self.current_index])
        self.current_index += 1
        return {"input": image}


def quantize_onnx(onnx_path: Path, quantized_path: Path, calib_dir: Path) -> None:
    reader = ImageNetCalibrationDataReader(calib_dir)
    print("Running ONNX Runtime static INT8 quantization with real calibration images...")
    quantize_static(
        model_input=str(onnx_path),
        model_output=str(quantized_path),
        calibration_data_reader=reader,
        quant_format=QuantFormat.QDQ,
        activation_type=QuantType.QInt8,
        weight_type=QuantType.QInt8,
        extra_options={
            # Keep bias in FP32; TRT rejects int32 DequantizeLinear on bias inputs.
            "QuantizeBias": False,
            # TRT 11 QDQ importer requires symmetric quantization (zero_point == 0).
            "ActivationSymmetric": True,
            "WeightSymmetric": True,
        },
    )

    onnx.checker.check_model(onnx.load(str(quantized_path)))
    print(f"Quantized ONNX saved to {quantized_path}")


def build_engine(
    onnx_path: Path,
    engine_path: Path,
    *,
    precision: str,
) -> None:
    if not onnx_path.exists():
        raise FileNotFoundError(f"ONNX model not found: {onnx_path}")

    builder = trt.Builder(TRT_LOGGER)
    trt_major = int(trt.__version__.split(".", 1)[0])
    network_flags = (
        0 if trt_major >= 10 else 1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH)
    )

    network = builder.create_network(network_flags)
    parser = trt.OnnxParser(network, TRT_LOGGER)

    with open(onnx_path, "rb") as model_file:
        if not parser.parse(model_file.read()):
            for i in range(parser.num_errors):
                print(parser.get_error(i))
            raise RuntimeError("Failed to parse ONNX model")

    config = builder.create_builder_config()
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 2 * (1024**3))

    if precision == "fp16" and hasattr(trt, "BuilderFlag") and hasattr(trt.BuilderFlag, "FP16"):
        config.set_flag(trt.BuilderFlag.FP16)

    label = "INT8 Q/DQ" if precision == "int8" else "FP16"
    print(f"Building {label} TensorRT engine (this may take several minutes)...")
    start = time.time()
    serialized = builder.build_serialized_network(network, config)
    if serialized is None:
        raise RuntimeError(f"TensorRT {label} engine build failed")

    build_time = time.time() - start
    engine_path.write_bytes(bytes(serialized))
    size_mb = engine_path.stat().st_size / (1024 * 1024)

    print(f"Engine saved to {engine_path}")
    print(f"Build time: {build_time:.1f}s")
    print(f"Engine size: {size_mb:.2f} MB")


def publish_default_engine(source_engine: Path) -> None:
    DEFAULT_ENGINE_PATH.write_bytes(source_engine.read_bytes())
    print(f"Default server engine symlinked to {DEFAULT_ENGINE_PATH}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Quantize ONNX and build a TensorRT engine")
    parser.add_argument(
        "--precision",
        choices=("auto", "int8", "fp16"),
        default="auto",
        help="Engine precision. auto tries INT8 first, then falls back to FP16 on TRT 11.",
    )
    parser.add_argument(
        "--skip-quantize",
        action="store_true",
        help="Skip ONNX Runtime quantization and build INT8 engine from existing resnet50_quantized.onnx",
    )
    parser.add_argument(
        "--force-quantize",
        action="store_true",
        help="Re-run ONNX quantization even when resnet50_quantized.onnx already exists",
    )
    args = parser.parse_args()

    if not ONNX_PATH.exists():
        raise FileNotFoundError(f"ONNX model not found: {ONNX_PATH}")

    if args.precision in ("auto", "int8"):
        if args.skip_quantize:
            if not QUANTIZED_ONNX_PATH.exists():
                raise FileNotFoundError(
                    f"Quantized ONNX not found: {QUANTIZED_ONNX_PATH}. Run without --skip-quantize first."
                )
            print(f"Skipping quantization, using {QUANTIZED_ONNX_PATH}")
        elif args.force_quantize or not QUANTIZED_ONNX_PATH.exists():
            quantize_onnx(ONNX_PATH, QUANTIZED_ONNX_PATH, CALIB_DIR)
        else:
            print(f"Using existing quantized ONNX at {QUANTIZED_ONNX_PATH}")

        try:
            build_engine(QUANTIZED_ONNX_PATH, INT8_ENGINE_PATH, precision="int8")
            publish_default_engine(INT8_ENGINE_PATH)
            return
        except RuntimeError as exc:
            if args.precision == "int8":
                raise
            print(f"INT8 engine build failed: {exc}")
            print("Falling back to FP16 engine build from resnet50.onnx...")

    build_engine(ONNX_PATH, FP16_ENGINE_PATH, precision="fp16")
    publish_default_engine(FP16_ENGINE_PATH)


if __name__ == "__main__":
    main()
