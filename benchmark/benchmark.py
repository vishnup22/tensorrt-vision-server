#!/usr/bin/env python3
"""Benchmark PyTorch baseline vs TensorRT FP16 inference server.

Latency / FPS methodology — pure model inference, preprocessing excluded:
  PyTorch  — times model(tensor) + torch.cuda.synchronize() per image.
             100 images preprocessed once before the timing loop.
  TensorRT — POSTs pre-preprocessed float32 tensor bytes to POST /predict_raw.
             Reports latency_ms from the server response: engine.infer() time
             only, no HTTP or data-transfer overhead.

Memory methodology:
  PyTorch  — torch.cuda.max_memory_allocated() after model.to(device) +
             one forward pass.  Process-isolated via PyTorch allocator;
             excludes CUDA runtime context overhead (~150 MB).
  TensorRT — NVML nvmlDeviceGetComputeRunningProcesses() filtered to the
             server PID (from GET /memory).  Process-isolated; includes CUDA
             runtime context, engine weights, and inference buffers.
             Subtract ~150 MB for a like-for-like weight comparison.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pynvml
import requests
import seaborn as sns
import torch
import torch.nn as nn
from tabulate import tabulate
from torchvision.models import resnet50

BENCHMARK_DIR = Path(__file__).resolve().parent
PROJECT_DIR = BENCHMARK_DIR.parent
MODEL_DIR = PROJECT_DIR / "model"
PLOTS_DIR = BENCHMARK_DIR / "plots"
RESULTS_PATH = BENCHMARK_DIR / "results.json"

NUM_IMAGES = 100
INPUT_SIZE = 224
PREDICT_RAW_URL = "http://127.0.0.1:8080/predict_raw"
HEALTH_URL = "http://127.0.0.1:8080/health"
MEMORY_URL = "http://127.0.0.1:8080/memory"
WARMUP_RUNS = 10


# ---------------------------------------------------------------------------
# Image generation & preprocessing
# ---------------------------------------------------------------------------


def generate_test_images(count: int) -> list[np.ndarray]:
    rng = np.random.default_rng(42)
    return [
        rng.integers(0, 256, size=(INPUT_SIZE, INPUT_SIZE, 3), dtype=np.uint8) for _ in range(count)
    ]


def preprocess_all(images: list[np.ndarray], device: torch.device) -> list[torch.Tensor]:
    """Preprocess all images into GPU tensors once, before any timing loop."""
    mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)
    tensors = []
    for img in images:
        t = torch.from_numpy(img).permute(2, 0, 1).float().div(255.0).unsqueeze(0).to(device)
        tensors.append((t - mean) / std)
    return tensors


def tensors_to_bytes(tensors: list[torch.Tensor]) -> list[bytes]:
    """Serialize GPU tensors to float32 bytes for POST /predict_raw."""
    return [t.contiguous().cpu().numpy().astype(np.float32).tobytes() for t in tensors]


# ---------------------------------------------------------------------------
# Memory measurement
# ---------------------------------------------------------------------------


def measure_pytorch_memory(device: torch.device) -> tuple[nn.Module, float]:
    """Load model from CPU; return (model_on_device, peak_gpu_mb).

    Reset peak stats AFTER model.to(device) so max_memory_allocated() captures
    model weights (the baseline at reset time) plus peak activation memory
    during one forward pass — i.e. the full inference footprint.
    """
    checkpoint = torch.load(MODEL_DIR / "resnet50.pth", map_location="cpu", weights_only=False)
    num_classes = checkpoint.get("num_classes", 10)
    model = resnet50(weights=None)
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    torch.cuda.empty_cache()
    model.to(device)
    torch.cuda.reset_peak_memory_stats(device)

    with torch.no_grad():
        dummy = torch.zeros(1, 3, INPUT_SIZE, INPUT_SIZE, device=device)
        _ = model(dummy)
    torch.cuda.synchronize()

    peak_mb = torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0)
    return model, peak_mb


def query_trt_memory_info() -> dict:
    """Fetch GET /memory from the TRT server.

    Returns server_pid, engine_file_mb, engine_memory_delta_mb.
    """
    resp = requests.get(MEMORY_URL, timeout=5)
    resp.raise_for_status()
    return resp.json()


def get_nvml_process_memory_mb(pid: int) -> tuple[float, str]:
    """Return (gpu_mb, source) for process <pid>.

    source is one of:
      'nvml'         — NVML per-process usedGpuMemory (ideal, process-isolated)
      'unavailable'  — process found but usedGpuMemory is None (WSL2 limitation)
      'not_found'    — PID not in NVML compute process list
    """
    pynvml.nvmlInit()
    try:
        handle = pynvml.nvmlDeviceGetHandleByIndex(0)
        for proc in pynvml.nvmlDeviceGetComputeRunningProcesses(handle):
            if proc.pid == pid:
                if proc.usedGpuMemory is not None:
                    return proc.usedGpuMemory / (1024.0 * 1024.0), "nvml"
                return 0.0, "unavailable"
        return 0.0, "not_found"
    finally:
        pynvml.nvmlShutdown()


# ---------------------------------------------------------------------------
# Inference benchmarks
# ---------------------------------------------------------------------------


def benchmark_pytorch_inference(
    model: nn.Module,
    tensors: list[torch.Tensor],
    device: torch.device,
) -> dict:
    """Time model(tensor) + sync per image.  Preprocessing already done."""
    latencies_ms: list[float] = []

    with torch.no_grad():
        for _ in range(WARMUP_RUNS):
            _ = model(tensors[0])
        torch.cuda.synchronize()

        for tensor in tensors:
            t0 = time.perf_counter()
            _ = model(tensor)
            torch.cuda.synchronize()
            latencies_ms.append((time.perf_counter() - t0) * 1000.0)

    fps = len(tensors) / (sum(latencies_ms) / 1000.0)
    return {
        "fps": fps,
        "p50_latency_ms": percentile(latencies_ms, 50),
        "p95_latency_ms": percentile(latencies_ms, 95),
        "p99_latency_ms": percentile(latencies_ms, 99),
        "latencies_ms": latencies_ms,
    }


def measure_http_baseline(n: int = 20) -> float:
    """Average GET /health round-trip latency over n requests (ms)."""
    latencies = []
    for _ in range(n):
        t0 = time.perf_counter()
        requests.get(HEALTH_URL, timeout=5)
        latencies.append((time.perf_counter() - t0) * 1000.0)
    return sum(latencies) / len(latencies)


def benchmark_trt_inference(raw_bytes_list: list[bytes]) -> dict:
    """POST float32 tensor bytes to /predict_raw; use server-reported latency_ms.

    server latency_ms = engine.infer() time only — no HTTP, no data transfer.
    """
    requests.get(HEALTH_URL, timeout=5).raise_for_status()

    latencies_server_ms: list[float] = []
    latencies_roundtrip_ms: list[float] = []
    headers = {"Content-Type": "application/octet-stream"}

    for raw in raw_bytes_list[:WARMUP_RUNS]:
        requests.post(PREDICT_RAW_URL, data=raw, headers=headers, timeout=30)

    for raw in raw_bytes_list:
        t0 = time.perf_counter()
        resp = requests.post(PREDICT_RAW_URL, data=raw, headers=headers, timeout=30)
        t1 = time.perf_counter()
        resp.raise_for_status()
        latencies_server_ms.append(resp.json()["latency_ms"])
        latencies_roundtrip_ms.append((t1 - t0) * 1000.0)

    fps = len(raw_bytes_list) / (sum(latencies_server_ms) / 1000.0)
    return {
        "fps": fps,
        "p50_latency_ms": percentile(latencies_server_ms, 50),
        "p95_latency_ms": percentile(latencies_server_ms, 95),
        "p99_latency_ms": percentile(latencies_server_ms, 99),
        "latencies_ms": latencies_server_ms,
        "roundtrip_latencies_ms": latencies_roundtrip_ms,
    }


# ---------------------------------------------------------------------------
# Utilities
# ---------------------------------------------------------------------------


def percentile(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    sv = sorted(values)
    rank = (p / 100.0) * (len(sv) - 1)
    lo, hi = int(np.floor(rank)), int(np.ceil(rank))
    if lo == hi:
        return sv[lo]
    return sv[lo] * (1.0 - (rank - lo)) + sv[hi] * (rank - lo)


def resolve_trt_engine_path() -> Path:
    for candidate in (
        MODEL_DIR / "resnet50.engine",
        MODEL_DIR / "resnet50_fp16.engine",
        MODEL_DIR / "resnet50_int8.engine",
    ):
        if candidate.exists():
            return candidate
    return MODEL_DIR / "resnet50.engine"


def model_size_mb(path: Path) -> float:
    return path.stat().st_size / (1024 * 1024) if path.exists() else 0.0


# ---------------------------------------------------------------------------
# Output
# ---------------------------------------------------------------------------


def save_plots(pytorch_stats: dict, trt_stats: dict) -> None:
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid")

    labels = ["PyTorch Baseline", "TensorRT FP16"]

    plt.figure(figsize=(8, 5))
    sns.barplot(x=labels, y=[pytorch_stats["fps"], trt_stats["fps"]], palette="viridis")
    plt.ylabel("Inferences per Second")
    plt.title("Pure Inference Throughput (preprocessing excluded)")
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "fps_comparison.png", dpi=150)
    plt.close()

    plt.figure(figsize=(9, 5))
    plot_data: list[float] = []
    groups: list[str] = []
    for name, values in [
        ("PyTorch Baseline", pytorch_stats["latencies_ms"]),
        ("TensorRT FP16", trt_stats["latencies_ms"]),
    ]:
        plot_data.extend(values)
        groups.extend([name] * len(values))
    sns.violinplot(x=groups, y=plot_data, palette="muted")
    plt.ylabel("Inference Latency (ms)")
    plt.title("Pure Inference Latency Distribution (preprocessing excluded)")
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "latency_distribution.png", dpi=150)
    plt.close()

    plt.figure(figsize=(8, 5))
    sns.barplot(
        x=labels,
        y=[pytorch_stats["gpu_memory_mb"], trt_stats["gpu_memory_mb"]],
        palette="rocket",
    )
    plt.ylabel("GPU Memory (MB)")
    plt.title("GPU Memory Footprint")
    plt.figtext(
        0.5,
        -0.06,
        "PyTorch: torch.cuda.max_memory_allocated() — weights + activations, excl. CUDA context\n"
        "TensorRT: NVML per-process usedGpuMemory — incl. CUDA context (~150 MB), engine, buffers\n"
        "Subtract ~150 MB from TRT for like-for-like weight comparison",
        ha="center",
        fontsize=7.5,
        color="gray",
    )
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "memory_comparison.png", dpi=150, bbox_inches="tight")
    plt.close()


def print_summary(
    pytorch_stats: dict,
    trt_stats: dict,
    http_baseline_ms: float,
    trt_memory_info: dict,
) -> None:
    table = [
        ["FPS", f"{pytorch_stats['fps']:.2f}", f"{trt_stats['fps']:.2f}"],
        [
            "P50 Latency",
            f"{pytorch_stats['p50_latency_ms']:.2f} ms",
            f"{trt_stats['p50_latency_ms']:.2f} ms",
        ],
        [
            "P99 Latency",
            f"{pytorch_stats['p99_latency_ms']:.2f} ms",
            f"{trt_stats['p99_latency_ms']:.2f} ms",
        ],
        [
            "GPU Memory [1]",
            f"{pytorch_stats['gpu_memory_mb']:.1f} MB",
            f"{trt_stats['gpu_memory_mb']:.1f} MB",
        ],
        [
            "Model Size",
            f"{pytorch_stats['model_size_mb']:.2f} MB",
            f"{trt_stats['model_size_mb']:.2f} MB",
        ],
    ]
    print(
        tabulate(
            table,
            headers=[
                "Pure Inference Latency (preprocessing excluded)",
                "PyTorch Baseline",
                "TensorRT FP16",
            ],
            tablefmt="grid",
        )
    )
    print(f"\nHTTP loopback baseline (GET /health, 20 runs): {http_baseline_ms:.2f} ms")
    print(
        f"TRT server PID: {trt_memory_info['server_pid']} | "
        f"engine file: {trt_memory_info['engine_file_mb']:.1f} MB | "
        f"engine alloc delta: {trt_memory_info['engine_memory_delta_mb']:.1f} MB"
    )
    mem_source = trt_memory_info.get("mem_source", "unknown")
    trt_mem_note = (
        "NVML per-process usedGpuMemory (incl. CUDA context ~150 MB, engine, buffers)"
        if mem_source == "nvml"
        else "cudaMemGetInfo delta across engine constructor (WSL2: NVML usedGpuMemory unavailable)"
    )
    print(
        "\n[1] PyTorch: torch.cuda.max_memory_allocated() — model weights + peak activation memory"
        "\n           excludes CUDA runtime context overhead (~150 MB)"
        f"\n    TensorRT: {trt_mem_note}"
    )


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main() -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required for benchmarking")

    device = torch.device("cuda")

    # Preprocess all test images once — shared by both benchmark phases.
    print(f"Generating and preprocessing {NUM_IMAGES} test images...")
    images = generate_test_images(NUM_IMAGES)
    tensors = preprocess_all(images, device)
    raw_bytes = tensors_to_bytes(tensors)

    # --- Phase 1: PyTorch ---
    # torch.cuda API is process-isolated: unaffected by the TRT server.
    print("Measuring PyTorch GPU memory (torch.cuda.max_memory_allocated)...")
    model, pytorch_memory_mb = measure_pytorch_memory(device)

    print("Benchmarking PyTorch — pure forward pass, preprocessing excluded...")
    pytorch_stats = benchmark_pytorch_inference(model, tensors, device)
    pytorch_stats["gpu_memory_mb"] = pytorch_memory_mb
    pytorch_stats["model_size_mb"] = model_size_mb(MODEL_DIR / "resnet50.pth")

    # Free PyTorch GPU allocations before querying NVML.
    # Ensures the NVML process list for the Python process shows minimal usage,
    # so the TRT server PID reading is clean.
    del model
    torch.cuda.empty_cache()

    # --- Phase 2: TensorRT ---
    trt_engine_path = resolve_trt_engine_path()

    print("Querying TRT server memory info via GET /memory...")
    trt_memory_info = query_trt_memory_info()
    server_pid = trt_memory_info["server_pid"]

    print(f"Reading NVML per-process GPU memory for server PID {server_pid}...")
    trt_memory_mb, mem_source = get_nvml_process_memory_mb(server_pid)
    if mem_source == "nvml":
        print(f"  NVML per-process: {trt_memory_mb:.1f} MB")
    elif mem_source == "unavailable":
        # WSL2 virtualises the GPU; usedGpuMemory is None for all processes.
        # Fall back to the cudaMemGetInfo delta measured inside the server at
        # engine load time — a reliable device-side proxy on this platform.
        trt_memory_mb = trt_memory_info["engine_memory_delta_mb"]
        mem_source = "engine_delta"
        print(
            f"  NVML usedGpuMemory unavailable on WSL2; "
            f"using engine_memory_delta_mb: {trt_memory_mb:.1f} MB"
        )
    else:
        print(
            f"  WARNING: PID {server_pid} not found in NVML process list. "
            "Is the TRT server running with GPU inference active?"
        )
    trt_memory_info["mem_source"] = mem_source

    print("Measuring HTTP loopback baseline (GET /health × 20)...")
    http_baseline_ms = measure_http_baseline()
    print(f"  Baseline: {http_baseline_ms:.2f} ms")

    print("Benchmarking TensorRT — server-reported engine.infer() time via /predict_raw...")
    trt_stats = benchmark_trt_inference(raw_bytes)
    trt_stats["gpu_memory_mb"] = trt_memory_mb
    trt_stats["model_size_mb"] = model_size_mb(trt_engine_path)

    results = {
        "pytorch": {k: v for k, v in pytorch_stats.items() if "latencies" not in k},
        "tensorrt": {k: v for k, v in trt_stats.items() if "latencies" not in k},
        "http_baseline_ms": http_baseline_ms,
        "trt_memory_info": trt_memory_info,
        "num_images": NUM_IMAGES,
        "methodology": {
            "latency": (
                "Pure inference only. PyTorch: model(tensor)+sync. "
                "TensorRT: engine.infer() time from server response via /predict_raw. "
                "Both sides receive the same preprocessed float32 tensors."
            ),
            "memory_pytorch": (
                "torch.cuda.max_memory_allocated() after model.to(device) + one forward pass. "
                "Excludes CUDA runtime context overhead."
            ),
            "memory_tensorrt": (
                "NVML nvmlDeviceGetComputeRunningProcesses() for server PID. "
                "Process-isolated. Includes CUDA context (~150 MB), engine weights, buffers."
            ),
        },
    }
    RESULTS_PATH.write_text(json.dumps(results, indent=2))
    print(f"Saved results to {RESULTS_PATH}")

    save_plots(pytorch_stats, trt_stats)
    print_summary(pytorch_stats, trt_stats, http_baseline_ms, trt_memory_info)


if __name__ == "__main__":
    main()
