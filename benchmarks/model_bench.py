#!/usr/bin/env python3
"""
model_bench.py — Fase 2: Benchmark de modelos reales en Hailo-8L NPU vs CPU.

Benchmarkea modelos del Hailo Model Zoo (pre-compilados) y modelos custom
(compilados con DFC) midiendo latencia, throughput, TOPS y accuracy proxy.

Uso:
    python benchmarks/model_bench.py [--hef-dir models/real/hef]
                                     [--onnx-dir models/real/onnx]
                                     [--output results/models/]
                                     [--warmup 10] [--iterations 100]
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from benchmarks.common import (
    PROJECT_ROOT,
    benchmark_latency,
    compute_tops,
    get_cpu_runner,
    get_npu_runner,
    hailo_device_available,
    print_results_table,
    save_results_csv,
    save_results_json,
)

MODELS_DIR = PROJECT_ROOT / "models" / "real"
HEF_DIR = MODELS_DIR / "hef"
ONNX_DIR = MODELS_DIR / "onnx"
RESULTS_DIR = PROJECT_ROOT / "results" / "models"
HAILO_8L_TOPS = 13.0

# ---------------------------------------------------------------------------
# Model registry: known models with their metadata
# ---------------------------------------------------------------------------

MODEL_REGISTRY = {
    # ---- System HEFs (hailo-models package, H8L) ----
    "resnet_v1_50_h8l": {
        "task": "classification",
        "input_shape": [1, 3, 224, 224],
        "input_dtype": "uint8",
        "source": "system_hef",
        "estimated_gflops": 7.7,
    },
    "yolov6n_h8l": {
        "task": "object_detection",
        "input_shape": [1, 3, 640, 640],
        "input_dtype": "uint8",
        "source": "system_hef",
        "estimated_gflops": 11.1,
    },
    "yolov8s_h8l": {
        "task": "object_detection",
        "input_shape": [1, 3, 640, 640],
        "input_dtype": "uint8",
        "source": "system_hef",
        "estimated_gflops": 28.6,
    },
    "yolox_s_leaky_h8l_rpi": {
        "task": "object_detection",
        "input_shape": [1, 3, 640, 640],
        "input_dtype": "uint8",
        "source": "system_hef",
        "estimated_gflops": 26.8,
    },
    "yolov5s_personface_h8l": {
        "task": "face_detection",
        "input_shape": [1, 3, 640, 640],
        "input_dtype": "uint8",
        "source": "system_hef",
        "estimated_gflops": 16.5,
    },
    "yolov5n_seg_h8l_mz": {
        "task": "instance_segmentation",
        "input_shape": [1, 3, 640, 640],
        "input_dtype": "uint8",
        "source": "system_hef",
        "estimated_gflops": 7.1,
    },
    "yolov8s_pose_h8l_pi": {
        "task": "pose_estimation",
        "input_shape": [1, 3, 640, 640],
        "input_dtype": "uint8",
        "source": "system_hef",
        "estimated_gflops": 28.6,
    },
    "scrfd_2.5g_h8l": {
        "task": "face_detection",
        "input_shape": [1, 3, 640, 640],
        "input_dtype": "uint8",
        "source": "system_hef",
        "estimated_gflops": 2.5,
    },
}


def generate_model_input(model_info: dict) -> np.ndarray:
    """Generate appropriate dummy input for a model."""
    input_shape = model_info["input_shape"]
    dtype = model_info.get("input_dtype", "float32")

    if isinstance(input_shape, dict):
        # Multi-input model — return first input for simplicity
        first_shape = list(input_shape.values())[0]
        if dtype == "float32":
            return np.random.randn(*first_shape).astype(np.float32)
        return np.random.randint(0, 256, first_shape).astype(np.uint8)

    if dtype == "int64":
        return np.random.randint(0, 1000, input_shape).astype(np.int64)
    elif dtype == "uint8":
        return np.random.randint(0, 256, input_shape).astype(np.uint8)
    else:
        return np.random.randn(*input_shape).astype(np.float32)


def benchmark_model(name: str, model_info: dict, hef_dir: Path, onnx_dir: Path,
                    warmup: int, iterations: int, has_hailo: bool) -> dict:
    """Benchmark a single model on both NPU and CPU."""
    hef_path = hef_dir / f"{name}.hef"
    onnx_path = onnx_dir / f"{name}.onnx"

    result = {
        "model": name,
        "task": model_info["task"],
        "source": model_info["source"],
        "input_shape": str(model_info["input_shape"]),
        "estimated_gflops": model_info["estimated_gflops"],
        "has_hef": hef_path.exists(),
        "has_onnx": onnx_path.exists(),
    }

    input_data = generate_model_input(model_info)

    # CPU benchmark
    if onnx_path.exists():
        print(f"  CPU benchmark ({iterations} iters)...", end=" ", flush=True)
        try:
            cpu_runner = get_cpu_runner(str(onnx_path))
            cpu_fn = lambda: cpu_runner(input_data if input_data.dtype == np.float32
                                         else input_data.astype(np.float32))
            cpu_stats = benchmark_latency(cpu_fn, warmup, iterations)
            result["cpu_mean_ms"] = cpu_stats["mean_ms"]
            result["cpu_median_ms"] = cpu_stats["median_ms"]
            result["cpu_p95_ms"] = cpu_stats["p95_ms"]
            result["cpu_fps"] = round(1000.0 / cpu_stats["mean_ms"], 1)
            print(f"{cpu_stats['mean_ms']:.2f} ms ({result['cpu_fps']} FPS)")
        except Exception as e:
            print(f"FAILED: {e}")
            result["cpu_mean_ms"] = -1
            result["cpu_fps"] = -1
    else:
        print(f"  CPU: ONNX not available")
        result["cpu_mean_ms"] = -1
        result["cpu_fps"] = -1

    # NPU benchmark
    if has_hailo and hef_path.exists():
        print(f"  NPU benchmark ({iterations} iters)...", end=" ", flush=True)
        try:
            npu_runner = get_npu_runner(str(hef_path))
            if npu_runner:
                # Runner generates its own input matching HEF expectations
                npu_fn = lambda: npu_runner()
                npu_stats = benchmark_latency(npu_fn, warmup, iterations)
                result["npu_mean_ms"] = npu_stats["mean_ms"]
                result["npu_median_ms"] = npu_stats["median_ms"]
                result["npu_p95_ms"] = npu_stats["p95_ms"]
                result["npu_fps"] = round(1000.0 / npu_stats["mean_ms"], 1)
                print(f"{npu_stats['mean_ms']:.2f} ms ({result['npu_fps']} FPS)")
                npu_runner.close()
                import gc; gc.collect()
                import time; time.sleep(0.3)
            else:
                print("runner creation failed")
                result["npu_mean_ms"] = -1
                result["npu_fps"] = -1
        except Exception as e:
            print(f"FAILED: {e}")
            result["npu_mean_ms"] = -1
            result["npu_fps"] = -1
    else:
        reason = "no Hailo device" if not has_hailo else "HEF not available"
        print(f"  NPU: {reason}")
        result["npu_mean_ms"] = -1
        result["npu_fps"] = -1

    # Derived metrics
    if result.get("cpu_mean_ms", -1) > 0 and result.get("npu_mean_ms", -1) > 0:
        result["speedup"] = round(result["cpu_mean_ms"] / result["npu_mean_ms"], 2)
    else:
        result["speedup"] = -1

    gflops = model_info["estimated_gflops"]
    flops = gflops * 1e9
    if result.get("npu_mean_ms", -1) > 0:
        result["npu_tops"] = round(compute_tops(flops, result["npu_mean_ms"]), 4)
        result["npu_utilization_pct"] = round(result["npu_tops"] / HAILO_8L_TOPS * 100, 2)
    else:
        result["npu_tops"] = -1
        result["npu_utilization_pct"] = -1

    if result.get("npu_mean_ms", -1) > 0:
        result["hef_size_mb"] = round(hef_path.stat().st_size / (1024 * 1024), 2)
    else:
        result["hef_size_mb"] = -1

    return result


def main():
    parser = argparse.ArgumentParser(description="Benchmark real models on Hailo-8L vs CPU")
    parser.add_argument("--hef-dir", type=Path, default=HEF_DIR)
    parser.add_argument("--onnx-dir", type=Path, default=ONNX_DIR)
    parser.add_argument("--output", type=Path, default=RESULTS_DIR)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--iterations", type=int, default=100)
    parser.add_argument("--models", nargs="*", default=None,
                        help="Specific models to benchmark (default: all)")
    args = parser.parse_args()

    has_hailo = hailo_device_available()

    print("=" * 60)
    print(" Hailo-8L Model Benchmark — Fase 2")
    print("=" * 60)
    print(f"  HEF dir:     {args.hef_dir}")
    print(f"  ONNX dir:    {args.onnx_dir}")
    print(f"  Output:      {args.output}")
    print(f"  Warmup:      {args.warmup}")
    print(f"  Iterations:  {args.iterations}")
    print(f"  Hailo:       {'available' if has_hailo else 'NOT available'}")
    print()

    # Select models
    if args.models:
        models_to_bench = {k: v for k, v in MODEL_REGISTRY.items() if k in args.models}
    else:
        models_to_bench = MODEL_REGISTRY

    # Also load custom manifest if available
    custom_manifest = MODELS_DIR / "custom_model_manifest.json"
    if custom_manifest.exists():
        with open(custom_manifest) as f:
            for m in json.load(f):
                if "error" not in m and m.get("name") not in models_to_bench:
                    # Already in registry
                    pass

    results = []
    total = len(models_to_bench)

    for i, (name, info) in enumerate(models_to_bench.items(), 1):
        print(f"\n[{i}/{total}] {name} ({info['task']})")
        print(f"  Source: {info['source']}")

        result = benchmark_model(name, info, args.hef_dir, args.onnx_dir,
                                  args.warmup, args.iterations, has_hailo)
        results.append(result)

    # Save results
    args.output.mkdir(parents=True, exist_ok=True)
    save_results_csv(results, args.output / "model_results.csv")
    save_results_json(results, args.output / "model_results.json")

    # Summary table
    summary = [
        {
            "Model": r["model"],
            "Task": r["task"],
            "Source": r["source"],
            "CPU FPS": r["cpu_fps"] if r["cpu_fps"] > 0 else "N/A",
            "NPU FPS": r["npu_fps"] if r["npu_fps"] > 0 else "N/A",
            "Speedup": f"{r['speedup']:.1f}x" if r["speedup"] > 0 else "N/A",
            "NPU TOPS": r["npu_tops"] if r["npu_tops"] > 0 else "N/A",
            "Util %": f"{r['npu_utilization_pct']:.1f}" if r["npu_utilization_pct"] > 0 else "N/A",
        }
        for r in results
    ]
    print()
    print_results_table(summary, "Model Benchmark Results")

    # Availability summary
    with_hef = sum(1 for r in results if r["has_hef"])
    with_onnx = sum(1 for r in results if r["has_onnx"])
    benchmarked_npu = sum(1 for r in results if r.get("npu_mean_ms", -1) > 0)
    benchmarked_cpu = sum(1 for r in results if r.get("cpu_mean_ms", -1) > 0)

    print(f"\nAvailability: {with_hef}/{total} HEF, {with_onnx}/{total} ONNX")
    print(f"Benchmarked: {benchmarked_npu}/{total} NPU, {benchmarked_cpu}/{total} CPU")


if __name__ == "__main__":
    main()
