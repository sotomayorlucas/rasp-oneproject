#!/usr/bin/env python3
"""
batch_bench.py — Fase 3.2: Latencia vs batch size en Hailo-8L NPU y CPU.

Mide cómo escala la latencia y el throughput al variar el batch size.

Uso:
    python benchmarks/batch_bench.py [--model mobilenet_v2]
                                     [--batch-sizes 1,2,4,8,16,32]
                                     [--output results/profiling/]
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
    get_cpu_runner,
    get_npu_runner,
    hailo_device_available,
    print_results_table,
    save_results_csv,
    save_results_json,
)

MODELS_DIR = PROJECT_ROOT / "models" / "real"
RESULTS_DIR = PROJECT_ROOT / "results" / "profiling"

DEFAULT_MODEL = "mobilenet_v2"
DEFAULT_INPUT_SHAPE_CHW = [3, 224, 224]  # Without batch dim
DEFAULT_BATCH_SIZES = [1, 2, 4, 8, 16, 32]


def bench_batch_sizes(runner, input_shape_chw: list[int], batch_sizes: list[int],
                      warmup: int, iterations: int, backend: str,
                      dtype=np.float32) -> list[dict]:
    """Benchmark across different batch sizes."""
    results = []

    for bs in batch_sizes:
        input_shape = [bs] + input_shape_chw
        print(f"  Batch {bs:>3}...", end=" ", flush=True)

        try:
            input_data = np.random.randn(*input_shape).astype(dtype)
            fn = lambda data=input_data: runner(data)
            stats = benchmark_latency(fn, warmup=warmup, iterations=iterations)

            result = {
                "batch_size": bs,
                "backend": backend,
                "total_latency_ms": round(stats["mean_ms"], 3),
                "per_item_latency_ms": round(stats["mean_ms"] / bs, 3),
                "throughput_fps": round(bs * 1000.0 / stats["mean_ms"], 1),
                "latency_std_ms": round(stats["std_ms"], 3),
                "latency_p95_ms": round(stats["p95_ms"], 3),
                "latency_p99_ms": round(stats["p99_ms"], 3),
            }
            results.append(result)
            print(f"{stats['mean_ms']:.2f} ms total, "
                  f"{stats['mean_ms']/bs:.2f} ms/item, "
                  f"{result['throughput_fps']:.0f} FPS")

        except Exception as e:
            print(f"FAILED: {e}")
            results.append({
                "batch_size": bs, "backend": backend,
                "total_latency_ms": -1, "per_item_latency_ms": -1,
                "throughput_fps": -1, "error": str(e),
            })

    return results


def main():
    parser = argparse.ArgumentParser(description="Batch size vs latency benchmark")
    parser.add_argument("--model", type=str, default=DEFAULT_MODEL)
    parser.add_argument("--batch-sizes", type=str, default="1,2,4,8,16,32",
                        help="Comma-separated batch sizes")
    parser.add_argument("--hef-dir", type=Path, default=MODELS_DIR / "hef")
    parser.add_argument("--onnx-dir", type=Path, default=MODELS_DIR / "onnx")
    parser.add_argument("--output", type=Path, default=RESULTS_DIR)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--iterations", type=int, default=50)
    args = parser.parse_args()

    batch_sizes = [int(x) for x in args.batch_sizes.split(",")]

    print("=" * 60)
    print(" Batch Size vs Latency Benchmark — Fase 3.2")
    print("=" * 60)
    print(f"  Model:       {args.model}")
    print(f"  Batch sizes: {batch_sizes}")
    print(f"  Warmup:      {args.warmup}")
    print(f"  Iterations:  {args.iterations}")
    print()

    args.output.mkdir(parents=True, exist_ok=True)
    all_results = []

    # CPU benchmark
    onnx_path = args.onnx_dir / f"{args.model}.onnx"
    if onnx_path.exists():
        print("--- CPU ---")
        cpu_runner = get_cpu_runner(str(onnx_path))
        cpu_results = bench_batch_sizes(
            cpu_runner, DEFAULT_INPUT_SHAPE_CHW, batch_sizes,
            args.warmup, args.iterations, "cpu",
        )
        all_results.extend(cpu_results)
        print()

    # NPU benchmark
    hef_path = args.hef_dir / f"{args.model}.hef"
    if hef_path.exists() and hailo_device_available():
        print("--- NPU ---")
        npu_runner = get_npu_runner(str(hef_path))
        if npu_runner:
            npu_results = bench_batch_sizes(
                npu_runner, DEFAULT_INPUT_SHAPE_CHW, batch_sizes,
                args.warmup, args.iterations, "npu",
                dtype=np.uint8,
            )
            all_results.extend(npu_results)
    else:
        print("[SKIP] NPU: HEF not found or Hailo not available")

    # Save
    save_results_csv(all_results, args.output / f"batch_results_{args.model}.csv")
    save_results_json(all_results, args.output / f"batch_results_{args.model}.json")

    # Summary
    summary = [
        {
            "BS": r["batch_size"],
            "Backend": r["backend"],
            "Total (ms)": r["total_latency_ms"],
            "Per-item (ms)": r["per_item_latency_ms"],
            "FPS": r["throughput_fps"],
        }
        for r in all_results if r.get("total_latency_ms", -1) > 0
    ]
    print_results_table(summary, f"Batch Size Results — {args.model}")


if __name__ == "__main__":
    main()
