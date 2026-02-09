#!/usr/bin/env python3
"""
operator_bench.py — Fase 1: Benchmark de operadores individuales en Hailo-8L NPU vs CPU.

Toma los modelos ONNX sintéticos generados por generate_operators.py, los ejecuta
tanto en NPU (via HEF) como en CPU (via ONNX Runtime), y genera un reporte comparativo.

Uso:
    python benchmarks/operator_bench.py [--onnx-dir models/synthetic/onnx]
                                        [--hef-dir models/synthetic/hef]
                                        [--output results/operators/]
                                        [--warmup 10] [--iterations 100]
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from benchmarks.common import (
    PROJECT_ROOT,
    Timer,
    benchmark_latency,
    compute_tops,
    estimate_ops,
    get_cpu_runner,
    get_npu_runner,
    hailo_device_available,
    print_results_table,
    save_results_csv,
    save_results_json,
)

SYNTHETIC_DIR = PROJECT_ROOT / "models" / "synthetic"
ONNX_DIR = SYNTHETIC_DIR / "onnx"
HEF_DIR = SYNTHETIC_DIR / "hef"
MANIFEST_PATH = SYNTHETIC_DIR / "operator_manifest.json"
RESULTS_DIR = PROJECT_ROOT / "results" / "operators"

HAILO_8L_TOPS = 13.0


def generate_input(input_shape, dtype=np.float32) -> np.ndarray:
    """Generate random input data matching the operator's input shape."""
    if isinstance(input_shape[0], list):
        # Multi-input (e.g., Concat)
        return [np.random.randn(*s).astype(dtype) for s in input_shape]
    return np.random.randn(*input_shape).astype(dtype)


def bench_cpu(onnx_path: str, input_data: np.ndarray,
              warmup: int = 10, iterations: int = 100) -> dict:
    """Benchmark an operator on CPU via ONNX Runtime."""
    runner = get_cpu_runner(onnx_path)

    if isinstance(input_data, list):
        fn = lambda: runner(input_data[0])  # Simplify for multi-input
    else:
        fn = lambda: runner(input_data)

    return benchmark_latency(fn, warmup=warmup, iterations=iterations)


def bench_npu(hef_path: str, input_data: np.ndarray,
              warmup: int = 10, iterations: int = 100) -> dict | None:
    """Benchmark an operator on Hailo NPU via HEF."""
    runner = get_npu_runner(hef_path)
    if runner is None:
        return None

    # NPU typically expects uint8 input
    if input_data.dtype == np.float32:
        # Quantize to uint8 range [0, 255]
        data_min = input_data.min()
        data_max = input_data.max()
        if data_max > data_min:
            input_uint8 = ((input_data - data_min) / (data_max - data_min) * 255).astype(np.uint8)
        else:
            input_uint8 = np.zeros_like(input_data, dtype=np.uint8)
    else:
        input_uint8 = input_data

    fn = lambda: runner(input_uint8)

    try:
        return benchmark_latency(fn, warmup=warmup, iterations=iterations)
    except Exception as e:
        print(f"  [WARN] NPU benchmark failed: {e}")
        return None


def run_operator_benchmark(manifest: list[dict], onnx_dir: Path, hef_dir: Path,
                           warmup: int, iterations: int) -> list[dict]:
    """Run benchmarks for all operators in the manifest."""
    results = []
    has_hailo = hailo_device_available()

    if not has_hailo:
        print("[WARN] Hailo device not available. Running CPU-only benchmarks.")
    print()

    for i, op_meta in enumerate(manifest):
        name = op_meta.get("name", "unknown")
        if "error" in op_meta:
            print(f"[{i+1}/{len(manifest)}] SKIP {name} (generation failed)")
            continue

        print(f"[{i+1}/{len(manifest)}] Benchmarking: {name}")

        onnx_path = onnx_dir / f"{name}.onnx"
        hef_path = hef_dir / f"{name}.hef"

        if not onnx_path.exists():
            print(f"  [SKIP] ONNX not found: {onnx_path}")
            continue

        # Generate input
        input_shape = op_meta.get("input_shape", [1, 3, 224, 224])
        input_data = generate_input(input_shape)

        # CPU benchmark
        print(f"  CPU ({iterations} iters)...", end=" ", flush=True)
        try:
            cpu_stats = bench_cpu(str(onnx_path), input_data, warmup, iterations)
            print(f"{cpu_stats['mean_ms']:.3f} ms")
        except Exception as e:
            print(f"FAILED: {e}")
            cpu_stats = {"mean_ms": -1}

        # NPU benchmark
        npu_stats = None
        compiles_to_npu = hef_path.exists()
        if has_hailo and compiles_to_npu:
            print(f"  NPU ({iterations} iters)...", end=" ", flush=True)
            npu_stats = bench_npu(str(hef_path), input_data, warmup, iterations)
            if npu_stats:
                print(f"{npu_stats['mean_ms']:.3f} ms")
            else:
                print("FAILED")

        # Compute derived metrics
        flops = estimate_ops(op_meta)
        cpu_tops = compute_tops(flops, cpu_stats["mean_ms"]) if cpu_stats["mean_ms"] > 0 else 0
        npu_tops = compute_tops(flops, npu_stats["mean_ms"]) if npu_stats and npu_stats["mean_ms"] > 0 else 0
        speedup = (cpu_stats["mean_ms"] / npu_stats["mean_ms"]) if npu_stats and npu_stats["mean_ms"] > 0 and cpu_stats["mean_ms"] > 0 else 0

        result = {
            "operator": name,
            "op_type": op_meta.get("op_type", ""),
            "input_shape": str(input_shape),
            "compiles_to_npu": compiles_to_npu,
            "hef_size_bytes": hef_path.stat().st_size if compiles_to_npu else 0,
            "cpu_mean_ms": cpu_stats.get("mean_ms", -1),
            "cpu_median_ms": cpu_stats.get("median_ms", -1),
            "cpu_std_ms": cpu_stats.get("std_ms", -1),
            "cpu_p95_ms": cpu_stats.get("p95_ms", -1),
            "npu_mean_ms": npu_stats["mean_ms"] if npu_stats else -1,
            "npu_median_ms": npu_stats["median_ms"] if npu_stats else -1,
            "npu_std_ms": npu_stats["std_ms"] if npu_stats else -1,
            "npu_p95_ms": npu_stats["p95_ms"] if npu_stats else -1,
            "speedup": round(speedup, 2),
            "estimated_flops": flops,
            "cpu_tops": round(cpu_tops, 6),
            "npu_tops": round(npu_tops, 6),
            "npu_utilization_pct": round(npu_tops / HAILO_8L_TOPS * 100, 2) if npu_tops > 0 else 0,
            "tops_theoretical": HAILO_8L_TOPS,
        }

        # Add operator-specific params
        result["params"] = json.dumps(op_meta.get("params", {}))
        results.append(result)
        print()

    return results


def main():
    parser = argparse.ArgumentParser(description="Benchmark synthetic operators on Hailo-8L vs CPU")
    parser.add_argument("--onnx-dir", type=Path, default=ONNX_DIR)
    parser.add_argument("--hef-dir", type=Path, default=HEF_DIR)
    parser.add_argument("--output", type=Path, default=RESULTS_DIR)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--iterations", type=int, default=100)
    parser.add_argument("--manifest", type=Path, default=MANIFEST_PATH)
    args = parser.parse_args()

    print("=" * 60)
    print(" Hailo-8L Operator Benchmark — Fase 1")
    print("=" * 60)
    print(f"  ONNX dir:    {args.onnx_dir}")
    print(f"  HEF dir:     {args.hef_dir}")
    print(f"  Output:      {args.output}")
    print(f"  Warmup:      {args.warmup}")
    print(f"  Iterations:  {args.iterations}")
    print(f"  Hailo available: {hailo_device_available()}")
    print()

    # Load manifest
    if args.manifest.exists():
        with open(args.manifest) as f:
            manifest = json.load(f)
        print(f"Loaded manifest with {len(manifest)} operators")
    else:
        print(f"[ERROR] Manifest not found: {args.manifest}")
        print("  Run first: python models/synthetic/generate_operators.py")
        sys.exit(1)

    # Run benchmarks
    results = run_operator_benchmark(
        manifest, args.onnx_dir, args.hef_dir,
        args.warmup, args.iterations,
    )

    # Save results
    args.output.mkdir(parents=True, exist_ok=True)
    save_results_csv(results, args.output / "operator_results.csv")
    save_results_json(results, args.output / "operator_results.json")

    # Print summary table
    summary = [
        {
            "Operator": r["operator"],
            "NPU?": "Yes" if r["compiles_to_npu"] else "No",
            "CPU (ms)": f"{r['cpu_mean_ms']:.3f}" if r["cpu_mean_ms"] > 0 else "N/A",
            "NPU (ms)": f"{r['npu_mean_ms']:.3f}" if r["npu_mean_ms"] > 0 else "N/A",
            "Speedup": f"{r['speedup']:.1f}x" if r["speedup"] > 0 else "N/A",
            "NPU TOPS": f"{r['npu_tops']:.4f}" if r["npu_tops"] > 0 else "N/A",
            "Util %": f"{r['npu_utilization_pct']:.1f}%" if r["npu_utilization_pct"] > 0 else "N/A",
        }
        for r in results
    ]
    print_results_table(summary, "Operator Benchmark Results")

    # Summary stats
    compiled = sum(1 for r in results if r["compiles_to_npu"])
    total = len(results)
    print(f"\nSummary: {compiled}/{total} operators compile to NPU")
    if compiled > 0:
        avg_speedup = np.mean([r["speedup"] for r in results if r["speedup"] > 0])
        avg_tops = np.mean([r["npu_tops"] for r in results if r["npu_tops"] > 0])
        avg_util = np.mean([r["npu_utilization_pct"] for r in results if r["npu_utilization_pct"] > 0])
        print(f"Average speedup: {avg_speedup:.1f}x")
        print(f"Average NPU TOPS: {avg_tops:.4f} / {HAILO_8L_TOPS}")
        print(f"Average utilization: {avg_util:.1f}%")


if __name__ == "__main__":
    main()
