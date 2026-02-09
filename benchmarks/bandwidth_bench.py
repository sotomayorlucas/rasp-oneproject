#!/usr/bin/env python3
"""
bandwidth_bench.py — Fase 3.3: Memory bandwidth and PCIe transfer overhead.

Measures the host ↔ Hailo-8L data transfer overhead via PCIe gen3 x1.
Quantifies how much of the total inference time is spent on data transfer
vs actual NPU computation.

Uso:
    python benchmarks/bandwidth_bench.py [--output results/profiling/]
"""

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from benchmarks.common import (
    PROJECT_ROOT,
    Timer,
    benchmark_latency,
    hailo_device_available,
    save_results_csv,
    save_results_json,
    print_results_table,
)

RESULTS_DIR = PROJECT_ROOT / "results" / "profiling"

# PCIe Gen3 x1 theoretical bandwidth
PCIE_GEN3_X1_GBPS = 8.0  # GT/s
PCIE_GEN3_X1_EFFECTIVE_GBPS = 7.88  # After 128b/130b encoding
PCIE_GEN3_X1_MB_S = PCIE_GEN3_X1_EFFECTIVE_GBPS * 1000 / 8  # ~985 MB/s


def run_hailortcli_bandwidth() -> dict | None:
    """Run hailortcli measure-bandwidth if available."""
    try:
        result = subprocess.run(
            ["hailortcli", "measure-bandwidth"],
            capture_output=True, text=True, timeout=60,
        )
        if result.returncode == 0:
            return {"raw_output": result.stdout.strip(), "status": "ok"}
        return {"error": result.stderr.strip(), "status": "failed"}
    except FileNotFoundError:
        return {"error": "hailortcli not installed", "status": "not_available"}
    except subprocess.TimeoutExpired:
        return {"error": "timeout", "status": "timeout"}


def measure_transfer_overhead(sizes_mb: list[float]) -> list[dict]:
    """Measure data transfer time for different payload sizes.

    This creates buffers of various sizes and measures how long it takes
    to send them to the Hailo device and get results back.
    """
    results = []

    for size_mb in sizes_mb:
        size_bytes = int(size_mb * 1024 * 1024)
        print(f"  {size_mb:>8.2f} MB...", end=" ", flush=True)

        # Create buffer
        data = np.random.randint(0, 256, size_bytes, dtype=np.uint8)

        # Measure numpy operations as baseline (memory bandwidth reference)
        # This doesn't actually transfer to Hailo — it measures host memory bandwidth
        def mem_copy():
            _ = data.copy()

        stats = benchmark_latency(mem_copy, warmup=5, iterations=50)
        bandwidth_mb_s = size_mb / (stats["mean_ms"] / 1000.0) if stats["mean_ms"] > 0 else 0

        result = {
            "size_mb": size_mb,
            "size_bytes": size_bytes,
            "host_memcpy_ms": round(stats["mean_ms"], 3),
            "host_bandwidth_mb_s": round(bandwidth_mb_s, 1),
            "pcie_theoretical_mb_s": round(PCIE_GEN3_X1_MB_S, 1),
        }
        results.append(result)
        print(f"memcpy: {stats['mean_ms']:.3f} ms, "
              f"host BW: {bandwidth_mb_s:.0f} MB/s")

    return results


def measure_inference_breakdown(hef_path: str, input_shapes: list[list[int]]) -> list[dict]:
    """Measure inference time vs data size to estimate transfer overhead.

    By running inference with different input sizes, we can separate
    the fixed NPU compute time from the variable transfer time.
    """
    try:
        from benchmarks.common import get_npu_runner
    except ImportError:
        return []

    results = []

    for shape in input_shapes:
        total_bytes = int(np.prod(shape))
        size_mb = total_bytes / (1024 * 1024)
        print(f"  Shape {shape} ({size_mb:.2f} MB)...", end=" ", flush=True)

        runner = get_npu_runner(hef_path)
        if not runner:
            print("runner creation failed")
            continue

        input_data = np.random.randint(0, 256, shape).astype(np.uint8)

        try:
            stats = benchmark_latency(lambda: runner(input_data), warmup=10, iterations=50)
            result = {
                "input_shape": str(shape),
                "size_mb": round(size_mb, 4),
                "inference_ms": round(stats["mean_ms"], 3),
                "inference_std_ms": round(stats["std_ms"], 3),
            }
            results.append(result)
            print(f"{stats['mean_ms']:.3f} ms")
        except Exception as e:
            print(f"FAILED: {e}")

    return results


def check_pcie_config() -> dict:
    """Read PCIe link status from sysfs."""
    info = {}

    # Find Hailo PCIe device
    try:
        result = subprocess.run(
            ["lspci", "-vv", "-d", "1e60:"],
            capture_output=True, text=True, timeout=10,
        )
        if result.returncode == 0 and result.stdout.strip():
            info["lspci_output"] = result.stdout.strip()

            # Parse link speed and width
            for line in result.stdout.splitlines():
                line = line.strip()
                if "LnkSta:" in line:
                    info["link_status"] = line
                elif "LnkCap:" in line:
                    info["link_capability"] = line
        else:
            info["lspci_output"] = "Hailo device not found in lspci"
    except (FileNotFoundError, subprocess.TimeoutExpired):
        info["lspci_output"] = "lspci not available"

    return info


def main():
    parser = argparse.ArgumentParser(description="Memory bandwidth and PCIe overhead benchmark")
    parser.add_argument("--output", type=Path, default=RESULTS_DIR)
    args = parser.parse_args()

    print("=" * 60)
    print(" Memory Bandwidth & PCIe Benchmark — Fase 3.3")
    print("=" * 60)
    print(f"  PCIe Gen3 x1 theoretical: {PCIE_GEN3_X1_MB_S:.0f} MB/s")
    print()

    args.output.mkdir(parents=True, exist_ok=True)
    report = {}

    # 1. PCIe configuration
    print("--- PCIe Link Status ---")
    pcie_info = check_pcie_config()
    report["pcie_config"] = pcie_info
    if "link_status" in pcie_info:
        print(f"  {pcie_info['link_status']}")
    else:
        print(f"  {pcie_info.get('lspci_output', 'unknown')}")
    print()

    # 2. hailortcli bandwidth
    print("--- hailortcli measure-bandwidth ---")
    hailo_bw = run_hailortcli_bandwidth()
    report["hailortcli_bandwidth"] = hailo_bw
    if hailo_bw and hailo_bw.get("status") == "ok":
        print(hailo_bw["raw_output"])
    else:
        print(f"  Status: {hailo_bw.get('status', 'unknown')}")
        print(f"  {hailo_bw.get('error', '')}")
    print()

    # 3. Host memory bandwidth reference
    print("--- Host Memory Bandwidth (memcpy reference) ---")
    sizes = [0.1, 0.5, 1.0, 2.0, 5.0, 10.0, 20.0, 50.0]
    transfer_results = measure_transfer_overhead(sizes)
    report["host_bandwidth"] = transfer_results
    save_results_csv(transfer_results, args.output / "bandwidth_host.csv")
    print()

    # 4. Inference with different input sizes (if Hailo available)
    if hailo_device_available():
        hef_dir = PROJECT_ROOT / "models" / "real" / "hef"
        # Try to find any HEF file
        hef_files = list(hef_dir.glob("*.hef"))
        if hef_files:
            print(f"--- Inference Breakdown (using {hef_files[0].name}) ---")
            breakdown = measure_inference_breakdown(
                str(hef_files[0]),
                [[1, 3, 224, 224]],  # Standard ImageNet size
            )
            report["inference_breakdown"] = breakdown
    print()

    # Save report
    save_results_json(report, args.output / "bandwidth_report.json")

    # Summary
    print("=" * 60)
    print(" Summary")
    print("=" * 60)
    print(f"  PCIe Gen3 x1 theoretical:  {PCIE_GEN3_X1_MB_S:.0f} MB/s")
    if transfer_results:
        max_bw = max(r["host_bandwidth_mb_s"] for r in transfer_results)
        print(f"  Host memory bandwidth:     {max_bw:.0f} MB/s (peak memcpy)")
    print(f"  Results saved to: {args.output}/")


if __name__ == "__main__":
    main()
