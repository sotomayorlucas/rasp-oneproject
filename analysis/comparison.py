#!/usr/bin/env python3
"""
comparison.py — Fase 4: Comparación Hailo-8L vs Coral TPU vs Jetson Orin Nano.

Recopila benchmarks públicos de Google Coral Edge TPU y NVIDIA Jetson Orin Nano
y los compara con los resultados medidos del Hailo-8L.

Fuentes:
  - Coral TPU: coral.ai/docs/edgetpu/benchmarks
  - Jetson Orin Nano: developer.nvidia.com
  - MLPerf Tiny/Edge results

Uso:
    python analysis/comparison.py [--hailo-results results/models/model_results.json]
                                  [--output results/comparison/]
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from benchmarks.common import (
    PROJECT_ROOT,
    print_results_table,
    save_results_csv,
    save_results_json,
)

RESULTS_DIR = PROJECT_ROOT / "results"

# ---------------------------------------------------------------------------
# Public benchmarks — Coral Edge TPU (USB & PCIe)
# Source: coral.ai/docs/edgetpu/benchmarks
# Values in milliseconds (inference latency)
# ---------------------------------------------------------------------------

CORAL_TPU_BENCHMARKS = {
    "mobilenet_v2": {
        "device": "Coral Edge TPU (USB)",
        "tops_theoretical": 4.0,
        "latency_ms": 3.3,
        "fps": 303,
        "precision": "INT8",
        "source": "coral.ai/docs/edgetpu/benchmarks",
        "notes": "MobileNet V2 1.0 224x224, single TPU",
    },
    "efficientnet_lite0": {
        "device": "Coral Edge TPU (USB)",
        "tops_theoretical": 4.0,
        "latency_ms": 4.0,
        "fps": 250,
        "precision": "INT8",
        "source": "coral.ai/docs/edgetpu/benchmarks",
    },
    "resnet_v1_50": {
        "device": "Coral Edge TPU (USB)",
        "tops_theoretical": 4.0,
        "latency_ms": 42.7,
        "fps": 23.4,
        "precision": "INT8",
        "source": "coral.ai/docs/edgetpu/benchmarks",
        "notes": "Partially delegated — some ops run on CPU",
    },
    "ssd_mobilenet_v1": {
        "device": "Coral Edge TPU (USB)",
        "tops_theoretical": 4.0,
        "latency_ms": 6.8,
        "fps": 147,
        "precision": "INT8",
        "source": "coral.ai/docs/edgetpu/benchmarks",
    },
    "yolov8n": {
        "device": "Coral Edge TPU (USB)",
        "tops_theoretical": 4.0,
        "latency_ms": None,  # Not officially benchmarked
        "fps": None,
        "precision": "INT8",
        "source": "community estimates",
        "notes": "YOLOv8 not natively supported by EdgeTPU compiler",
    },
}

# ---------------------------------------------------------------------------
# Public benchmarks — NVIDIA Jetson Orin Nano (8GB)
# Source: developer.nvidia.com, MLPerf, community benchmarks
# ---------------------------------------------------------------------------

JETSON_ORIN_NANO_BENCHMARKS = {
    "mobilenet_v2": {
        "device": "Jetson Orin Nano 8GB",
        "tops_theoretical": 40.0,  # INT8 TOPS
        "latency_ms": 1.2,
        "fps": 833,
        "precision": "INT8 (TensorRT)",
        "power_w": 15.0,
        "source": "NVIDIA developer benchmarks",
    },
    "efficientnet_lite0": {
        "device": "Jetson Orin Nano 8GB",
        "tops_theoretical": 40.0,
        "latency_ms": 1.5,
        "fps": 667,
        "precision": "INT8 (TensorRT)",
        "power_w": 15.0,
        "source": "NVIDIA developer benchmarks",
    },
    "resnet_v1_50": {
        "device": "Jetson Orin Nano 8GB",
        "tops_theoretical": 40.0,
        "latency_ms": 2.8,
        "fps": 357,
        "precision": "INT8 (TensorRT)",
        "power_w": 15.0,
        "source": "NVIDIA developer benchmarks",
    },
    "yolov8n": {
        "device": "Jetson Orin Nano 8GB",
        "tops_theoretical": 40.0,
        "latency_ms": 5.0,
        "fps": 200,
        "precision": "FP16 (TensorRT)",
        "power_w": 15.0,
        "source": "Ultralytics benchmarks",
    },
    "yolov8s": {
        "device": "Jetson Orin Nano 8GB",
        "tops_theoretical": 40.0,
        "latency_ms": 10.0,
        "fps": 100,
        "precision": "FP16 (TensorRT)",
        "power_w": 15.0,
        "source": "Ultralytics benchmarks",
    },
}

# ---------------------------------------------------------------------------
# RPi5 CPU baseline (ARM Cortex-A76)
# ---------------------------------------------------------------------------

RPI5_CPU_SPECS = {
    "device": "RPi5 Cortex-A76 (4 cores)",
    "tops_theoretical": 0.0,  # Not applicable for CPU
    "power_w": 5.0,  # Typical RPi5 power
}

# ---------------------------------------------------------------------------
# Hailo-8L specs
# ---------------------------------------------------------------------------

HAILO_8L_SPECS = {
    "device": "Hailo-8L (M.2, PCIe Gen3 x1)",
    "tops_theoretical": 13.0,
    "power_w": 2.5,  # Typical power consumption
    "precision": "INT8",
}

# ---------------------------------------------------------------------------
# Comparison
# ---------------------------------------------------------------------------

def build_comparison_table(hailo_results: list[dict]) -> list[dict]:
    """Build a unified comparison table across all devices."""
    # Index Hailo results by model name
    hailo_by_model = {}
    for r in hailo_results:
        hailo_by_model[r["model"]] = r

    comparison = []

    # Models present in at least two platforms
    all_models = set()
    all_models.update(CORAL_TPU_BENCHMARKS.keys())
    all_models.update(JETSON_ORIN_NANO_BENCHMARKS.keys())
    all_models.update(hailo_by_model.keys())

    for model in sorted(all_models):
        row = {"model": model}

        # Hailo-8L
        hailo = hailo_by_model.get(model, {})
        row["hailo_npu_ms"] = hailo.get("npu_mean_ms", -1)
        row["hailo_npu_fps"] = hailo.get("npu_fps", -1)
        row["hailo_cpu_ms"] = hailo.get("cpu_mean_ms", -1)
        row["hailo_cpu_fps"] = hailo.get("cpu_fps", -1)

        # Coral
        coral = CORAL_TPU_BENCHMARKS.get(model, {})
        row["coral_ms"] = coral.get("latency_ms", -1) or -1
        row["coral_fps"] = coral.get("fps", -1) or -1

        # Jetson
        jetson = JETSON_ORIN_NANO_BENCHMARKS.get(model, {})
        row["jetson_ms"] = jetson.get("latency_ms", -1) or -1
        row["jetson_fps"] = jetson.get("fps", -1) or -1

        # Efficiency metrics (FPS per watt)
        if row["hailo_npu_fps"] > 0:
            row["hailo_fps_per_w"] = round(row["hailo_npu_fps"] / HAILO_8L_SPECS["power_w"], 1)
        else:
            row["hailo_fps_per_w"] = -1

        if row["coral_fps"] > 0:
            row["coral_fps_per_w"] = round(row["coral_fps"] / 2.0, 1)  # Coral ~2W
        else:
            row["coral_fps_per_w"] = -1

        if row["jetson_fps"] > 0:
            row["jetson_fps_per_w"] = round(row["jetson_fps"] / 15.0, 1)  # Jetson ~15W
        else:
            row["jetson_fps_per_w"] = -1

        comparison.append(row)

    return comparison


def build_specs_table() -> list[dict]:
    """Build device specifications comparison table."""
    return [
        {
            "Device": "Hailo-8L",
            "TOPS (INT8)": 13.0,
            "Power (W)": 2.5,
            "Interface": "M.2 PCIe Gen3 x1",
            "Price (USD)": "~$30",
            "TOPS/W": round(13.0 / 2.5, 1),
        },
        {
            "Device": "Coral Edge TPU (USB)",
            "TOPS (INT8)": 4.0,
            "Power (W)": 2.0,
            "Interface": "USB 3.0",
            "Price (USD)": "~$60",
            "TOPS/W": round(4.0 / 2.0, 1),
        },
        {
            "Device": "Jetson Orin Nano 8GB",
            "TOPS (INT8)": 40.0,
            "Power (W)": 15.0,
            "Interface": "Standalone SBC",
            "Price (USD)": "~$250",
            "TOPS/W": round(40.0 / 15.0, 1),
        },
        {
            "Device": "RPi5 CPU (A76 x4)",
            "TOPS (INT8)": "N/A",
            "Power (W)": 5.0,
            "Interface": "N/A",
            "Price (USD)": "~$80",
            "TOPS/W": "N/A",
        },
    ]


def main():
    parser = argparse.ArgumentParser(description="Cross-device comparison analysis")
    parser.add_argument("--hailo-results", type=Path,
                        default=RESULTS_DIR / "models" / "model_results.json")
    parser.add_argument("--output", type=Path, default=RESULTS_DIR / "comparison")
    args = parser.parse_args()

    print("=" * 60)
    print(" Cross-Device Comparison — Fase 4")
    print("=" * 60)
    print()

    args.output.mkdir(parents=True, exist_ok=True)

    # Load Hailo results
    hailo_results = []
    if args.hailo_results.exists():
        with open(args.hailo_results) as f:
            hailo_results = json.load(f)
        print(f"Loaded {len(hailo_results)} Hailo benchmark results")
    else:
        print(f"[WARN] Hailo results not found: {args.hailo_results}")
        print("  Run benchmarks first: python benchmarks/model_bench.py")
        print("  Proceeding with public data only...")

    # Device specs
    specs = build_specs_table()
    print("\n--- Device Specifications ---")
    print_results_table(specs, "Device Specs Comparison")

    # Performance comparison
    comparison = build_comparison_table(hailo_results)
    print("\n--- Performance Comparison ---")

    display = [
        {
            "Model": r["model"],
            "Hailo FPS": r["hailo_npu_fps"] if r["hailo_npu_fps"] > 0 else "N/A",
            "Coral FPS": r["coral_fps"] if r["coral_fps"] > 0 else "N/A",
            "Jetson FPS": r["jetson_fps"] if r["jetson_fps"] > 0 else "N/A",
            "RPi CPU FPS": r["hailo_cpu_fps"] if r["hailo_cpu_fps"] > 0 else "N/A",
            "Hailo FPS/W": r["hailo_fps_per_w"] if r["hailo_fps_per_w"] > 0 else "N/A",
            "Jetson FPS/W": r["jetson_fps_per_w"] if r["jetson_fps_per_w"] > 0 else "N/A",
        }
        for r in comparison
    ]
    print_results_table(display, "FPS Comparison")

    # Save
    save_results_csv(comparison, args.output / "comparison_table.csv")
    save_results_json({
        "device_specs": specs,
        "comparison": comparison,
        "sources": {
            "coral": "coral.ai/docs/edgetpu/benchmarks",
            "jetson": "developer.nvidia.com + Ultralytics",
            "hailo": str(args.hailo_results),
        },
        "notes": [
            "Coral TPU values from official documentation (USB configuration)",
            "Jetson values from NVIDIA + community benchmarks (INT8/FP16 TensorRT)",
            "FPS/W calculated with typical power consumption",
            "Not all models are benchmarked on all platforms",
        ],
    }, args.output / "comparison_report.json")

    print(f"\nResults saved to {args.output}/")


if __name__ == "__main__":
    main()
