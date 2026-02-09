#!/usr/bin/env python3
"""
plots.py — Generación de gráficos para el benchmark suite.

Genera todos los plots necesarios para el reporte:
  1. Operator: compilabilidad y speedup por operador
  2. Models: FPS comparison (NPU vs CPU)
  3. Thermal: temperatura y FPS vs tiempo
  4. Batch: latencia vs batch size
  5. Comparison: Hailo vs Coral vs Jetson

Uso:
    python analysis/plots.py [--results-dir results/] [--output results/plots/]
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from benchmarks.common import PROJECT_ROOT

RESULTS_DIR = PROJECT_ROOT / "results"
PLOTS_DIR = RESULTS_DIR / "plots"


def setup_matplotlib():
    """Configure matplotlib for headless rendering."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.style.use("seaborn-v0_8-whitegrid")
    plt.rcParams.update({
        "figure.figsize": (12, 6),
        "font.size": 11,
        "axes.titlesize": 14,
        "axes.labelsize": 12,
    })
    return plt


def plot_operator_speedup(results_dir: Path, output_dir: Path):
    """Plot operator speedup (NPU vs CPU)."""
    plt = setup_matplotlib()

    json_path = results_dir / "operators" / "operator_results.json"
    if not json_path.exists():
        print(f"  [SKIP] {json_path} not found")
        return

    with open(json_path) as f:
        results = json.load(f)

    # Filter operators that compiled
    compiled = [r for r in results if r.get("compiles_to_npu") and r.get("speedup", 0) > 0]
    not_compiled = [r for r in results if not r.get("compiles_to_npu")]

    if not compiled and not not_compiled:
        print("  [SKIP] No operator results to plot")
        return

    # Speedup bar chart
    fig, axes = plt.subplots(1, 2, figsize=(16, 7))

    # Left: Speedup for compiled operators
    if compiled:
        names = [r["operator"] for r in compiled]
        speedups = [r["speedup"] for r in compiled]

        colors = ["#2ecc71" if s > 1 else "#e74c3c" for s in speedups]
        ax = axes[0]
        bars = ax.barh(names, speedups, color=colors)
        ax.axvline(x=1, color="gray", linestyle="--", alpha=0.7)
        ax.set_xlabel("Speedup (NPU / CPU)")
        ax.set_title("NPU Speedup by Operator")
        ax.invert_yaxis()

        for bar, val in zip(bars, speedups):
            ax.text(bar.get_width() + 0.1, bar.get_y() + bar.get_height()/2,
                    f"{val:.1f}x", va="center", fontsize=9)

    # Right: Compilation status pie
    ax2 = axes[1]
    labels = ["Compiles to NPU", "CPU Fallback"]
    sizes = [len(compiled), len(not_compiled)]
    colors_pie = ["#2ecc71", "#e74c3c"]
    ax2.pie(sizes, labels=labels, colors=colors_pie, autopct="%1.0f%%",
            startangle=90, textprops={"fontsize": 12})
    ax2.set_title("Operator NPU Compatibility")

    plt.tight_layout()
    filepath = output_dir / "operator_speedup.png"
    plt.savefig(filepath, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  [OK] {filepath}")


def plot_operator_tops(results_dir: Path, output_dir: Path):
    """Plot TOPS utilization by operator."""
    plt = setup_matplotlib()

    json_path = results_dir / "operators" / "operator_results.json"
    if not json_path.exists():
        return

    with open(json_path) as f:
        results = json.load(f)

    ops_with_tops = [r for r in results if r.get("npu_tops", 0) > 0]
    if not ops_with_tops:
        return

    names = [r["operator"] for r in ops_with_tops]
    tops = [r["npu_tops"] for r in ops_with_tops]
    theoretical = 13.0

    fig, ax = plt.subplots(figsize=(14, 7))
    bars = ax.barh(names, tops, color="#3498db")
    ax.axvline(x=theoretical, color="red", linestyle="--", label=f"Theoretical: {theoretical} TOPS")
    ax.set_xlabel("TOPS (Tera Operations Per Second)")
    ax.set_title("NPU TOPS Utilization by Operator")
    ax.legend()
    ax.invert_yaxis()

    for bar, val in zip(bars, tops):
        pct = val / theoretical * 100
        ax.text(bar.get_width() + 0.05, bar.get_y() + bar.get_height()/2,
                f"{val:.3f} ({pct:.1f}%)", va="center", fontsize=9)

    plt.tight_layout()
    filepath = output_dir / "operator_tops.png"
    plt.savefig(filepath, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  [OK] {filepath}")


def plot_model_fps(results_dir: Path, output_dir: Path):
    """Plot model FPS comparison (NPU vs CPU)."""
    plt = setup_matplotlib()

    json_path = results_dir / "models" / "model_results.json"
    if not json_path.exists():
        print(f"  [SKIP] {json_path} not found")
        return

    with open(json_path) as f:
        results = json.load(f)

    models = [r["model"] for r in results]
    cpu_fps = [max(r.get("cpu_fps", 0), 0) for r in results]
    npu_fps = [max(r.get("npu_fps", 0), 0) for r in results]

    x = np.arange(len(models))
    width = 0.35

    fig, ax = plt.subplots(figsize=(14, 7))
    bars1 = ax.bar(x - width/2, cpu_fps, width, label="CPU (A76)", color="#e74c3c", alpha=0.8)
    bars2 = ax.bar(x + width/2, npu_fps, width, label="NPU (Hailo-8L)", color="#2ecc71", alpha=0.8)

    ax.set_ylabel("FPS")
    ax.set_title("Model Inference FPS — CPU vs NPU")
    ax.set_xticks(x)
    ax.set_xticklabels(models, rotation=45, ha="right")
    ax.legend()

    # Add value labels
    for bars in [bars1, bars2]:
        for bar in bars:
            h = bar.get_height()
            if h > 0:
                ax.text(bar.get_x() + bar.get_width()/2, h + 1,
                        f"{h:.0f}", ha="center", fontsize=9)

    plt.tight_layout()
    filepath = output_dir / "model_fps_comparison.png"
    plt.savefig(filepath, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  [OK] {filepath}")


def plot_thermal(results_dir: Path, output_dir: Path):
    """Plot thermal throttling: temperature and FPS over time."""
    plt = setup_matplotlib()
    import csv

    # Look for thermal CSV files
    profiling_dir = results_dir / "profiling"
    thermal_files = list(profiling_dir.glob("thermal_*.csv")) if profiling_dir.exists() else []

    if not thermal_files:
        print(f"  [SKIP] No thermal CSV files found")
        return

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 10), sharex=True)

    for csv_file in thermal_files:
        backend = "NPU" if "npu" in csv_file.name else "CPU"
        color = "#2ecc71" if "npu" in csv_file.name else "#e74c3c"

        with open(csv_file) as f:
            reader = csv.DictReader(f)
            rows = list(reader)

        if not rows:
            continue

        times = [float(r["time_s"]) for r in rows]
        temps = [float(r["temperature_c"]) for r in rows if float(r["temperature_c"]) > 0]
        fps = [float(r["fps"]) for r in rows if float(r["fps"]) > 0]

        time_temp = [float(r["time_s"]) for r in rows if float(r["temperature_c"]) > 0]
        time_fps = [float(r["time_s"]) for r in rows if float(r["fps"]) > 0]

        ax1.plot(time_temp, temps, color=color, label=f"{backend} Temp", alpha=0.8)
        ax2.plot(time_fps, fps, color=color, label=f"{backend} FPS", alpha=0.8)

    ax1.set_ylabel("Temperature (°C)")
    ax1.set_title("Thermal Throttling Analysis")
    ax1.legend()

    ax2.set_xlabel("Time (seconds)")
    ax2.set_ylabel("FPS")
    ax2.set_title("Throughput Over Time")
    ax2.legend()

    plt.tight_layout()
    filepath = output_dir / "thermal_throttling.png"
    plt.savefig(filepath, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  [OK] {filepath}")


def plot_batch_latency(results_dir: Path, output_dir: Path):
    """Plot latency vs batch size."""
    plt = setup_matplotlib()

    profiling_dir = results_dir / "profiling"
    batch_files = list(profiling_dir.glob("batch_results_*.json")) if profiling_dir.exists() else []

    if not batch_files:
        print(f"  [SKIP] No batch results found")
        return

    for json_file in batch_files:
        model_name = json_file.stem.replace("batch_results_", "")
        with open(json_file) as f:
            results = json.load(f)

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

        for backend in ["cpu", "npu"]:
            data = [r for r in results if r.get("backend") == backend and r.get("total_latency_ms", -1) > 0]
            if not data:
                continue

            color = "#2ecc71" if backend == "npu" else "#e74c3c"
            label = "NPU" if backend == "npu" else "CPU"
            bs = [r["batch_size"] for r in data]
            latency = [r["total_latency_ms"] for r in data]
            throughput = [r["throughput_fps"] for r in data]

            ax1.plot(bs, latency, "o-", color=color, label=label, linewidth=2, markersize=8)
            ax2.plot(bs, throughput, "s-", color=color, label=label, linewidth=2, markersize=8)

        ax1.set_xlabel("Batch Size")
        ax1.set_ylabel("Latency (ms)")
        ax1.set_title(f"Latency vs Batch Size — {model_name}")
        ax1.legend()
        ax1.set_xscale("log", base=2)

        ax2.set_xlabel("Batch Size")
        ax2.set_ylabel("Throughput (FPS)")
        ax2.set_title(f"Throughput vs Batch Size — {model_name}")
        ax2.legend()
        ax2.set_xscale("log", base=2)

        plt.tight_layout()
        filepath = output_dir / f"batch_latency_{model_name}.png"
        plt.savefig(filepath, dpi=150, bbox_inches="tight")
        plt.close()
        print(f"  [OK] {filepath}")


def plot_device_comparison(results_dir: Path, output_dir: Path):
    """Plot cross-device comparison bar chart."""
    plt = setup_matplotlib()

    json_path = results_dir / "comparison" / "comparison_report.json"
    if not json_path.exists():
        print(f"  [SKIP] {json_path} not found")
        return

    with open(json_path) as f:
        report = json.load(f)

    comparison = report.get("comparison", [])
    if not comparison:
        return

    # Filter models with at least 2 devices
    models = []
    for r in comparison:
        fps_count = sum(1 for k in ["hailo_npu_fps", "coral_fps", "jetson_fps"]
                        if r.get(k, -1) > 0)
        if fps_count >= 2:
            models.append(r)

    if not models:
        print("  [SKIP] Not enough cross-device data for comparison plot")
        return

    names = [m["model"] for m in models]
    x = np.arange(len(names))
    width = 0.2

    fig, ax = plt.subplots(figsize=(14, 7))

    hailo = [max(m.get("hailo_npu_fps", 0), 0) for m in models]
    coral = [max(m.get("coral_fps", 0), 0) for m in models]
    jetson = [max(m.get("jetson_fps", 0), 0) for m in models]
    cpu = [max(m.get("hailo_cpu_fps", 0), 0) for m in models]

    ax.bar(x - 1.5*width, hailo, width, label="Hailo-8L (13 TOPS)", color="#2ecc71")
    ax.bar(x - 0.5*width, coral, width, label="Coral TPU (4 TOPS)", color="#3498db")
    ax.bar(x + 0.5*width, jetson, width, label="Jetson Orin Nano (40 TOPS)", color="#f39c12")
    ax.bar(x + 1.5*width, cpu, width, label="RPi5 CPU (A76)", color="#e74c3c", alpha=0.6)

    ax.set_ylabel("FPS")
    ax.set_title("Edge AI Accelerator Comparison — FPS by Model")
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=45, ha="right")
    ax.legend()

    plt.tight_layout()
    filepath = output_dir / "device_comparison_fps.png"
    plt.savefig(filepath, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  [OK] {filepath}")

    # Efficiency plot (FPS/W)
    fig, ax = plt.subplots(figsize=(14, 7))
    hailo_eff = [max(m.get("hailo_fps_per_w", 0), 0) for m in models]
    coral_eff = [max(m.get("coral_fps_per_w", 0), 0) for m in models]
    jetson_eff = [max(m.get("jetson_fps_per_w", 0), 0) for m in models]

    ax.bar(x - width, hailo_eff, width, label="Hailo-8L (2.5W)", color="#2ecc71")
    ax.bar(x, coral_eff, width, label="Coral TPU (2W)", color="#3498db")
    ax.bar(x + width, jetson_eff, width, label="Jetson Orin Nano (15W)", color="#f39c12")

    ax.set_ylabel("FPS per Watt")
    ax.set_title("Power Efficiency — FPS/W by Model")
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=45, ha="right")
    ax.legend()

    plt.tight_layout()
    filepath = output_dir / "device_comparison_efficiency.png"
    plt.savefig(filepath, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  [OK] {filepath}")


def main():
    parser = argparse.ArgumentParser(description="Generate benchmark plots")
    parser.add_argument("--results-dir", type=Path, default=RESULTS_DIR)
    parser.add_argument("--output", type=Path, default=PLOTS_DIR)
    args = parser.parse_args()

    args.output.mkdir(parents=True, exist_ok=True)

    print("=" * 60)
    print(" Generating Benchmark Plots")
    print("=" * 60)
    print(f"  Results: {args.results_dir}")
    print(f"  Output:  {args.output}")
    print()

    plots = [
        ("Operator Speedup", plot_operator_speedup),
        ("Operator TOPS", plot_operator_tops),
        ("Model FPS", plot_model_fps),
        ("Thermal Throttling", plot_thermal),
        ("Batch Latency", plot_batch_latency),
        ("Device Comparison", plot_device_comparison),
    ]

    for name, fn in plots:
        print(f"--- {name} ---")
        try:
            fn(args.results_dir, args.output)
        except Exception as e:
            print(f"  [ERROR] {e}")
        print()

    print(f"All plots saved to {args.output}/")


if __name__ == "__main__":
    main()
