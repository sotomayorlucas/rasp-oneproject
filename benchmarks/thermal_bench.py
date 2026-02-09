#!/usr/bin/env python3
"""
thermal_bench.py — Fase 3.1: Thermal throttling analysis under sustained inference.

Runs continuous inference on the Hailo-8L NPU for a configurable duration,
sampling temperature and throughput every second to detect thermal throttling.

Generates:
  - CSV with per-second temperature + FPS data
  - JSON summary with throttling metrics
  - Plot data (temperature vs FPS over time)

Uso:
    python benchmarks/thermal_bench.py [--duration 600] [--model mobilenet_v2]
                                       [--output results/profiling/]
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from benchmarks.common import (
    PROJECT_ROOT,
    Timer,
    get_cpu_runner,
    get_npu_runner,
    hailo_device_available,
    read_cpu_temp,
    save_results_csv,
    save_results_json,
)

MODELS_DIR = PROJECT_ROOT / "models" / "real"
RESULTS_DIR = PROJECT_ROOT / "results" / "profiling"

# Default model for thermal test
DEFAULT_MODEL = "mobilenet_v2"
DEFAULT_INPUT_SHAPE = [1, 3, 224, 224]


def run_thermal_test(runner, input_data: np.ndarray, duration_s: int,
                     sample_interval_s: float = 1.0, backend: str = "npu") -> list[dict]:
    """Run continuous inference and sample temperature + throughput."""
    samples = []
    start_time = time.time()
    inference_count = 0
    window_start = start_time
    window_inferences = 0

    print(f"Running {backend.upper()} thermal test for {duration_s}s...")
    print(f"{'Time (s)':>10} {'Temp (°C)':>10} {'FPS':>10} {'Total Infs':>12}")
    print("-" * 48)

    while True:
        elapsed = time.time() - start_time
        if elapsed >= duration_s:
            break

        # Run inference
        try:
            runner(input_data)
            inference_count += 1
            window_inferences += 1
        except Exception as e:
            print(f"\n[ERROR] Inference failed at t={elapsed:.1f}s: {e}")
            break

        # Sample at interval
        window_elapsed = time.time() - window_start
        if window_elapsed >= sample_interval_s:
            temp = read_cpu_temp()
            fps = window_inferences / window_elapsed

            sample = {
                "time_s": round(elapsed, 1),
                "temperature_c": temp if temp else -1,
                "fps": round(fps, 1),
                "total_inferences": inference_count,
                "backend": backend,
            }
            samples.append(sample)

            # Print progress
            temp_str = f"{temp:.1f}" if temp else "N/A"
            print(f"{elapsed:>10.1f} {temp_str:>10} {fps:>10.1f} {inference_count:>12}")

            # Reset window
            window_start = time.time()
            window_inferences = 0

    return samples


def analyze_thermal(samples: list[dict]) -> dict:
    """Analyze thermal data for throttling patterns."""
    if not samples:
        return {}

    temps = [s["temperature_c"] for s in samples if s["temperature_c"] > 0]
    fps_values = [s["fps"] for s in samples if s["fps"] > 0]

    if not temps or not fps_values:
        return {"error": "insufficient data"}

    # Split into first 30s and rest for throttling detection
    early = [s for s in samples if s["time_s"] <= 30]
    late = [s for s in samples if s["time_s"] > 60]

    early_fps = [s["fps"] for s in early if s["fps"] > 0]
    late_fps = [s["fps"] for s in late if s["fps"] > 0]

    analysis = {
        "duration_s": samples[-1]["time_s"],
        "total_inferences": samples[-1]["total_inferences"],
        "temp_min_c": round(min(temps), 1),
        "temp_max_c": round(max(temps), 1),
        "temp_mean_c": round(np.mean(temps), 1),
        "temp_final_c": round(temps[-1], 1),
        "temp_rise_c": round(temps[-1] - temps[0], 1),
        "fps_min": round(min(fps_values), 1),
        "fps_max": round(max(fps_values), 1),
        "fps_mean": round(np.mean(fps_values), 1),
        "fps_std": round(np.std(fps_values), 1),
    }

    # Throttling detection
    if early_fps and late_fps:
        early_mean = np.mean(early_fps)
        late_mean = np.mean(late_fps)
        analysis["fps_early_mean"] = round(early_mean, 1)
        analysis["fps_late_mean"] = round(late_mean, 1)
        analysis["fps_degradation_pct"] = round((1 - late_mean / early_mean) * 100, 1) if early_mean > 0 else 0
        analysis["throttling_detected"] = analysis["fps_degradation_pct"] > 5.0

    return analysis


def main():
    parser = argparse.ArgumentParser(description="Thermal throttling benchmark")
    parser.add_argument("--duration", type=int, default=600,
                        help="Test duration in seconds (default: 600 = 10 min)")
    parser.add_argument("--model", type=str, default=DEFAULT_MODEL)
    parser.add_argument("--hef-dir", type=Path, default=MODELS_DIR / "hef")
    parser.add_argument("--onnx-dir", type=Path, default=MODELS_DIR / "onnx")
    parser.add_argument("--output", type=Path, default=RESULTS_DIR)
    parser.add_argument("--backend", choices=["npu", "cpu", "both"], default="both")
    args = parser.parse_args()

    print("=" * 60)
    print(" Thermal Throttling Benchmark — Fase 3.1")
    print("=" * 60)
    print(f"  Model:    {args.model}")
    print(f"  Duration: {args.duration}s")
    print(f"  Backend:  {args.backend}")
    print()

    args.output.mkdir(parents=True, exist_ok=True)
    all_results = {}

    # NPU test
    if args.backend in ("npu", "both"):
        hef_path = args.hef_dir / f"{args.model}.hef"
        if hef_path.exists() and hailo_device_available():
            runner = get_npu_runner(str(hef_path))
            if runner:
                input_data = np.random.randint(0, 256, DEFAULT_INPUT_SHAPE).astype(np.uint8)
                print("\n--- NPU Thermal Test ---")

                # Cool-down period
                print("Waiting 30s for cool-down...")
                time.sleep(30)
                initial_temp = read_cpu_temp()
                print(f"Initial temperature: {initial_temp}°C")

                npu_samples = run_thermal_test(runner, input_data, args.duration, backend="npu")
                npu_analysis = analyze_thermal(npu_samples)

                save_results_csv(npu_samples, args.output / f"thermal_npu_{args.model}.csv")
                all_results["npu"] = {"samples_count": len(npu_samples), "analysis": npu_analysis}

                print(f"\nNPU Analysis:")
                print(f"  Temp: {npu_analysis.get('temp_min_c')} → {npu_analysis.get('temp_max_c')}°C")
                print(f"  FPS:  {npu_analysis.get('fps_mean')} avg ({npu_analysis.get('fps_std')} std)")
                if "throttling_detected" in npu_analysis:
                    print(f"  Throttling: {'YES' if npu_analysis['throttling_detected'] else 'NO'} "
                          f"({npu_analysis.get('fps_degradation_pct', 0):.1f}% degradation)")
        else:
            print("[SKIP] NPU: HEF not found or Hailo not available")

    # CPU test
    if args.backend in ("cpu", "both"):
        onnx_path = args.onnx_dir / f"{args.model}.onnx"
        if onnx_path.exists():
            runner = get_cpu_runner(str(onnx_path))
            input_data = np.random.randn(*DEFAULT_INPUT_SHAPE).astype(np.float32)
            print("\n--- CPU Thermal Test ---")

            print("Waiting 30s for cool-down...")
            time.sleep(30)

            cpu_samples = run_thermal_test(runner, input_data, args.duration, backend="cpu")
            cpu_analysis = analyze_thermal(cpu_samples)

            save_results_csv(cpu_samples, args.output / f"thermal_cpu_{args.model}.csv")
            all_results["cpu"] = {"samples_count": len(cpu_samples), "analysis": cpu_analysis}

            print(f"\nCPU Analysis:")
            print(f"  Temp: {cpu_analysis.get('temp_min_c')} → {cpu_analysis.get('temp_max_c')}°C")
            print(f"  FPS:  {cpu_analysis.get('fps_mean')} avg")
        else:
            print("[SKIP] CPU: ONNX not found")

    # Save combined analysis
    save_results_json(all_results, args.output / f"thermal_analysis_{args.model}.json")
    print(f"\nResults saved to {args.output}/")


if __name__ == "__main__":
    main()
