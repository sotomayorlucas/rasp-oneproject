"""
common.py — Utilidades compartidas para todos los benchmarks del Hailo-8L.

Provee: timing, métricas, logging, I/O de resultados, detección de hardware.
"""

import csv
import json
import os
import subprocess
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = PROJECT_ROOT / "results"
MODELS_DIR = PROJECT_ROOT / "models"


# ---------------------------------------------------------------------------
# Timing
# ---------------------------------------------------------------------------

class Timer:
    """Context manager for precise timing."""

    def __init__(self):
        self.elapsed_ms: float = 0.0
        self._start: float = 0.0

    def __enter__(self):
        self._start = time.perf_counter()
        return self

    def __exit__(self, *args):
        self.elapsed_ms = (time.perf_counter() - self._start) * 1000.0


def benchmark_latency(fn, warmup: int = 10, iterations: int = 100) -> dict:
    """Run a function multiple times and return latency statistics.

    Returns dict with keys: mean_ms, median_ms, std_ms, min_ms, max_ms, p95_ms, p99_ms
    """
    # Warmup
    for _ in range(warmup):
        fn()

    # Measure
    times = []
    for _ in range(iterations):
        t = Timer()
        with t:
            fn()
        times.append(t.elapsed_ms)

    times = np.array(times)
    return {
        "mean_ms": float(np.mean(times)),
        "median_ms": float(np.median(times)),
        "std_ms": float(np.std(times)),
        "min_ms": float(np.min(times)),
        "max_ms": float(np.max(times)),
        "p95_ms": float(np.percentile(times, 95)),
        "p99_ms": float(np.percentile(times, 99)),
        "iterations": iterations,
    }


# ---------------------------------------------------------------------------
# TOPS calculation
# ---------------------------------------------------------------------------

def estimate_ops(model_info: dict) -> int:
    """Estimate total operations (MACs * 2) for a model/operator.

    model_info should have keys like 'op_type', 'input_shape', 'params'.
    Returns approximate FLOPs (int).
    """
    op = model_info.get("op_type", "")
    shape = model_info.get("input_shape", [1, 3, 224, 224])
    params = model_info.get("params", {})

    if op.lower().startswith("conv"):
        # Conv2D: 2 * Cout * Hout * Wout * Cin * Kh * Kw
        batch, cin, h, w = shape
        cout = params.get("channels_out", 64)
        kh = params.get("kernel", 3)
        kw = kh
        stride = params.get("stride", 1)
        hout = h // stride
        wout = w // stride
        return 2 * cout * hout * wout * cin * kh * kw

    elif op.lower() == "matmul":
        # MatMul: 2 * M * N * K
        m = params.get("m", 64)
        n = params.get("n", 64)
        k = params.get("k", 64)
        return 2 * m * n * k

    # Fallback: rough estimate
    return 0


def compute_tops(flops: int, latency_ms: float) -> float:
    """Compute TOPS from FLOPs and latency in ms."""
    if latency_ms <= 0:
        return 0.0
    return (flops / (latency_ms / 1000.0)) / 1e12


# ---------------------------------------------------------------------------
# Hailo device utilities
# ---------------------------------------------------------------------------

def hailo_device_available() -> bool:
    """Check if a Hailo device is accessible."""
    if os.path.exists("/dev/hailo0"):
        return True
    try:
        result = subprocess.run(
            ["hailortcli", "fw-control", "identify"],
            capture_output=True, timeout=10
        )
        return result.returncode == 0
    except (FileNotFoundError, subprocess.TimeoutExpired):
        return False


def hailo_identify() -> Optional[dict]:
    """Get Hailo device identification info."""
    try:
        result = subprocess.run(
            ["hailortcli", "fw-control", "identify"],
            capture_output=True, text=True, timeout=10
        )
        if result.returncode == 0:
            return {"raw": result.stdout.strip()}
    except (FileNotFoundError, subprocess.TimeoutExpired):
        pass
    return None


class HailoNPURunner:
    """Manages Hailo NPU lifecycle for inference benchmarking.

    Keeps VDevice, network group, and vstreams alive for the runner's lifetime.
    Use as context manager or call close() when done.
    """

    def __init__(self, hef_path: str):
        from hailo_platform import HEF, VDevice, InputVStreamParams, OutputVStreamParams, InferVStreams

        self.hef = HEF(hef_path)
        self._vdevice = VDevice(VDevice.create_params())
        self._network_group = self._vdevice.configure(self.hef)[0]
        self._ng_params = self._network_group.create_params()

        self._input_vstream_infos = self.hef.get_input_vstream_infos()
        self._output_vstream_infos = self.hef.get_output_vstream_infos()

        self._input_params = InputVStreamParams.make(self._network_group)
        self._output_params = OutputVStreamParams.make(self._network_group)

        # Activate and create pipeline
        self._activated = self._network_group.activate(self._ng_params)
        self._activated.__enter__()
        self._pipeline = InferVStreams(self._network_group, self._input_params, self._output_params)
        self._pipeline.__enter__()

        self.input_name = self._input_vstream_infos[0].name
        self.input_shape = self._input_vstream_infos[0].shape  # e.g. (640, 640, 3)

    def __call__(self, input_data: np.ndarray = None) -> dict:
        if input_data is None:
            input_data = np.random.randint(0, 256, (1,) + self.input_shape, dtype=np.uint8)
        elif input_data.ndim == len(self.input_shape):
            input_data = np.expand_dims(input_data, 0)
        return self._pipeline.infer({self.input_name: input_data})

    def close(self):
        for resource in ("_pipeline", "_activated", "_vdevice"):
            obj = getattr(self, resource, None)
            if obj is None:
                continue
            try:
                if hasattr(obj, "release"):
                    obj.release()
                elif hasattr(obj, "__exit__"):
                    obj.__exit__(None, None, None)
            except Exception:
                pass
            setattr(self, resource, None)

    def __del__(self):
        self.close()


def get_npu_runner(hef_path: str):
    """Create a Hailo NPU inference runner from a HEF file.

    Returns a callable that takes numpy input and returns dict of outputs,
    or None if Hailo is not available.
    """
    try:
        return HailoNPURunner(hef_path)
    except ImportError:
        print("[WARN] hailo_platform not importable")
        return None
    except Exception as e:
        print(f"[WARN] Could not create NPU runner: {e}")
        return None


def get_cpu_runner(onnx_path: str):
    """Create an ONNX Runtime CPU inference runner.

    Returns a callable that takes numpy input and returns numpy output.
    """
    import onnxruntime as ort

    sess = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
    input_name = sess.get_inputs()[0].name

    def run_inference(input_data: np.ndarray):
        return sess.run(None, {input_name: input_data})

    return run_inference


# ---------------------------------------------------------------------------
# Temperature reading
# ---------------------------------------------------------------------------

def read_cpu_temp() -> Optional[float]:
    """Read CPU temperature in Celsius."""
    try:
        result = subprocess.run(
            ["vcgencmd", "measure_temp"],
            capture_output=True, text=True, timeout=5
        )
        if result.returncode == 0:
            # Output: temp=45.0'C
            temp_str = result.stdout.strip().split("=")[1].replace("'C", "")
            return float(temp_str)
    except (FileNotFoundError, subprocess.TimeoutExpired, (IndexError, ValueError)):
        pass

    # Fallback to sysfs
    try:
        with open("/sys/class/thermal/thermal_zone0/temp") as f:
            return int(f.read().strip()) / 1000.0
    except (FileNotFoundError, ValueError):
        pass

    return None


# ---------------------------------------------------------------------------
# Results I/O
# ---------------------------------------------------------------------------

def save_results_csv(results: list[dict], filepath: Path):
    """Save a list of result dicts to CSV."""
    filepath.parent.mkdir(parents=True, exist_ok=True)
    if not results:
        return

    keys = results[0].keys()
    with open(filepath, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        writer.writerows(results)
    print(f"[OK] Results saved to {filepath}")


def save_results_json(results, filepath: Path):
    """Save results to JSON."""
    filepath.parent.mkdir(parents=True, exist_ok=True)
    with open(filepath, "w") as f:
        json.dump(results, f, indent=2, default=str)
    print(f"[OK] Results saved to {filepath}")


def load_results_csv(filepath: Path) -> list[dict]:
    """Load results from CSV."""
    with open(filepath, newline="") as f:
        return list(csv.DictReader(f))


# ---------------------------------------------------------------------------
# Display
# ---------------------------------------------------------------------------

def print_results_table(results: list[dict], title: str = "Results"):
    """Pretty-print results as a table."""
    try:
        from rich.console import Console
        from rich.table import Table

        console = Console()
        table = Table(title=title)

        if not results:
            console.print("[yellow]No results to display[/yellow]")
            return

        for key in results[0].keys():
            table.add_column(key, overflow="fold")

        for row in results:
            table.add_row(*[_format_value(v) for v in row.values()])

        console.print(table)

    except ImportError:
        # Fallback to tabulate
        try:
            from tabulate import tabulate
            print(f"\n--- {title} ---")
            print(tabulate(results, headers="keys", tablefmt="grid"))
        except ImportError:
            print(f"\n--- {title} ---")
            for r in results:
                print(r)


def _format_value(v) -> str:
    if isinstance(v, float):
        return f"{v:.3f}"
    return str(v)
