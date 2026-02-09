#!/usr/bin/env python3
"""
report_tables.py — Generate markdown tables for the report.

Reads all result files and generates formatted markdown tables
ready for inclusion in docs/report.md or a blog post.

Uso:
    python analysis/report_tables.py [--results-dir results/] [--output docs/tables.md]
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from benchmarks.common import PROJECT_ROOT

RESULTS_DIR = PROJECT_ROOT / "results"


def json_load_safe(path: Path):
    """Load JSON file, return empty list/dict on failure."""
    if not path.exists():
        return []
    with open(path) as f:
        return json.load(f)


def make_md_table(headers: list[str], rows: list[list[str]]) -> str:
    """Generate a markdown table."""
    lines = []
    lines.append("| " + " | ".join(headers) + " |")
    lines.append("| " + " | ".join(["---"] * len(headers)) + " |")
    for row in rows:
        lines.append("| " + " | ".join(str(v) for v in row) + " |")
    return "\n".join(lines)


def generate_operator_table(results_dir: Path) -> str:
    """Generate operator benchmark table."""
    data = json_load_safe(results_dir / "operators" / "operator_results.json")
    if not data:
        return "*No operator results available.*\n"

    headers = ["Operator", "Type", "NPU?", "CPU (ms)", "NPU (ms)", "Speedup", "TOPS", "Util %"]
    rows = []
    for r in data:
        rows.append([
            r.get("operator", ""),
            r.get("op_type", ""),
            "Yes" if r.get("compiles_to_npu") else "**No**",
            f"{r['cpu_mean_ms']:.2f}" if r.get("cpu_mean_ms", -1) > 0 else "N/A",
            f"{r['npu_mean_ms']:.2f}" if r.get("npu_mean_ms", -1) > 0 else "N/A",
            f"{r['speedup']:.1f}x" if r.get("speedup", 0) > 0 else "N/A",
            f"{r['npu_tops']:.4f}" if r.get("npu_tops", 0) > 0 else "N/A",
            f"{r['npu_utilization_pct']:.1f}%" if r.get("npu_utilization_pct", 0) > 0 else "N/A",
        ])

    return make_md_table(headers, rows)


def generate_model_table(results_dir: Path) -> str:
    """Generate model benchmark table."""
    data = json_load_safe(results_dir / "models" / "model_results.json")
    if not data:
        return "*No model results available.*\n"

    headers = ["Model", "Task", "CPU FPS", "NPU FPS", "Speedup", "TOPS", "HEF (MB)"]
    rows = []
    for r in data:
        rows.append([
            r.get("model", ""),
            r.get("task", ""),
            f"{r['cpu_fps']:.0f}" if r.get("cpu_fps", -1) > 0 else "N/A",
            f"{r['npu_fps']:.0f}" if r.get("npu_fps", -1) > 0 else "N/A",
            f"{r['speedup']:.1f}x" if r.get("speedup", -1) > 0 else "N/A",
            f"{r['npu_tops']:.3f}" if r.get("npu_tops", -1) > 0 else "N/A",
            f"{r['hef_size_mb']:.1f}" if r.get("hef_size_mb", -1) > 0 else "N/A",
        ])

    return make_md_table(headers, rows)


def generate_comparison_table(results_dir: Path) -> str:
    """Generate cross-device comparison table."""
    report = json_load_safe(results_dir / "comparison" / "comparison_report.json")
    comparison = report.get("comparison", []) if isinstance(report, dict) else []
    if not comparison:
        return "*No comparison data available.*\n"

    headers = ["Model", "Hailo-8L FPS", "Coral FPS", "Jetson FPS", "RPi5 CPU",
               "Hailo FPS/W", "Coral FPS/W", "Jetson FPS/W"]
    rows = []
    for r in comparison:
        rows.append([
            r.get("model", ""),
            f"{r['hailo_npu_fps']:.0f}" if r.get("hailo_npu_fps", -1) > 0 else "N/A",
            f"{r['coral_fps']:.0f}" if r.get("coral_fps", -1) > 0 else "N/A",
            f"{r['jetson_fps']:.0f}" if r.get("jetson_fps", -1) > 0 else "N/A",
            f"{r['hailo_cpu_fps']:.0f}" if r.get("hailo_cpu_fps", -1) > 0 else "N/A",
            f"{r['hailo_fps_per_w']:.0f}" if r.get("hailo_fps_per_w", -1) > 0 else "N/A",
            f"{r['coral_fps_per_w']:.0f}" if r.get("coral_fps_per_w", -1) > 0 else "N/A",
            f"{r['jetson_fps_per_w']:.0f}" if r.get("jetson_fps_per_w", -1) > 0 else "N/A",
        ])

    return make_md_table(headers, rows)


def generate_thermal_summary(results_dir: Path) -> str:
    """Generate thermal analysis summary."""
    profiling_dir = results_dir / "profiling"
    analysis_files = list(profiling_dir.glob("thermal_analysis_*.json")) if profiling_dir.exists() else []

    if not analysis_files:
        return "*No thermal analysis data available.*\n"

    sections = []
    for f in analysis_files:
        data = json_load_safe(f)
        model = f.stem.replace("thermal_analysis_", "")

        for backend, info in data.items():
            if isinstance(info, dict) and "analysis" in info:
                a = info["analysis"]
                sections.append(f"""
**{model} ({backend.upper()})**
- Temperature: {a.get('temp_min_c', 'N/A')}°C → {a.get('temp_max_c', 'N/A')}°C (rise: {a.get('temp_rise_c', 'N/A')}°C)
- FPS: {a.get('fps_mean', 'N/A')} avg ± {a.get('fps_std', 'N/A')}
- Throttling: {'**YES** (' + str(a.get('fps_degradation_pct', 0)) + '% degradation)' if a.get('throttling_detected') else 'No'}
- Duration: {a.get('duration_s', 'N/A')}s, {a.get('total_inferences', 'N/A')} inferences
""")

    return "\n".join(sections) if sections else "*No thermal data processed.*\n"


def main():
    parser = argparse.ArgumentParser(description="Generate markdown report tables")
    parser.add_argument("--results-dir", type=Path, default=RESULTS_DIR)
    parser.add_argument("--output", type=Path, default=PROJECT_ROOT / "docs" / "tables.md")
    args = parser.parse_args()

    args.output.parent.mkdir(parents=True, exist_ok=True)

    sections = []

    sections.append("# Hailo-8L Benchmark Results — Tables\n")
    sections.append("*Auto-generated by `analysis/report_tables.py`*\n")

    sections.append("\n## 1. Operator Benchmark (Fase 1)\n")
    sections.append(generate_operator_table(args.results_dir))

    sections.append("\n\n## 2. Model Benchmark (Fase 2)\n")
    sections.append(generate_model_table(args.results_dir))

    sections.append("\n\n## 3. Thermal Analysis (Fase 3)\n")
    sections.append(generate_thermal_summary(args.results_dir))

    sections.append("\n\n## 4. Cross-Device Comparison (Fase 4)\n")
    sections.append(generate_comparison_table(args.results_dir))

    content = "\n".join(sections)
    with open(args.output, "w") as f:
        f.write(content)

    print(f"Tables generated: {args.output}")
    print(f"  ({len(content)} characters)")


if __name__ == "__main__":
    main()
