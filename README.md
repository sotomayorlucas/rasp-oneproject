# Hailo-8L on Raspberry Pi 5: 13 TOPS on Paper — What You Actually Get

> Comprehensive benchmarks exposing the gap between the Hailo-8L's **13 TOPS** marketing claim and real-world performance on Raspberry Pi 5.

**TL;DR:** Peak measured throughput is **1.52 TOPS** (11.7% of theoretical) on YOLOv8s. Best FPS: **355** (YOLOv6n HW-only). Zero thermal throttling. The Hailo-8L excels at power efficiency on lightweight detection models.

---

## Key Findings

| Metric | Claimed | Measured | Gap |
|--------|---------|----------|-----|
| **Peak TOPS** | 13.0 | 1.52 (YOLOv8s) | **88% unused** |
| **Typical TOPS** | 13.0 | 0.3 – 1.5 | 77–98% unused |
| **NPU Utilization** | 100% | 2.2 – 11.7% | Massive gap |

- **Best FPS:** YOLOv6n achieves **355 FPS** (HW-only) / **88 FPS** (end-to-end Python)
- **Zero thermal throttling** over 5 min sustained inference (+2.2 °C rise)
- **4x host overhead** on fast models — Python API is the bottleneck, not the NPU
- **19–47 FPS/W** efficiency — competitive with Jetson Orin Nano at 1/6 the power

---

## Hardware Setup

| Component | Specification |
|-----------|---------------|
| Host | Raspberry Pi 5 Model B (4x Cortex-A76 @ 2.4 GHz) |
| Accelerator | Hailo-8L (M.2 2242, PCIe Gen3 x1, 13 TOPS INT8) |
| OS | Debian Trixie (13), kernel 6.12 |
| Runtime | HailoRT v4.23.0 |
| TDP | 2.5 W (Hailo-8L) + ~5 W (RPi5) |

---

## Benchmark Results

### Model Performance (8 models)

| Model | Task | HW-only FPS | Python FPS | Overhead | Est. TOPS | Utilization |
|-------|------|:-----------:|:----------:|:--------:|:---------:|:-----------:|
| **YOLOv6n** | Detection | **355.2** | 88.0 | 4.0x | 0.976 | 7.5% |
| **SCRFD 2.5g** | Face Det. | **175.5** | 116.8 | 1.5x | 0.292 | 2.2% |
| YOLOv5n-seg | Inst. Seg. | 64.9 | 49.8 | 1.3x | 0.354 | 2.7% |
| YOLOv5s-face | Face Det. | 64.6 | 54.1 | 1.2x | 0.893 | 6.9% |
| YOLOx-S | Detection | 60.6 | 54.5 | 1.1x | 1.460 | 11.2% |
| **YOLOv8s** | Detection | 58.6 | **53.1** | 1.1x | **1.518** | **11.7%** |
| YOLOv8s-pose | Pose Est. | 50.3 | 49.1 | 1.0x | 1.404 | 10.8% |
| ResNet50 | Classif. | 47.5 | 47.7 | 1.0x | 0.367 | 2.8% |

> **HW-only** = pure NPU via `hailortcli` (no host overhead). **Python FPS** = end-to-end via `hailo_platform` API.

### FPS Comparison

![Model FPS Comparison](results/plots/model_fps_comparison.png)

### Thermal Stability

5-minute sustained inference on YOLOv6n: **56.5 °C → 58.7 °C** (+2.2 °C). FPS degradation: **-0.1%** (effectively zero).

![Thermal Throttling](results/plots/thermal_throttling.png)

### Cross-Device Comparison

| | Hailo-8L | Coral Edge TPU | Jetson Orin Nano |
|---|:---:|:---:|:---:|
| **TOPS (INT8)** | 13 | 4 | 40 |
| **Power** | 2.5 W | 2 W | 15 W |
| **Price** | ~$30 | ~$60 | ~$250 |
| **ResNet50 FPS** | 47.5 | 23.4 | 357 |
| **YOLOv8s FPS** | 58.6 | N/A | 100 |
| **YOLOv8s FPS/W** | **21.2** | N/A | 6.7 |

The Hailo-8L wins on **FPS/W for detection** (3.2x more efficient than Jetson on YOLOv8s) while costing 1/8 the price.

![Device Comparison](results/plots/device_comparison_fps.png)
![Power Efficiency](results/plots/device_comparison_efficiency.png)

### Operator Mapping (35 operators)

12 operator categories benchmarked on CPU (ARM Cortex-A76, FP32):

| Category | Variants | CPU Latency Range |
|----------|----------|:-----------------:|
| Conv2D | 1x1, 3x3, 5x5, 7x7; stride 1,2; dilated | 0.41 – 12.88 ms |
| DepthwiseConv2D | 3x3, 5x5 | 0.12 – 0.72 ms |
| MatMul | 64–512 dims | 0.02 – 0.31 ms |
| Softmax | channel, spatial | 0.03 – 0.06 ms |
| Self-Attention | seq 16/32/64 | 0.02 – 0.16 ms |
| GRU / LSTM | hidden 64/128/256 | 0.05 – 0.52 ms |
| BatchNorm + ReLU | 64ch, 256ch | 0.18 – 1.89 ms |
| Pooling | MaxPool, AvgPool 2x2, 3x3 | 0.04 – 0.14 ms |
| Resize | nearest, bilinear 2x | 0.16 – 0.30 ms |

> NPU compilation of individual operators requires the Hailo DFC (x86_64-only). See [DFC note](#note-on-hailo-dfc) below.

---

## Quick Start

```bash
# 1. Check hardware
bash scripts/check_hardware.sh

# 2. Install everything (HailoRT, Python deps, etc.)
bash setup.sh
source venv/bin/activate

# 3. Run benchmarks
python benchmarks/model_bench.py          # Phase 2: models on NPU
python benchmarks/thermal_bench.py --duration 300  # Phase 3: thermal
python analysis/plots.py                  # Generate plots
```

### Full Reproduction

```bash
# Phase 1: Operator baselines (CPU)
python models/synthetic/generate_operators.py
python benchmarks/operator_bench.py

# Phase 2: Model benchmarks (NPU)
python benchmarks/model_bench.py

# Phase 3: Profiling
python benchmarks/thermal_bench.py --duration 300
python benchmarks/bandwidth_bench.py

# Phase 4: Analysis & report
python analysis/comparison.py
python analysis/plots.py
python analysis/report_tables.py
```

---

## Project Structure

```
rasp-oneproject/
├── README.md
├── LICENSE
├── requirements.txt
├── setup.sh                        # One-shot installation
│
├── scripts/
│   ├── check_hardware.sh           # Hardware diagnostic
│   ├── install_hailo.sh            # Full toolchain installer
│   └── compile_hef.sh              # ONNX → HEF via Docker/QEMU
│
├── benchmarks/
│   ├── common.py                   # Shared utilities (timing, HailoNPURunner, I/O)
│   ├── operator_bench.py           # Phase 1: individual operators
│   ├── model_bench.py              # Phase 2: production models
│   ├── thermal_bench.py            # Phase 3: thermal throttling
│   ├── batch_bench.py              # Phase 3: batch size scaling
│   └── bandwidth_bench.py          # Phase 3: PCIe bandwidth
│
├── models/
│   ├── synthetic/
│   │   └── generate_operators.py   # Generate single-op ONNX models
│   └── real/
│       ├── download_model_zoo.sh   # Download Hailo pre-compiled HEFs
│       └── export_custom.py        # Export HuggingFace models to ONNX
│
├── analysis/
│   ├── comparison.py               # Hailo vs Coral vs Jetson
│   ├── plots.py                    # Generate all plots
│   └── report_tables.py            # Markdown tables
│
├── results/                        # All benchmark data (CSV, JSON, PNG)
│   ├── operators/                  # 35 operator CPU baselines
│   ├── models/                     # 8 model NPU benchmarks + hailortcli
│   ├── profiling/                  # Thermal, bandwidth data
│   ├── comparison/                 # Cross-device comparison
│   └── plots/                      # Generated visualizations
│
├── docs/
│   ├── report.tex                  # Full LaTeX report source
│   ├── report.pdf                  # Compiled 12-page PDF report
│   ├── report.md                   # Markdown version of report
│   └── tables.md                   # Standalone benchmark tables
│
└── docker/
    └── Dockerfile.dfc              # x86_64 DFC environment for ARM hosts
```

---

## Requirements

- **Hardware:** Raspberry Pi 5 + Hailo-8L M.2 HAT
- **OS:** Debian Bookworm or Trixie (64-bit)
- **Software:** HailoRT 4.20+, Python 3.11+

The `setup.sh` script handles all software installation automatically.

## Note on Hailo DFC

The Hailo Dataflow Compiler (DFC) — required to compile ONNX models to HEF — is **x86_64 only**. On the RPi5 (ARM), you can use Docker + QEMU emulation via `scripts/compile_hef.sh`, but compilation is ~10–30x slower. For production models, we use pre-compiled HEFs from the [Hailo Model Zoo](https://github.com/hailo-ai/hailo_model_zoo).

## Full Report

For detailed methodology, analysis, and discussion, see the **[full PDF report](docs/report.pdf)** (12 pages) or the [markdown version](docs/report.md).

## License

[MIT](LICENSE)
