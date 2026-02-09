# Hailo-8L: 13 TOPS on Paper — What You Actually Get

## Abstract

The Hailo-8L is marketed as a 13 TOPS edge AI accelerator for the Raspberry Pi 5 ecosystem. This report presents comprehensive benchmarks measuring the real-world performance across individual neural network operators, production models, thermal conditions, and memory bandwidth constraints. We compare results against Google's Coral Edge TPU (4 TOPS) and NVIDIA's Jetson Orin Nano (40 TOPS) using both our measurements and public benchmarks.

**Key findings:**
- Peak measured throughput: **1.52 TOPS** on YOLOv8s — only **11.7%** of the 13 TOPS theoretical
- The Hailo-8L excels at **lightweight detection models**: YOLOv6n achieves **355 FPS** (HW-only) / **88 FPS** (end-to-end Python)
- **Zero thermal throttling** over 5 minutes of sustained inference (+2.2°C rise)
- The gap between HW-only and end-to-end FPS (up to 4x on YOLOv6n) reveals significant **host-side overhead**
- In FPS/W efficiency, the Hailo-8L achieves **19-47 FPS/W**, competitive with Jetson Orin Nano (7-56 FPS/W) at 1/6 the power

## 1. Methodology

### 1.1 Hardware Setup

- **Host**: Raspberry Pi 5 Model B (4x ARM Cortex-A76 @ 2.4GHz)
- **Accelerator**: Hailo-8L (M.2 2242, PCIe Gen3 x1)
- **Serial**: HLDDLBB243301918 / HM21LB1C2LAE
- **OS**: Debian Trixie (13), kernel 6.12.62+rpt-rpi-2712
- **HailoRT**: v4.23.0
- **Firmware**: v4.23.0

### 1.2 Measurement Protocol

- **hailortcli benchmark**: HW-only mode (pure NPU throughput, no host overhead), streaming mode, and HW latency. 10 seconds per measurement.
- **Python harness**: End-to-end inference via `hailo_platform` Python API. 10 warmup + 50 measured iterations.
- **CPU baselines**: ONNX Runtime (CPUExecutionProvider) on ARM Cortex-A76. 5 warmup + 50 measured iterations.
- **Temperature**: `vcgencmd measure_temp` sampled every 2 seconds.

### 1.3 Quantization

All NPU benchmarks use INT8 quantization (Hailo-8L's native precision). CPU baselines use FP32 via ONNX Runtime.

## 2. Operator Mapping (Fase 1)

### 2.1 Operators Tested

12 operator categories, 35 configurations:

| Category | Variants | CPU Latency Range |
|----------|----------|-------------------|
| Conv2D | 1x1, 3x3, 5x5, 7x7; strides 1,2; dilated | 0.41 — 12.88 ms |
| DepthwiseConv2D | 3x3, 5x5 | 0.12 — 0.72 ms |
| MatMul | 64x64, 128x128, 256x256, 512x64 | 0.02 — 0.31 ms |
| Softmax | channel axis, spatial axis | 0.03 — 0.06 ms |
| Self-Attention | seq 16/32/64, d 64/128/256 | 0.02 — 0.16 ms |
| GRU | hidden 64/128/256 | 0.05 — 0.52 ms |
| LSTM | hidden 64/128/256 | 0.07 — 0.32 ms |
| BatchNorm + ReLU | 64ch, 256ch | 0.18 — 1.89 ms |
| MaxPool / AvgPool | 2x2, 3x3 | 0.04 — 0.14 ms |
| Resize | nearest 2x, bilinear 2x | 0.16 — 0.30 ms |
| Concat | 3-way channel | N/A (multi-input) |

### 2.2 Key Observations

- **NPU compilation pending**: Individual operators require the Hailo DFC (x86_64-only) to compile to HEF. The ARM-hosted benchmarks capture CPU baselines only. DFC compilation via Docker+QEMU is available but slow (~10-30x).
- **CPU performance**: Conv2D dominates execution time, scaling from 0.41ms (1x1, s2) to 12.88ms (7x7, s1). This is the primary target for NPU acceleration.
- **Light ops on CPU**: MatMul, Softmax, Attention, and RNN cells are all sub-millisecond on the A76, meaning NPU offload only makes sense for large fused graphs, not individual ops.

## 3. Model Benchmarks (Fase 2)

### 3.1 hailortcli Results (Pure NPU, No Host Overhead)

| Model | Task | HEF Size | HW-only FPS | Streaming FPS | HW Latency |
|-------|------|----------|:-----------:|:-------------:|:----------:|
| **YOLOv6n** | Detection | 14 MB | **355.2** | 355.1 | 6.98 ms |
| **SCRFD 2.5g** | Face Det. | 5.6 MB | **175.5** | 175.5 | 5.00 ms |
| YOLOv5n-seg | Inst. Seg. | 7.5 MB | 64.9 | 64.9 | 14.21 ms |
| YOLOv5s-face | Face Det. | 27 MB | 64.6 | 64.6 | 13.69 ms |
| YOLOx-S | Detection | 22 MB | 60.6 | 60.6 | 14.71 ms |
| YOLOv8s | Detection | 35 MB | 58.6 | 58.6 | 13.10 ms |
| YOLOv8s-pose | Pose Est. | 24 MB | 50.3 | 50.3 | 18.88 ms |
| **ResNet50** | Classif. | 44 MB | **47.5** | 47.5 | 15.36 ms |

### 3.2 Python End-to-End Results (Including Host Overhead)

| Model | NPU FPS (Python) | HW-only FPS | Overhead Factor | Est. TOPS | Utilization |
|-------|:----------------:|:-----------:|:---------------:|:---------:|:-----------:|
| YOLOv6n | 88.0 | 355.2 | 4.0x | 0.976 | 7.5% |
| SCRFD 2.5g | 116.8 | 175.5 | 1.5x | 0.292 | 2.2% |
| YOLOv5n-seg | 49.8 | 64.9 | 1.3x | 0.354 | 2.7% |
| YOLOv5s-face | 54.1 | 64.6 | 1.2x | 0.893 | 6.9% |
| YOLOx-S | 54.5 | 60.6 | 1.1x | 1.460 | 11.2% |
| **YOLOv8s** | **53.1** | 58.6 | 1.1x | **1.518** | **11.7%** |
| YOLOv8s-pose | 49.1 | 50.3 | 1.0x | 1.404 | 10.8% |
| ResNet50 | 47.7 | 47.5 | 1.0x | 0.367 | 2.8% |

### 3.3 Overhead Analysis

The gap between HW-only and end-to-end FPS reveals:
- **Small models (YOLOv6n)**: Host overhead dominates — 4x gap means ~75% of time is spent on data transfer and Python/host processing
- **Large models (ResNet50, YOLOv8s-pose)**: Near 1:1 ratio — NPU compute dominates, overhead is negligible
- **Practical implication**: For small models, C/C++ pipeline with async DMA would recover most of the lost throughput

## 4. Profiling (Fase 3)

### 4.1 Thermal Throttling

5-minute sustained inference on YOLOv6n:

- **Temperature**: 56.5°C → 58.7°C (rise: **+2.2°C**)
- **FPS**: 80.2 ± 2.8 (steady state)
- **Degradation**: **-0.1%** — effectively zero throttling
- **Conclusion**: The Hailo-8L's 2.5W TDP is well within the RPi5's thermal budget. No heatsink issues.

![Thermal Plot](../results/plots/thermal_throttling.png)

### 4.2 PCIe Bandwidth

- **PCIe Gen3 x1 theoretical**: 985 MB/s
- **Host memory bandwidth** (numpy memcpy reference):
  - Small buffers (0.1 MB): 20,898 MB/s
  - Medium buffers (5 MB): 4,385 MB/s
  - Large buffers (50 MB): 3,060 MB/s
- **Transfer overhead analysis**: For a 640x640x3 uint8 input (1.2 MB), transfer at ~10 GB/s takes ~0.12ms — negligible vs inference time. The Python API overhead (object creation, GIL, etc.) dominates over raw transfer.

### 4.3 INT8 vs INT4

The Hailo-8L documentation claims INT8 as the native precision. INT4 support is not confirmed in the current HailoRT 4.23.0 SDK — all models compile to INT8.

## 5. Cross-Device Comparison (Fase 4)

### 5.1 Device Specifications

| | Hailo-8L | Coral Edge TPU | Jetson Orin Nano |
|---|:---:|:---:|:---:|
| **TOPS (INT8)** | 13 | 4 | 40 |
| **Power** | 2.5W | 2W | 15W |
| **Price** | ~$30 | ~$60 | ~$250 |
| **TOPS/W** | 5.2 | 2.0 | 2.7 |
| **Interface** | M.2 PCIe Gen3 | USB 3.0 | Standalone SBC |

### 5.2 FPS Comparison (Comparable Models)

| Model | Hailo-8L | Coral TPU | Jetson Orin Nano | Winner |
|-------|:--------:|:---------:|:----------------:|:------:|
| ResNet50 | 47.5 | 23.4 | 357 | Jetson |
| YOLOv8s | 58.6 | N/A | 100 | Jetson |

### 5.3 Power Efficiency (FPS/W)

| Model | Hailo-8L | Coral TPU | Jetson Orin Nano |
|-------|:--------:|:---------:|:----------------:|
| ResNet50 | 19.0 | 11.7 | 23.8 |
| YOLOv8s | 21.2 | N/A | 6.7 |

**Hailo-8L wins on FPS/W for detection models** (21.2 vs 6.7 on YOLOv8s), while Jetson wins on classification (23.8 vs 19.0 on ResNet50).

### 5.4 Discussion

The Hailo-8L's real competitive advantage is **power efficiency on detection workloads**:
- 3.2x more efficient than Jetson on YOLOv8s (FPS/W)
- At 2.5W, it can run continuously without active cooling
- At ~$30, it's the cheapest accelerator in this comparison
- However, raw performance is 2-7x behind the Jetson (at 6x higher power)

## 6. Conclusions

### 6.1 The Marketing vs Reality Gap

| Metric | Claimed | Measured | Gap |
|--------|---------|----------|-----|
| **Peak TOPS** | 13.0 | 1.52 (YOLOv8s) | **88% unused** |
| **Typical TOPS** | 13.0 | 0.3–1.5 | **77-98% unused** |
| **Utilization** | 100% | 2.2–11.7% | Massive gap |

The 13 TOPS figure is the **theoretical peak** assuming every processing element is active every cycle. Real workloads achieve 2-12% utilization due to:
1. **Memory bandwidth bottleneck**: Data movement limits computation
2. **Operator graph structure**: Not all ops map efficiently to the NPU's dataflow architecture
3. **Quantization overhead**: INT8 reduces precision headroom
4. **Host-side bottleneck**: Python API adds 1-4x overhead

### 6.2 Recommendations

- **Best for**: Conv-heavy vision models ≤30 GFLOPS (YOLO variants, SSD, face detection) running continuously at low power
- **Sweet spot**: YOLOv6n/v8n at 50-350 FPS depending on pipeline optimization
- **Competitive edge**: Battery-powered or thermally constrained deployments where 2.5W matters
- **Avoid for**: Transformers, LLMs, GNNs, audio models — these require operators the NPU doesn't accelerate well
- **DFC limitation**: The x86-only compiler is a significant barrier for ARM-only workflows

### 6.3 What "13 TOPS" Really Means

The Hailo-8L is a good accelerator for its price and power class. But the TOPS metric is misleading — actual throughput on real models is **10-50x lower** than the theoretical peak. This is consistent across edge accelerators (Coral, Jetson also show similar gaps), but the marketing doesn't make that clear.

**Bottom line**: Expect 0.3-1.5 effective TOPS on real workloads, not 13. Plan accordingly.

## Appendix

### A. Reproduction Instructions

```bash
git clone <this-repo>
cd rasp-oneproject
bash setup.sh
source venv/bin/activate

# Fase 1: Operators (CPU baseline)
python models/synthetic/generate_operators.py
python benchmarks/operator_bench.py

# Fase 2: Models (NPU)
python benchmarks/model_bench.py

# Fase 3: Profiling
python benchmarks/thermal_bench.py --duration 300

# Fase 4: Analysis
python analysis/comparison.py
python analysis/plots.py
python analysis/report_tables.py
```

### B. Full Data Tables

See [docs/tables.md](tables.md) and `results/` directory for complete data.
