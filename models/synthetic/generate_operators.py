#!/usr/bin/env python3
"""
generate_operators.py — Genera modelos ONNX sintéticos que aíslan operadores individuales.

Cada modelo tiene un solo operador (o un bloque mínimo) para medir su rendimiento
en el Hailo-8L NPU vs CPU.

Uso:
    python models/synthetic/generate_operators.py [--output-dir models/synthetic/onnx]
"""

import argparse
import json
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

OUTPUT_DIR = Path(__file__).resolve().parent / "onnx"
MANIFEST_PATH = Path(__file__).resolve().parent / "operator_manifest.json"


def make_conv2d(name: str, cin: int, cout: int, kernel: int, stride: int,
                h: int = 224, w: int = 224, dilation: int = 1,
                groups: int = 1) -> tuple[onnx.ModelProto, dict]:
    """Generate a single Conv2D ONNX model."""
    pad = (kernel * dilation - dilation) // 2  # same padding

    X = helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, cin, h, w])

    # Weight initializer
    weight_shape = [cout, cin // groups, kernel, kernel]
    weight_data = np.random.randn(*weight_shape).astype(np.float32) * 0.01
    W = numpy_helper.from_array(weight_data, name="weight")

    # Bias initializer
    bias_data = np.zeros(cout, dtype=np.float32)
    B = numpy_helper.from_array(bias_data, name="bias")

    hout = (h + 2 * pad - dilation * (kernel - 1) - 1) // stride + 1
    wout = (w + 2 * pad - dilation * (kernel - 1) - 1) // stride + 1
    Y = helper.make_tensor_value_info("output", TensorProto.FLOAT, [1, cout, hout, wout])

    conv_node = helper.make_node(
        "Conv", ["input", "weight", "bias"], ["output"],
        kernel_shape=[kernel, kernel],
        strides=[stride, stride],
        pads=[pad, pad, pad, pad],
        dilations=[dilation, dilation],
        group=groups,
    )

    graph = helper.make_graph([conv_node], name, [X], [Y], initializer=[W, B])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 8

    meta = {
        "name": name,
        "op_type": "Conv2D",
        "input_shape": [1, cin, h, w],
        "output_shape": [1, cout, hout, wout],
        "params": {
            "channels_in": cin, "channels_out": cout,
            "kernel": kernel, "stride": stride,
            "dilation": dilation, "groups": groups,
            "padding": pad,
        },
    }
    return model, meta


def make_depthwise_conv2d(name: str, channels: int, kernel: int,
                          h: int = 224, w: int = 224) -> tuple[onnx.ModelProto, dict]:
    """Depthwise separable convolution (groups=channels)."""
    return make_conv2d(name, channels, channels, kernel, stride=1,
                       h=h, w=w, groups=channels)


def make_matmul(name: str, m: int, n: int, k: int) -> tuple[onnx.ModelProto, dict]:
    """Single MatMul operation."""
    A = helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, m, k])
    B_data = np.random.randn(k, n).astype(np.float32) * 0.01
    B_init = numpy_helper.from_array(B_data, name="weight")
    Y = helper.make_tensor_value_info("output", TensorProto.FLOAT, [1, m, n])

    node = helper.make_node("MatMul", ["input", "weight"], ["output"])
    graph = helper.make_graph([node], name, [A], [Y], initializer=[B_init])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 8

    meta = {
        "name": name, "op_type": "MatMul",
        "input_shape": [1, m, k], "output_shape": [1, m, n],
        "params": {"m": m, "n": n, "k": k},
    }
    return model, meta


def make_softmax(name: str, channels: int, h: int = 7, w: int = 7,
                 axis: int = 1) -> tuple[onnx.ModelProto, dict]:
    """Single Softmax operation."""
    X = helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, channels, h, w])
    Y = helper.make_tensor_value_info("output", TensorProto.FLOAT, [1, channels, h, w])

    node = helper.make_node("Softmax", ["input"], ["output"], axis=axis)
    graph = helper.make_graph([node], name, [X], [Y])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 8

    meta = {
        "name": name, "op_type": "Softmax",
        "input_shape": [1, channels, h, w],
        "params": {"channels": channels, "h": h, "w": w, "axis": axis},
    }
    return model, meta


def make_self_attention(name: str, seq_len: int, d_model: int,
                        num_heads: int = 1) -> tuple[onnx.ModelProto, dict]:
    """Self-attention block: Q*K^T -> Softmax -> *V."""
    d_head = d_model // num_heads

    Q = helper.make_tensor_value_info("input_q", TensorProto.FLOAT, [1, seq_len, d_model])
    K_data = np.random.randn(d_model, d_model).astype(np.float32) * 0.01
    V_data = np.random.randn(d_model, d_model).astype(np.float32) * 0.01
    K_init = numpy_helper.from_array(K_data, name="k_weight")
    V_init = numpy_helper.from_array(V_data, name="v_weight")

    # Q * K^T
    qk_node = helper.make_node("MatMul", ["input_q", "k_weight"], ["qk_scores"])

    # Scale constant
    scale_val = np.array(1.0 / np.sqrt(d_model), dtype=np.float32)
    scale_init = numpy_helper.from_array(scale_val, name="scale")
    scale_node = helper.make_node("Mul", ["qk_scores", "scale"], ["qk_scaled"])

    # Softmax
    softmax_node = helper.make_node("Softmax", ["qk_scaled"], ["attn_weights"], axis=-1)

    # Attention * V
    av_node = helper.make_node("MatMul", ["attn_weights", "v_weight"], ["output"])

    Y = helper.make_tensor_value_info("output", TensorProto.FLOAT, [1, seq_len, d_model])

    graph = helper.make_graph(
        [qk_node, scale_node, softmax_node, av_node],
        name, [Q], [Y],
        initializer=[K_init, V_init, scale_init],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 8

    meta = {
        "name": name, "op_type": "SelfAttention",
        "input_shape": [1, seq_len, d_model],
        "params": {"seq_len": seq_len, "d_model": d_model, "num_heads": num_heads},
    }
    return model, meta


def make_rnn_cell(name: str, cell_type: str, input_size: int,
                  hidden_size: int, seq_len: int = 16) -> tuple[onnx.ModelProto, dict]:
    """GRU or LSTM cell."""
    assert cell_type in ("GRU", "LSTM")

    num_directions = 1
    if cell_type == "GRU":
        num_gates = 3
    else:
        num_gates = 4

    X = helper.make_tensor_value_info("input", TensorProto.FLOAT,
                                       [seq_len, 1, input_size])

    # Weight W: [num_directions, num_gates*hidden_size, input_size]
    W_data = np.random.randn(num_directions, num_gates * hidden_size, input_size).astype(np.float32) * 0.01
    W_init = numpy_helper.from_array(W_data, name="W")

    # Recurrence weight R: [num_directions, num_gates*hidden_size, hidden_size]
    R_data = np.random.randn(num_directions, num_gates * hidden_size, hidden_size).astype(np.float32) * 0.01
    R_init = numpy_helper.from_array(R_data, name="R")

    # Bias B: [num_directions, 2*num_gates*hidden_size]
    B_data = np.zeros((num_directions, 2 * num_gates * hidden_size), dtype=np.float32)
    B_init = numpy_helper.from_array(B_data, name="B")

    Y = helper.make_tensor_value_info("output", TensorProto.FLOAT,
                                       [seq_len, num_directions, 1, hidden_size])

    node = helper.make_node(
        cell_type, ["input", "W", "R", "B"], ["output"],
        hidden_size=hidden_size,
    )

    graph = helper.make_graph([node], name, [X], [Y],
                               initializer=[W_init, R_init, B_init])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 8

    meta = {
        "name": name, "op_type": cell_type,
        "input_shape": [seq_len, 1, input_size],
        "params": {"input_size": input_size, "hidden_size": hidden_size, "seq_len": seq_len},
    }
    return model, meta


def make_batchnorm_relu(name: str, channels: int,
                        h: int = 56, w: int = 56) -> tuple[onnx.ModelProto, dict]:
    """BatchNorm + ReLU fused block."""
    X = helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, channels, h, w])
    Y = helper.make_tensor_value_info("output", TensorProto.FLOAT, [1, channels, h, w])

    # BN parameters
    scale = numpy_helper.from_array(np.ones(channels, dtype=np.float32), "scale")
    bias = numpy_helper.from_array(np.zeros(channels, dtype=np.float32), "bias")
    mean = numpy_helper.from_array(np.zeros(channels, dtype=np.float32), "mean")
    var = numpy_helper.from_array(np.ones(channels, dtype=np.float32), "var")

    bn_node = helper.make_node(
        "BatchNormalization",
        ["input", "scale", "bias", "mean", "var"], ["bn_out"],
        epsilon=1e-5,
    )
    relu_node = helper.make_node("Relu", ["bn_out"], ["output"])

    graph = helper.make_graph([bn_node, relu_node], name, [X], [Y],
                               initializer=[scale, bias, mean, var])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 8

    meta = {
        "name": name, "op_type": "BatchNorm_ReLU",
        "input_shape": [1, channels, h, w],
        "params": {"channels": channels, "h": h, "w": w},
    }
    return model, meta


def make_pool(name: str, pool_type: str, channels: int, kernel: int,
              h: int = 56, w: int = 56) -> tuple[onnx.ModelProto, dict]:
    """MaxPool or AveragePool."""
    assert pool_type in ("MaxPool", "AveragePool")

    X = helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, channels, h, w])
    hout = h // kernel
    wout = w // kernel
    Y = helper.make_tensor_value_info("output", TensorProto.FLOAT, [1, channels, hout, wout])

    node = helper.make_node(
        pool_type, ["input"], ["output"],
        kernel_shape=[kernel, kernel],
        strides=[kernel, kernel],
    )

    graph = helper.make_graph([node], name, [X], [Y])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 8

    meta = {
        "name": name, "op_type": pool_type,
        "input_shape": [1, channels, h, w],
        "params": {"channels": channels, "kernel": kernel, "h": h, "w": w},
    }
    return model, meta


def make_resize(name: str, channels: int, h: int = 28, w: int = 28,
                scale: float = 2.0,
                mode: str = "nearest") -> tuple[onnx.ModelProto, dict]:
    """Resize/Upsample operation."""
    X = helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, channels, h, w])
    hout = int(h * scale)
    wout = int(w * scale)
    Y = helper.make_tensor_value_info("output", TensorProto.FLOAT, [1, channels, hout, wout])

    # Empty ROI and scales
    roi = numpy_helper.from_array(np.array([], dtype=np.float32), "roi")
    scales = numpy_helper.from_array(
        np.array([1.0, 1.0, scale, scale], dtype=np.float32), "scales"
    )

    node = helper.make_node(
        "Resize", ["input", "roi", "scales"], ["output"],
        mode=mode,
    )

    graph = helper.make_graph([node], name, [X], [Y], initializer=[roi, scales])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 8

    meta = {
        "name": name, "op_type": "Resize",
        "input_shape": [1, channels, h, w],
        "output_shape": [1, channels, hout, wout],
        "params": {"channels": channels, "scale": scale, "mode": mode},
    }
    return model, meta


def make_concat(name: str, channels_list: list[int],
                h: int = 56, w: int = 56) -> tuple[onnx.ModelProto, dict]:
    """Concat along channel axis."""
    inputs = []
    for i, c in enumerate(channels_list):
        inp = helper.make_tensor_value_info(f"input_{i}", TensorProto.FLOAT, [1, c, h, w])
        inputs.append(inp)

    cout = sum(channels_list)
    Y = helper.make_tensor_value_info("output", TensorProto.FLOAT, [1, cout, h, w])

    node = helper.make_node(
        "Concat", [f"input_{i}" for i in range(len(channels_list))], ["output"],
        axis=1,
    )

    graph = helper.make_graph([node], name, inputs, [Y])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 8

    meta = {
        "name": name, "op_type": "Concat",
        "input_shape": [[1, c, h, w] for c in channels_list],
        "params": {"channels_list": channels_list, "axis": 1},
    }
    return model, meta


# ---------------------------------------------------------------------------
# Operator registry — all operators to generate
# ---------------------------------------------------------------------------

def get_operator_specs() -> list[tuple]:
    """Return list of (generator_fn, args, kwargs) for all operators."""
    specs = []

    # Conv2D variants
    for k in [1, 3, 5, 7]:
        for s in [1, 2]:
            specs.append((make_conv2d, [],
                          {"name": f"conv2d_{k}x{k}_s{s}", "cin": 64, "cout": 64,
                           "kernel": k, "stride": s, "h": 56, "w": 56}))

    # Conv2D dilated
    specs.append((make_conv2d, [],
                  {"name": "conv2d_3x3_dilated2", "cin": 64, "cout": 64,
                   "kernel": 3, "stride": 1, "dilation": 2, "h": 56, "w": 56}))

    # Depthwise Conv2D
    for k in [3, 5]:
        specs.append((make_depthwise_conv2d, [],
                      {"name": f"dwconv2d_{k}x{k}", "channels": 64, "kernel": k, "h": 56, "w": 56}))

    # MatMul
    for size in [(64, 64, 64), (128, 128, 128), (256, 256, 256), (512, 64, 512)]:
        m, n, k = size
        specs.append((make_matmul, [],
                      {"name": f"matmul_{m}x{n}x{k}", "m": m, "n": n, "k": k}))

    # Softmax
    specs.append((make_softmax, [],
                  {"name": "softmax_channel", "channels": 64, "h": 7, "w": 7, "axis": 1}))
    specs.append((make_softmax, [],
                  {"name": "softmax_spatial", "channels": 64, "h": 7, "w": 7, "axis": -1}))

    # Self-Attention
    for seq, d in [(16, 64), (32, 128), (64, 256)]:
        specs.append((make_self_attention, [],
                      {"name": f"attention_seq{seq}_d{d}", "seq_len": seq, "d_model": d}))

    # GRU
    for hs in [64, 128, 256]:
        specs.append((make_rnn_cell, [],
                      {"name": f"gru_h{hs}", "cell_type": "GRU",
                       "input_size": 64, "hidden_size": hs}))

    # LSTM
    for hs in [64, 128, 256]:
        specs.append((make_rnn_cell, [],
                      {"name": f"lstm_h{hs}", "cell_type": "LSTM",
                       "input_size": 64, "hidden_size": hs}))

    # BatchNorm + ReLU
    specs.append((make_batchnorm_relu, [],
                  {"name": "bn_relu_c64", "channels": 64}))
    specs.append((make_batchnorm_relu, [],
                  {"name": "bn_relu_c256", "channels": 256}))

    # Pooling
    for pool_type in ["MaxPool", "AveragePool"]:
        for k in [2, 3]:
            short = "maxpool" if pool_type == "MaxPool" else "avgpool"
            specs.append((make_pool, [],
                          {"name": f"{short}_{k}x{k}", "pool_type": pool_type,
                           "channels": 64, "kernel": k, "h": 56, "w": 56}))

    # Resize
    specs.append((make_resize, [],
                  {"name": "resize_nearest_2x", "channels": 64, "scale": 2.0, "mode": "nearest"}))
    specs.append((make_resize, [],
                  {"name": "resize_bilinear_2x", "channels": 64, "scale": 2.0, "mode": "linear"}))

    # Concat
    specs.append((make_concat, [],
                  {"name": "concat_3way", "channels_list": [32, 64, 32]}))

    return specs


def main():
    parser = argparse.ArgumentParser(description="Generate synthetic ONNX operator models")
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR,
                        help="Output directory for ONNX files")
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)

    specs = get_operator_specs()
    manifest = []

    print(f"Generating {len(specs)} synthetic operator models...")
    print(f"Output: {args.output_dir}")
    print()

    for gen_fn, gen_args, gen_kwargs in specs:
        name = gen_kwargs["name"]
        try:
            model, meta = gen_fn(*gen_args, **gen_kwargs)

            # Validate
            onnx.checker.check_model(model)

            # Save
            filepath = args.output_dir / f"{name}.onnx"
            onnx.save(model, str(filepath))

            meta["onnx_path"] = str(filepath)
            meta["onnx_size_bytes"] = filepath.stat().st_size
            manifest.append(meta)

            print(f"  [OK] {name} ({meta['onnx_size_bytes']:,} bytes)")

        except Exception as e:
            print(f"  [FAIL] {name}: {e}")
            manifest.append({"name": name, "error": str(e)})

    # Save manifest
    with open(MANIFEST_PATH, "w") as f:
        json.dump(manifest, f, indent=2)
    print(f"\nManifest saved to {MANIFEST_PATH}")
    print(f"Total: {len(manifest)} operators, "
          f"{sum(1 for m in manifest if 'error' not in m)} OK, "
          f"{sum(1 for m in manifest if 'error' in m)} failed")


if __name__ == "__main__":
    main()
