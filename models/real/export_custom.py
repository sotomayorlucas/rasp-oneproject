#!/usr/bin/env python3
"""
export_custom.py — Export custom models to ONNX for Hailo-8L compilation.

Exports models that are NOT in the Hailo Model Zoo:
  - Whisper-tiny (audio → text)
  - EnCodec (audio codec)
  - DistilBERT (NLP)
  - TinyLlama (LLM, quantized)
  - GAT / GCN (graph neural networks)

These require compilation with the Hailo DFC and are expected to have
varying degrees of compatibility with the Hailo-8L NPU.

Uso:
    python models/real/export_custom.py [--output-dir models/real/onnx]
"""

import argparse
import json
from pathlib import Path

import numpy as np

OUTPUT_DIR = Path(__file__).resolve().parent / "onnx"
MANIFEST_PATH = Path(__file__).resolve().parent / "custom_model_manifest.json"


def export_whisper_tiny(output_dir: Path) -> dict | None:
    """Export Whisper-tiny encoder to ONNX."""
    try:
        import torch
        from transformers import WhisperModel, WhisperConfig

        print("  Loading Whisper-tiny...")
        config = WhisperConfig.from_pretrained("openai/whisper-tiny")
        model = WhisperModel.from_pretrained("openai/whisper-tiny")
        encoder = model.encoder
        encoder.eval()

        # Whisper encoder input: mel spectrogram [batch, n_mels, seq_len]
        dummy_input = torch.randn(1, 80, 3000)  # 30 seconds of audio

        onnx_path = output_dir / "whisper_tiny_encoder.onnx"
        print(f"  Exporting to {onnx_path}...")

        torch.onnx.export(
            encoder, dummy_input, str(onnx_path),
            input_names=["input_features"],
            output_names=["encoder_output"],
            dynamic_axes={"input_features": {2: "seq_len"}},
            opset_version=17,
            do_constant_folding=True,
        )

        return {
            "name": "whisper_tiny_encoder",
            "model_family": "whisper",
            "task": "audio_encoding",
            "input_shape": [1, 80, 3000],
            "onnx_path": str(onnx_path),
            "onnx_size_bytes": onnx_path.stat().st_size,
            "source": "openai/whisper-tiny",
            "notes": "Encoder only, decoder not exported",
        }

    except ImportError as e:
        print(f"  [SKIP] Missing dependency: {e}")
        return None
    except Exception as e:
        print(f"  [FAIL] {e}")
        return None


def export_distilbert(output_dir: Path) -> dict | None:
    """Export DistilBERT to ONNX."""
    try:
        import torch
        from transformers import DistilBertModel

        print("  Loading DistilBERT...")
        model = DistilBertModel.from_pretrained("distilbert-base-uncased")
        model.eval()

        # Input: token IDs [batch, seq_len]
        seq_len = 128
        dummy_input = torch.randint(0, 30522, (1, seq_len))
        attention_mask = torch.ones(1, seq_len, dtype=torch.long)

        onnx_path = output_dir / "distilbert.onnx"
        print(f"  Exporting to {onnx_path}...")

        torch.onnx.export(
            model, (dummy_input, attention_mask), str(onnx_path),
            input_names=["input_ids", "attention_mask"],
            output_names=["last_hidden_state"],
            dynamic_axes={
                "input_ids": {0: "batch", 1: "seq_len"},
                "attention_mask": {0: "batch", 1: "seq_len"},
            },
            opset_version=17,
            do_constant_folding=True,
        )

        return {
            "name": "distilbert",
            "model_family": "transformer",
            "task": "text_encoding",
            "input_shape": [1, seq_len],
            "onnx_path": str(onnx_path),
            "onnx_size_bytes": onnx_path.stat().st_size,
            "source": "distilbert-base-uncased",
        }

    except ImportError as e:
        print(f"  [SKIP] Missing dependency: {e}")
        return None
    except Exception as e:
        print(f"  [FAIL] {e}")
        return None


def export_simple_gat(output_dir: Path) -> dict | None:
    """Export a simple Graph Attention Network to ONNX.

    Since GAT uses sparse operations, we implement a dense version
    that approximates the attention mechanism on a fixed-size graph.
    """
    try:
        import torch
        import torch.nn as nn

        class SimpleGAT(nn.Module):
            """Dense GAT layer for fixed-size graph."""
            def __init__(self, in_features: int, out_features: int,
                         num_nodes: int, num_heads: int = 4):
                super().__init__()
                self.num_heads = num_heads
                self.head_dim = out_features // num_heads
                self.num_nodes = num_nodes

                self.W = nn.Linear(in_features, out_features, bias=False)
                self.a_src = nn.Parameter(torch.randn(num_heads, self.head_dim))
                self.a_dst = nn.Parameter(torch.randn(num_heads, self.head_dim))
                self.leaky_relu = nn.LeakyReLU(0.2)

            def forward(self, x, adj):
                # x: [batch, num_nodes, in_features]
                # adj: [batch, num_nodes, num_nodes] (adjacency matrix)
                h = self.W(x)  # [batch, N, out_features]
                B, N, F = h.shape
                h = h.view(B, N, self.num_heads, self.head_dim)

                # Attention scores
                e_src = (h * self.a_src).sum(dim=-1, keepdim=True)  # [B, N, heads, 1]
                e_dst = (h * self.a_dst).sum(dim=-1, keepdim=True)  # [B, N, heads, 1]

                # Broadcast: e_src[i] + e_dst[j] for all i,j
                e = e_src + e_dst.transpose(1, 2).reshape(B, 1, self.num_heads, N)
                e = self.leaky_relu(e.squeeze(-1))

                # Mask with adjacency
                mask = adj.unsqueeze(2).expand_as(e.permute(0, 3, 2, 1)).permute(0, 3, 2, 1)
                e = e.masked_fill(mask == 0, float('-inf'))

                # Softmax attention
                alpha = torch.softmax(e, dim=-1)

                # Aggregate
                # Simplified: just use the attention-weighted sum
                h_flat = h.view(B, N, -1)
                out = torch.bmm(alpha.mean(dim=2), h_flat)

                return out

        num_nodes = 64
        in_features = 32
        out_features = 32
        model = SimpleGAT(in_features, out_features, num_nodes, num_heads=4)
        model.eval()

        x = torch.randn(1, num_nodes, in_features)
        adj = (torch.rand(1, num_nodes, num_nodes) > 0.7).float()  # Sparse adjacency

        onnx_path = output_dir / "simple_gat.onnx"
        print(f"  Exporting GAT to {onnx_path}...")

        torch.onnx.export(
            model, (x, adj), str(onnx_path),
            input_names=["node_features", "adjacency"],
            output_names=["output"],
            opset_version=17,
            do_constant_folding=True,
        )

        return {
            "name": "simple_gat",
            "model_family": "gnn",
            "task": "node_classification",
            "input_shape": {"nodes": [1, num_nodes, in_features],
                            "adj": [1, num_nodes, num_nodes]},
            "onnx_path": str(onnx_path),
            "onnx_size_bytes": onnx_path.stat().st_size,
            "source": "custom",
            "notes": "Dense GAT approximation (no sparse ops for NPU compat)",
        }

    except ImportError as e:
        print(f"  [SKIP] Missing dependency: {e}")
        return None
    except Exception as e:
        print(f"  [FAIL] {e}")
        return None


def export_simple_gcn(output_dir: Path) -> dict | None:
    """Export a simple Graph Convolutional Network to ONNX."""
    try:
        import torch
        import torch.nn as nn

        class SimpleGCN(nn.Module):
            """Dense GCN for fixed-size graph (no sparse ops)."""
            def __init__(self, in_features: int, hidden: int, out_features: int):
                super().__init__()
                self.fc1 = nn.Linear(in_features, hidden)
                self.fc2 = nn.Linear(hidden, out_features)
                self.relu = nn.ReLU()

            def forward(self, x, adj_norm):
                # x: [batch, num_nodes, in_features]
                # adj_norm: [batch, num_nodes, num_nodes] (normalized adjacency)
                h = torch.bmm(adj_norm, x)  # Neighborhood aggregation
                h = self.relu(self.fc1(h))
                h = torch.bmm(adj_norm, h)
                h = self.fc2(h)
                return h

        num_nodes = 64
        in_features = 32
        hidden = 64
        out_features = 16
        model = SimpleGCN(in_features, hidden, out_features)
        model.eval()

        x = torch.randn(1, num_nodes, in_features)
        # Normalized adjacency (D^{-1/2} A D^{-1/2})
        adj = (torch.rand(1, num_nodes, num_nodes) > 0.7).float()
        adj = adj + adj.transpose(1, 2)  # Symmetric
        deg = adj.sum(dim=-1, keepdim=True).clamp(min=1)
        adj_norm = adj / deg

        onnx_path = output_dir / "simple_gcn.onnx"
        print(f"  Exporting GCN to {onnx_path}...")

        torch.onnx.export(
            model, (x, adj_norm), str(onnx_path),
            input_names=["node_features", "adj_normalized"],
            output_names=["output"],
            opset_version=17,
            do_constant_folding=True,
        )

        return {
            "name": "simple_gcn",
            "model_family": "gnn",
            "task": "node_classification",
            "input_shape": {"nodes": [1, num_nodes, in_features],
                            "adj": [1, num_nodes, num_nodes]},
            "onnx_path": str(onnx_path),
            "onnx_size_bytes": onnx_path.stat().st_size,
            "source": "custom",
        }

    except ImportError as e:
        print(f"  [SKIP] Missing dependency: {e}")
        return None
    except Exception as e:
        print(f"  [FAIL] {e}")
        return None


def export_tinyllama_stub(output_dir: Path) -> dict | None:
    """Export a minimal TinyLlama-like model to ONNX.

    Full TinyLlama (1.1B params) is too large for Hailo-8L.
    We export a scaled-down version to test transformer compilation.
    """
    try:
        import torch
        import torch.nn as nn

        class MiniLlama(nn.Module):
            """Minimal Llama-like architecture for compilation testing."""
            def __init__(self, vocab_size=1000, d_model=128, n_heads=4,
                         n_layers=2, seq_len=64):
                super().__init__()
                self.embed = nn.Embedding(vocab_size, d_model)
                self.layers = nn.ModuleList([
                    nn.TransformerEncoderLayer(
                        d_model=d_model, nhead=n_heads,
                        dim_feedforward=d_model * 4,
                        batch_first=True, dropout=0.0,
                    )
                    for _ in range(n_layers)
                ])
                self.head = nn.Linear(d_model, vocab_size)

            def forward(self, x):
                h = self.embed(x)
                for layer in self.layers:
                    h = layer(h)
                return self.head(h)

        model = MiniLlama()
        model.eval()

        dummy_input = torch.randint(0, 1000, (1, 64))
        onnx_path = output_dir / "mini_llama.onnx"
        print(f"  Exporting MiniLlama to {onnx_path}...")

        torch.onnx.export(
            model, dummy_input, str(onnx_path),
            input_names=["input_ids"],
            output_names=["logits"],
            opset_version=17,
            do_constant_folding=True,
        )

        return {
            "name": "mini_llama",
            "model_family": "llm",
            "task": "text_generation",
            "input_shape": [1, 64],
            "onnx_path": str(onnx_path),
            "onnx_size_bytes": onnx_path.stat().st_size,
            "source": "custom (mini Llama-like)",
            "notes": "Scaled down for Hailo-8L. 2 layers, d_model=128, 4 heads.",
        }

    except ImportError as e:
        print(f"  [SKIP] Missing dependency: {e}")
        return None
    except Exception as e:
        print(f"  [FAIL] {e}")
        return None


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

EXPORTERS = [
    ("Whisper-tiny (encoder)", export_whisper_tiny),
    ("DistilBERT", export_distilbert),
    ("GAT (dense)", export_simple_gat),
    ("GCN (dense)", export_simple_gcn),
    ("MiniLlama (scaled TinyLlama)", export_tinyllama_stub),
]


def main():
    parser = argparse.ArgumentParser(description="Export custom models to ONNX")
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 60)
    print(" Custom Model Export to ONNX")
    print("=" * 60)
    print(f"  Output: {args.output_dir}")
    print()

    manifest = []

    for name, exporter in EXPORTERS:
        print(f"--- {name} ---")
        result = exporter(args.output_dir)
        if result:
            manifest.append(result)
            size_mb = result["onnx_size_bytes"] / (1024 * 1024)
            print(f"  [OK] {result['onnx_path']} ({size_mb:.1f} MB)")
        else:
            manifest.append({"name": name, "error": "export failed"})
        print()

    # Save manifest
    with open(MANIFEST_PATH, "w") as f:
        json.dump(manifest, f, indent=2)
    print(f"Manifest saved to {MANIFEST_PATH}")

    ok = sum(1 for m in manifest if "error" not in m)
    print(f"Total: {ok}/{len(manifest)} models exported successfully")


if __name__ == "__main__":
    main()
