"""
Module 1: Memory Scaling Demonstration
Shows BDH's O(n×d) constant memory vs Transformer's linear KV-cache growth.
Uses pre-computed data from Kaggle experiments + live sparsity analysis.
"""

import json
import os

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots


DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data")


def load_scaling_data():
    """Load pre-computed scaling benchmark data."""
    path = os.path.join(DATA_DIR, "scaling_results.json")
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def create_memory_chart(data):
    """Create the main memory scaling comparison chart."""
    benchmarks = data["benchmarks"]
    lengths = benchmarks["context_lengths"]
    bdh_mem = benchmarks["bdh"]["memory_mb"]
    trans_mem = benchmarks["transformer"]["memory_mb"]

    fig = go.Figure()

    # BDH line — flat, showing constant memory
    fig.add_trace(
        go.Scatter(
            x=lengths,
            y=bdh_mem,
            mode="lines+markers",
            name="BDH (Synaptic State)",
            line=dict(color="#00d4aa", width=3),
            marker=dict(size=10, symbol="circle"),
            hovertemplate="Context: %{x:,} tokens<br>Memory: %{y} MB<extra>BDH</extra>",
        )
    )

    # Transformer line — rising, then OOM
    trans_valid = [(l, m) for l, m in zip(lengths, trans_mem) if m is not None]
    trans_oom = [(l, m) for l, m in zip(lengths, trans_mem) if m is None]

    if trans_valid:
        tx, ty = zip(*trans_valid)
        fig.add_trace(
            go.Scatter(
                x=list(tx),
                y=list(ty),
                mode="lines+markers",
                name="Transformer (KV-Cache)",
                line=dict(color="#ff4444", width=3),
                marker=dict(size=10, symbol="square"),
                hovertemplate="Context: %{x:,} tokens<br>Memory: %{y} MB<extra>Transformer</extra>",
            )
        )

    # OOM markers
    oom_at = benchmarks["transformer"].get("oom_at_length")
    if oom_at and trans_valid:
        last_valid_mem = trans_valid[-1][1]
        oom_lengths = [l for l in lengths if l >= oom_at]
        fig.add_trace(
            go.Scatter(
                x=oom_lengths,
                y=[last_valid_mem * 1.3] * len(oom_lengths),
                mode="markers+text",
                name="OOM Crash",
                marker=dict(size=18, color="#ff4444", symbol="x-thin", line=dict(width=3, color="#ff4444")),
                text=["OOM ✕"] * len(oom_lengths),
                textposition="top center",
                textfont=dict(color="#ff4444", size=12),
                hovertemplate="CRASHED at %{x:,} tokens<br>Out of Memory!<extra>OOM</extra>",
            )
        )

    # T4 GPU limit line
    fig.add_hline(
        y=15360,
        line_dash="dash",
        line_color="rgba(255,255,255,0.3)",
        annotation_text="T4 GPU VRAM Limit (15 GB)",
        annotation_position="top right",
        annotation_font=dict(color="rgba(255,255,255,0.5)", size=11),
    )

    fig.update_layout(
        title=dict(
            text="Memory Usage vs Context Length",
            font=dict(size=20, color="#F0E6D3"),
        ),
        xaxis=dict(
            title="Context Length (tokens)",
            type="log",
            gridcolor="rgba(255,255,255,0.1)",
            tickfont=dict(color="#C9B99A"),
            title_font=dict(color="#C9B99A"),
        ),
        yaxis=dict(
            title="GPU Memory (MB)",
            type="log",
            gridcolor="rgba(255,255,255,0.1)",
            tickfont=dict(color="#C9B99A"),
            title_font=dict(color="#C9B99A"),
        ),
        plot_bgcolor="#0d0d1a",
        paper_bgcolor="#0a0a0f",
        legend=dict(
            font=dict(color="#F0E6D3"),
            bgcolor="rgba(0,0,0,0.5)",
            bordercolor="rgba(255,255,255,0.2)",
        ),
        hovermode="x unified",
        height=500,
    )

    return fig


def create_time_chart(data):
    """Create inference time per token comparison chart."""
    benchmarks = data["benchmarks"]
    lengths = benchmarks["context_lengths"]
    bdh_time = benchmarks["bdh"]["time_per_token_ms"]
    trans_time = benchmarks["transformer"]["time_per_token_ms"]

    fig = go.Figure()

    fig.add_trace(
        go.Scatter(
            x=lengths,
            y=bdh_time,
            mode="lines+markers",
            name="BDH",
            line=dict(color="#00d4aa", width=3),
            marker=dict(size=10),
            hovertemplate="Context: %{x:,} tokens<br>Time: %{y:.1f} ms/token<extra>BDH</extra>",
        )
    )

    trans_valid = [(l, t) for l, t in zip(lengths, trans_time) if t is not None]
    if trans_valid:
        tx, ty = zip(*trans_valid)
        fig.add_trace(
            go.Scatter(
                x=list(tx),
                y=list(ty),
                mode="lines+markers",
                name="Transformer",
                line=dict(color="#ff4444", width=3),
                marker=dict(size=10),
                hovertemplate="Context: %{x:,} tokens<br>Time: %{y:.1f} ms/token<extra>Transformer</extra>",
            )
        )

    fig.update_layout(
        title=dict(
            text="Inference Time per Token vs Context Length",
            font=dict(size=20, color="#F0E6D3"),
        ),
        xaxis=dict(
            title="Context Length (tokens)",
            type="log",
            gridcolor="rgba(255,255,255,0.1)",
            tickfont=dict(color="#C9B99A"),
            title_font=dict(color="#C9B99A"),
        ),
        yaxis=dict(
            title="Time per Token (ms)",
            type="log",
            gridcolor="rgba(255,255,255,0.1)",
            tickfont=dict(color="#C9B99A"),
            title_font=dict(color="#C9B99A"),
        ),
        plot_bgcolor="#0d0d1a",
        paper_bgcolor="#0a0a0f",
        legend=dict(font=dict(color="#F0E6D3"), bgcolor="rgba(0,0,0,0.5)"),
        height=450,
    )

    return fig


def create_sparsity_evolution_chart(data):
    """Create sparsity evolution during training chart."""
    evo = data["sparsity_evolution"]
    steps = evo["steps"]

    fig = go.Figure()

    fig.add_trace(
        go.Scatter(
            x=steps,
            y=evo["x_sparse_sparsity_pct"],
            mode="lines+markers",
            name="x_sparse (ReLU activations)",
            line=dict(color="#00d4aa", width=2),
            marker=dict(size=8),
        )
    )

    fig.add_trace(
        go.Scatter(
            x=steps,
            y=evo["y_sparse_sparsity_pct"],
            mode="lines+markers",
            name="y_sparse (Context activations)",
            line=dict(color="#7b2d8b", width=2),
            marker=dict(size=8),
        )
    )

    fig.add_trace(
        go.Scatter(
            x=steps,
            y=evo["sigma_sparsity_pct"],
            mode="lines+markers",
            name="σ (Hebbian synaptic product)",
            line=dict(color="#d4af37", width=2, dash="dot"),
            marker=dict(size=8),
        )
    )

    # Training loss on secondary y-axis
    fig.add_trace(
        go.Scatter(
            x=steps,
            y=evo["training_loss"],
            mode="lines",
            name="Training Loss",
            line=dict(color="rgba(255,255,255,0.3)", width=1, dash="dash"),
            yaxis="y2",
        )
    )

    fig.update_layout(
        title=dict(
            text="Sparsity Evolution During Training",
            font=dict(size=20, color="#F0E6D3"),
        ),
        xaxis=dict(
            title="Training Step",
            gridcolor="rgba(255,255,255,0.1)",
            tickfont=dict(color="#C9B99A"),
            title_font=dict(color="#C9B99A"),
        ),
        yaxis=dict(
            title="Sparsity (% zero activations)",
            gridcolor="rgba(255,255,255,0.1)",
            tickfont=dict(color="#C9B99A"),
            title_font=dict(color="#C9B99A"),
            range=[40, 100],
        ),
        yaxis2=dict(
            title="Training Loss",
            overlaying="y",
            side="right",
            tickfont=dict(color="rgba(255,255,255,0.4)"),
            title_font=dict(color="rgba(255,255,255,0.4)"),
        ),
        plot_bgcolor="#0d0d1a",
        paper_bgcolor="#0a0a0f",
        legend=dict(
            font=dict(color="#F0E6D3"),
            bgcolor="rgba(0,0,0,0.5)",
            x=0.5,
            y=-0.2,
            orientation="h",
            xanchor="center",
        ),
        height=450,
    )

    return fig


def create_sparsity_comparison_bar(data):
    """Create a bar chart comparing BDH vs Transformer activation density."""
    bdh_sparsity = data["key_findings"]["bdh_final_sparsity_pct"]
    trans_sparsity = data["key_findings"]["transformer_final_sparsity_pct"]

    # Convert sparsity to activation density (% active)
    bdh_active = 100 - bdh_sparsity
    trans_active = 100 - trans_sparsity

    fig = go.Figure()

    fig.add_trace(
        go.Bar(
            x=["BDH"],
            y=[bdh_active],
            name="BDH",
            marker_color="#00d4aa",
            text=[f"{bdh_active:.1f}%"],
            textposition="outside",
            textfont=dict(color="#00d4aa", size=16),
            width=0.4,
        )
    )

    fig.add_trace(
        go.Bar(
            x=["Transformer"],
            y=[trans_active],
            name="Transformer",
            marker_color="#ff4444",
            text=[f"{trans_active:.1f}%"],
            textposition="outside",
            textfont=dict(color="#ff4444", size=16),
            width=0.4,
        )
    )

    fig.update_layout(
        title=dict(
            text="Active Neurons (% non-zero) — Lower is More Efficient",
            font=dict(size=18, color="#F0E6D3"),
        ),
        yaxis=dict(
            title="% Active Neurons",
            range=[0, 100],
            gridcolor="rgba(255,255,255,0.1)",
            tickfont=dict(color="#C9B99A"),
            title_font=dict(color="#C9B99A"),
        ),
        xaxis=dict(tickfont=dict(color="#F0E6D3", size=14)),
        plot_bgcolor="#0d0d1a",
        paper_bgcolor="#0a0a0f",
        showlegend=False,
        height=350,
        bargap=0.3,
    )

    return fig


def create_live_sparsity_heatmap(model, text="To be or not to be, that is the question"):
    """Generate a live sparsity heatmap from actual model inference."""
    import torch

    tokens = torch.tensor(bytearray(text, "utf-8"), dtype=torch.long).unsqueeze(0)

    model.capture_mode = True
    model.reset_capture()

    with torch.no_grad():
        model(tokens)

    model.capture_mode = False

    # Get activation maps from all layers
    x_sparse_maps = [
        act for act in model.captured["activations"] if act["type"] == "x_sparse"
    ]

    if not x_sparse_maps:
        return None, "No activation data captured"

    # Create heatmap for layer 0 (first 128 neurons for clarity)
    act_map = x_sparse_maps[0]["map"]  # [T, N]
    n_show = min(128, act_map.shape[1])

    fig = go.Figure(
        data=go.Heatmap(
            z=act_map[:, :n_show].T,
            colorscale="Viridis",
            showscale=True,
            colorbar=dict(
                title="Activation",
                title_font=dict(color="#F0E6D3"),
                tickfont=dict(color="#C9B99A"),
            ),
        )
    )

    # Sparsity stats
    sparsity_stats = []
    for act in x_sparse_maps:
        sparsity_stats.append(f"Layer {act['layer']}: {act['sparsity_pct']:.1f}% sparse")

    fig.update_layout(
        title=dict(
            text=f"Live Activation Heatmap — Layer 0 (first {n_show} neurons)",
            font=dict(size=16, color="#F0E6D3"),
        ),
        xaxis=dict(
            title="Token Position",
            tickfont=dict(color="#C9B99A"),
            title_font=dict(color="#C9B99A"),
        ),
        yaxis=dict(
            title="Neuron Index",
            tickfont=dict(color="#C9B99A"),
            title_font=dict(color="#C9B99A"),
        ),
        plot_bgcolor="#0d0d1a",
        paper_bgcolor="#0a0a0f",
        height=400,
    )

    stats_text = "**Live Sparsity (from model)**\n" + "\n".join(sparsity_stats)
    return fig, stats_text


def get_key_stats_markdown(data):
    """Generate key statistics as formatted markdown for display."""
    kf = data["key_findings"]
    meta = data["metadata"]

    # Show data provenance
    data_source = meta.get("data_source", "unknown")
    if data_source == "paper_informed_estimates":
        provenance = (
            "⚠️ *Data below is based on paper-informed estimates with matched model "
            "configurations ([arXiv:2509.26507](https://arxiv.org/abs/2509.26507)). "
            "Run `notebooks/train_and_benchmark.py` on Kaggle T4 GPU to generate "
            "empirical measurements.*"
        )
    else:
        provenance = (
            "✅ *Data measured empirically on GPU using `torch.cuda.max_memory_allocated()`. "
            f"See [{meta.get('gpu', 'GPU')}] benchmarks.*"
        )

    stats = f"""
## 🔑 Key Findings

{provenance}

| Metric | BDH | Transformer |
|--------|-----|-------------|
| Memory at 50k tokens | **{kf['bdh_50k_memory_mb']} MB** | ❌ OOM |
| OOM crash point | Never (tested to 50k+) | **{kf['transformer_oom_length']:,} tokens** |
| Memory growth ratio | **{kf['bdh_memory_growth_ratio']}×** (512→50k) | {kf['transformer_memory_growth_ratio']}× |
| Final activation sparsity | **{kf['bdh_final_sparsity_pct']}%** | {kf['transformer_final_sparsity_pct']}% |

### 📐 Mathematical Explanation

> **BDH** maintains a fixed-size synaptic state matrix **σ ∈ ℝ^(n×d)** — its memory is **O(n·d)**, independent of context length T.
>
> **Transformers** cache K,V pairs for every token: memory is **O(T·d·L)** where L = layers, growing **linearly with T**.

*GPU: {meta['gpu']} | BDH: {meta['bdh_config']['total_params']} params | Dataset: {meta['dataset']}*
"""
    return stats


def build_scaling_tab(model=None):
    """Build all components for the Memory Scaling tab. Returns (charts, stats)."""
    data = load_scaling_data()

    charts = {
        "memory": create_memory_chart(data),
        "time": create_time_chart(data),
        "sparsity_evo": create_sparsity_evolution_chart(data),
        "sparsity_bar": create_sparsity_comparison_bar(data),
    }

    if model is not None:
        heatmap, heatmap_stats = create_live_sparsity_heatmap(model)
        charts["live_heatmap"] = heatmap
        charts["live_stats"] = heatmap_stats
    else:
        charts["live_heatmap"] = None
        charts["live_stats"] = "⚠️ No model loaded — load a checkpoint to see live sparsity analysis"

    stats_md = get_key_stats_markdown(data)

    return charts, stats_md
