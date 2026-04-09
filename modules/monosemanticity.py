"""
Module 2: Monosemanticity Explorer
Demonstrates that individual BDH synapses reliably activate for specific
semantic concepts (currencies, countries, etc.) — with cross-language verification.

Based on BDH paper Section 6.3 (https://arxiv.org/html/2509.26507v1):
"Individual synapses reliably strengthen for specific concepts. Currency synapses
activate for currency names, country synapses for nations — consistent behavior
across languages."

Differentiates from Pragadhishnitt (https://github.com/Pragadhishnitt/bdh-pragadhishraajofficial)
by adding cross-language (EN/FR/DE) verification and interactive probing.
"""

import json
import os

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots


DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data")

# Category colors for consistent visual identity
CATEGORY_COLORS = {
    "currency": "#FFD700",
    "country": "#4CAF50",
    "nature": "#2196F3",
    "neutral": "#9E9E9E",
}

CATEGORY_ICONS = {
    "currency": "💰",
    "country": "🌍",
    "nature": "🌿",
    "neutral": "📄",
}


def load_categories():
    """Load the test sentence categories."""
    path = os.path.join(DATA_DIR, "monosemantic_categories.json")
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def analyze_monosemanticity(model, max_sentences_per_cat=10):
    """
    Run monosemanticity analysis on the model using categorized sentences.

    For each synapse (layer, neuron_index), compute:
    - Mean activation per category
    - Selectivity = max_category_mean / overall_mean
    - Consistency = % of dominant category sentences that activate above threshold

    Returns list of synapse results sorted by selectivity.
    """
    import torch

    cat_data = load_categories()
    categories = cat_data["categories"]
    methodology = cat_data["methodology"]

    # Collect activations per synapse per category
    all_activations = {}  # (layer, neuron_idx) -> {category: [values]}

    for cat_name, cat_info in categories.items():
        sentences = cat_info["sentences"].get("en", [])[:max_sentences_per_cat]

        for sentence in sentences:
            tokens = torch.tensor(
                bytearray(sentence, "utf-8"), dtype=torch.long
            ).unsqueeze(0)

            model.capture_mode = True
            model.reset_capture()

            with torch.no_grad():
                model(tokens)

            model.capture_mode = False

            # Extract sigma (Hebbian product) from each layer
            for sigma_data in model.captured["sigma"]:
                layer = sigma_data["layer"]
                state = sigma_data["state"]  # [T, N]
                # Mean activation per synapse across all token positions
                mean_act = state.mean(axis=0)  # [N]

                # Only track a subset of neurons for performance
                n_track = min(256, len(mean_act))
                for n_idx in range(n_track):
                    key = (layer, n_idx)
                    if key not in all_activations:
                        all_activations[key] = {c: [] for c in categories}
                    all_activations[key][cat_name].append(float(mean_act[n_idx]))

    # Compute selectivity and consistency for each synapse
    results = []
    for synapse_id, cat_acts in all_activations.items():
        # Mean activation per category
        cat_means = {}
        for cat, values in cat_acts.items():
            if values:
                cat_means[cat] = np.mean(values)
            else:
                cat_means[cat] = 0.0

        overall_mean = np.mean(list(cat_means.values())) if cat_means else 0.0

        if overall_mean < 1e-8:
            continue  # Skip dead synapses

        # Find dominant category
        dominant_cat = max(cat_means, key=cat_means.get)
        dominant_mean = cat_means[dominant_cat]

        # Selectivity: how much more does it activate for its dominant category?
        selectivity = dominant_mean / overall_mean if overall_mean > 0 else 0

        # Consistency: what % of dominant-category sentences activate this synapse?
        threshold = overall_mean + np.std(
            [v for vals in cat_acts.values() for v in vals]
        )
        dominant_values = cat_acts[dominant_cat]
        if dominant_values:
            n_above = sum(1 for v in dominant_values if v > threshold)
            consistency = (n_above / len(dominant_values)) * 100
        else:
            consistency = 0

        results.append(
            {
                "synapse_id": synapse_id,
                "layer": synapse_id[0],
                "neuron_idx": synapse_id[1],
                "dominant_category": dominant_cat,
                "selectivity": float(selectivity),
                "consistency": float(consistency),
                "category_means": {k: float(v) for k, v in cat_means.items()},
                "is_monosemantic": selectivity > 2.0 and consistency > 50,
            }
        )

    # Sort by selectivity (most selective first)
    results.sort(key=lambda x: x["selectivity"], reverse=True)
    return results


def create_synapse_scatter(results, top_n=200):
    """Create scatter plot: each dot = one synapse, colored by dominant concept."""
    if not results:
        fig = go.Figure()
        fig.add_annotation(text="No data — run analysis first", showarrow=False)
        return fig

    subset = results[:top_n]

    fig = go.Figure()

    for cat_name, color in CATEGORY_COLORS.items():
        cat_synapses = [r for r in subset if r["dominant_category"] == cat_name]
        if not cat_synapses:
            continue

        icon = CATEGORY_ICONS.get(cat_name, "")
        fig.add_trace(
            go.Scatter(
                x=[s["selectivity"] for s in cat_synapses],
                y=[s["consistency"] for s in cat_synapses],
                mode="markers",
                name=f"{icon} {cat_name.title()}",
                marker=dict(
                    size=10,
                    color=color,
                    opacity=0.7,
                    line=dict(width=1, color="rgba(255,255,255,0.3)"),
                ),
                text=[
                    f"Layer {s['layer']}, Neuron {s['neuron_idx']}"
                    for s in cat_synapses
                ],
                hovertemplate=(
                    "<b>%{text}</b><br>"
                    "Selectivity: %{x:.2f}<br>"
                    "Consistency: %{y:.1f}%<br>"
                    f"Category: {cat_name}<extra></extra>"
                ),
            )
        )

    # Monosemantic threshold lines
    fig.add_vline(
        x=2.0,
        line_dash="dash",
        line_color="rgba(212,175,55,0.5)",
        annotation_text="Selectivity ≥ 2.0",
        annotation_position="top",
        annotation_font=dict(color="#d4af37", size=10),
    )
    fig.add_hline(
        y=50,
        line_dash="dash",
        line_color="rgba(212,175,55,0.5)",
        annotation_text="Consistency ≥ 50%",
        annotation_position="right",
        annotation_font=dict(color="#d4af37", size=10),
    )

    # Highlight monosemantic zone
    fig.add_shape(
        type="rect",
        x0=2.0,
        x1=max([s["selectivity"] for s in subset]) * 1.1 if subset else 10,
        y0=50,
        y1=105,
        fillcolor="rgba(212,175,55,0.05)",
        line=dict(width=0),
    )

    fig.update_layout(
        title=dict(
            text="Synapse Selectivity Map — Each Dot is One Synapse",
            font=dict(size=18, color="#F0E6D3"),
        ),
        xaxis=dict(
            title="Selectivity (higher = more specialized)",
            gridcolor="rgba(255,255,255,0.1)",
            tickfont=dict(color="#C9B99A"),
            title_font=dict(color="#C9B99A"),
        ),
        yaxis=dict(
            title="Consistency (% of category sentences that fire)",
            gridcolor="rgba(255,255,255,0.1)",
            tickfont=dict(color="#C9B99A"),
            title_font=dict(color="#C9B99A"),
            range=[0, 105],
        ),
        plot_bgcolor="#0d0d1a",
        paper_bgcolor="#0a0a0f",
        legend=dict(
            font=dict(color="#F0E6D3", size=12),
            bgcolor="rgba(0,0,0,0.5)",
        ),
        height=500,
    )

    return fig


def create_top_synapses_table(results, top_n=15):
    """Create a formatted table of the top monosemantic synapses."""
    if not results:
        return "No monosemantic synapses found. Train the model first."

    mono = [r for r in results if r.get("is_monosemantic", False)]
    if not mono:
        mono = results[:top_n]  # Fallback: show top by selectivity

    rows = []
    for i, s in enumerate(mono[:top_n]):
        icon = CATEGORY_ICONS.get(s["dominant_category"], "")
        cat_means_str = " | ".join(
            f"{k}: {v:.4f}" for k, v in sorted(s["category_means"].items())
        )
        rows.append(
            f"| {i+1} | L{s['layer']}:N{s['neuron_idx']} | "
            f"{icon} {s['dominant_category']} | "
            f"{s['selectivity']:.2f} | "
            f"{s['consistency']:.1f}% | "
            f"{cat_means_str} |"
        )

    table = f"""
### 🏆 Top {min(top_n, len(rows))} Most Selective Synapses

| Rank | Synapse | Dominant Category | Selectivity | Consistency | Per-Category Mean Activation |
|------|---------|-------------------|-------------|-------------|------------------------------|
{chr(10).join(rows)}

**Methodology:**
- Sentences per category: 10 (English)
- Monosemantic threshold: selectivity ≥ 2.0 AND consistency ≥ 50%
- Selectivity = mean activation for dominant category / mean across all categories
- Consistency = % of same-category sentences activating synapse above (mean + 1σ)
"""
    return table


def create_live_synapse_heatmap(model, text):
    """Generate a heatmap showing which synapses fire for user-provided text."""
    import torch

    if not text or len(text.strip()) < 2:
        fig = go.Figure()
        fig.add_annotation(text="Enter text to analyze", showarrow=False,
                           font=dict(color="#F0E6D3", size=16))
        fig.update_layout(
            plot_bgcolor="#0d0d1a",
            paper_bgcolor="#0a0a0f",
            height=300,
        )
        return fig, "Enter a sentence to see which synapses activate."

    tokens = torch.tensor(
        bytearray(text.strip(), "utf-8"), dtype=torch.long
    ).unsqueeze(0)

    model.capture_mode = True
    model.reset_capture()

    with torch.no_grad():
        model(tokens)

    model.capture_mode = False

    # Get sigma states from all layers
    if not model.captured["sigma"]:
        return go.Figure(), "No sigma data captured."

    # Build a matrix: layers × neurons (mean over tokens)
    n_layers = len(model.captured["sigma"])
    n_neurons = min(128, model.captured["sigma"][0]["state"].shape[1])

    heatmap_data = np.zeros((n_layers, n_neurons))
    layer_stats = []

    for i, sigma in enumerate(model.captured["sigma"]):
        state = sigma["state"][:, :n_neurons]  # [T, N]
        heatmap_data[i] = state.mean(axis=0)
        n_active = int((state > 0).any(axis=0).sum())
        layer_stats.append(
            f"Layer {sigma['layer']}: {n_active}/{n_neurons} active "
            f"({sigma['sparsity_pct']:.1f}% sparse)"
        )

    fig = go.Figure(
        data=go.Heatmap(
            z=heatmap_data,
            colorscale=[
                [0, "#0d0d1a"],
                [0.01, "#1a0a2e"],
                [0.1, "#3d1a78"],
                [0.3, "#7b2d8b"],
                [0.5, "#d4af37"],
                [1.0, "#F0E6D3"],
            ],
            showscale=True,
            colorbar=dict(
                title="σ activation",
                title_font=dict(color="#F0E6D3"),
                tickfont=dict(color="#C9B99A"),
            ),
        )
    )

    fig.update_layout(
        title=dict(
            text=f"Synapse Activation for: \"{text[:50]}{'...' if len(text)>50 else ''}\"",
            font=dict(size=16, color="#F0E6D3"),
        ),
        xaxis=dict(
            title="Neuron Index",
            tickfont=dict(color="#C9B99A"),
            title_font=dict(color="#C9B99A"),
        ),
        yaxis=dict(
            title="Layer",
            tickfont=dict(color="#C9B99A"),
            title_font=dict(color="#C9B99A"),
            tickvals=list(range(n_layers)),
            ticktext=[f"L{i}" for i in range(n_layers)],
        ),
        plot_bgcolor="#0d0d1a",
        paper_bgcolor="#0a0a0f",
        height=350,
    )

    stats_text = "**Synapse Activation Stats:**\n" + "\n".join(layer_stats)
    return fig, stats_text


def create_cross_language_chart(model, max_sentences=5):
    """
    Test the same synapses across EN/FR/DE for the same concept.
    Shows whether semantic synapses fire consistently across languages.
    """
    import torch

    cat_data = load_categories()
    categories = cat_data["categories"]
    languages = ["en", "fr", "de"]

    # We test currency and country categories (they have multi-language data)
    results_by_lang = {}

    for cat_name in ["currency", "country"]:
        cat_info = categories[cat_name]

        for lang in languages:
            sentences = cat_info["sentences"].get(lang, [])[:max_sentences]
            if not sentences:
                continue

            lang_activations = []
            for sentence in sentences:
                tokens = torch.tensor(
                    bytearray(sentence, "utf-8"), dtype=torch.long
                ).unsqueeze(0)

                model.capture_mode = True
                model.reset_capture()

                with torch.no_grad():
                    model(tokens)

                model.capture_mode = False

                if model.captured["sigma"]:
                    # Use first layer sigma, mean over tokens, first 64 neurons
                    sigma = model.captured["sigma"][0]["state"]
                    n_show = min(64, sigma.shape[1])
                    lang_activations.append(sigma.mean(axis=0)[:n_show])

            if lang_activations:
                key = f"{cat_name}_{lang}"
                results_by_lang[key] = np.mean(lang_activations, axis=0)

    if not results_by_lang:
        fig = go.Figure()
        fig.add_annotation(text="No cross-language data available", showarrow=False)
        return fig

    # Create subplot: one row per category, columns = languages
    test_cats = ["currency", "country"]
    fig = make_subplots(
        rows=len(test_cats),
        cols=len(languages),
        subplot_titles=[
            f"{CATEGORY_ICONS.get(c, '')} {c.title()} — {l.upper()}"
            for c in test_cats
            for l in languages
        ],
        vertical_spacing=0.15,
        horizontal_spacing=0.05,
    )

    for row, cat in enumerate(test_cats):
        for col, lang in enumerate(languages):
            key = f"{cat}_{lang}"
            if key in results_by_lang:
                data = results_by_lang[key]
                fig.add_trace(
                    go.Bar(
                        y=data,
                        marker_color=CATEGORY_COLORS.get(cat, "#C9B99A"),
                        opacity=0.8,
                        showlegend=False,
                    ),
                    row=row + 1,
                    col=col + 1,
                )

    fig.update_layout(
        title=dict(
            text="Cross-Language Synapse Consistency (Same concept, different languages)",
            font=dict(size=16, color="#F0E6D3"),
        ),
        plot_bgcolor="#0d0d1a",
        paper_bgcolor="#0a0a0f",
        height=500,
        font=dict(color="#C9B99A"),
    )

    return fig


def get_methodology_markdown():
    """Return methodology documentation for the About section."""
    return """
### 🔬 Monosemanticity Analysis Methodology

**What we test:** Whether individual BDH synapses (the σ = x_sparse × y_sparse
Hebbian product) reliably activate for specific semantic categories.

**Protocol:**
1. Define 4 test categories: Currency (20 sentences), Country (20), Nature (20), Neutral (20)
2. Run each sentence through the trained BDH model with `capture_mode=True`
3. Extract the σ (sigma) state — the Hebbian synaptic product — at each layer
4. Compute per-synapse mean activation grouped by category
5. Calculate **Selectivity** and **Consistency** metrics

**Metrics:**
- **Selectivity** = mean_activation_for_dominant_category / mean_across_all_categories
  - A synapse with selectivity 3.0 fires 3× more for its preferred concept
- **Consistency** = % of same-category sentences that activate this synapse above threshold
  - Threshold = mean + 1σ of all activations for that synapse

**Monosemantic criterion:** Selectivity ≥ 2.0 AND Consistency ≥ 50%

**Cross-language test:** Same synapse tested on EN, FR, DE sentences for
the same concept. The paper claims consistent activation across languages
([Section 6.3](https://arxiv.org/html/2509.26507v1)) — we verify this empirically.

**Reference:** [BDH Paper Section 6.3](https://arxiv.org/html/2509.26507v1) —
"Individual synapses in BDH reliably strengthen for specific concepts."

**Differentiation from community:**
- [Pragadhishnitt](https://github.com/Pragadhishnitt/bdh-pragadhishraajofficial) uses financial-domain metrics (TMI, SPS, SEC)
  — we add multi-language verification and interactive probing.
"""
