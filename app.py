"""
🐉 Dragon Hatchling Playground
Interactive demonstration of BDH's three breakthrough capabilities.
Post-Transformer Hackathon by Pathway | IIT Ropar — Path C

Modules:
  1. Memory Scaling — BDH O(n×d) vs Transformer O(T×d×L)
  2. Monosemanticity Explorer — Synapse-level concept detection
  3. Inference-Time Learning — Hebbian plasticity without backprop
"""

import os
import sys
import traceback

# Fix OMP threading conflict on Windows (numpy + torch ship different OpenMP DLLs)
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import gradio as gr

# Add project root to path
sys.path.insert(0, os.path.dirname(__file__))

import bdh as bdh_module
from modules import memory_scaling, monosemanticity, inference_learning
from modules import metrics as frontier_metrics

# ─── Global State ───────────────────────────────────────────────────────────

MODEL = None
DEMO = None  # InferenceLearningDemo instance
MONO_RESULTS = None  # Cached monosemanticity analysis


def load_model():
    """Load the BDH model (CPU mode for local dev, GPU on HF Space)."""
    global MODEL, DEMO
    import torch

    config = bdh_module.BDHConfig()
    model = bdh_module.BDH(config)

    # Try to load checkpoint
    ckpt_path = os.path.join(os.path.dirname(__file__), "checkpoints", "bdh_checkpoint.pt")
    if os.path.exists(ckpt_path):
        try:
            state_dict = torch.load(ckpt_path, map_location="cpu", weights_only=True)
            model.load_state_dict(state_dict)
            print(f"✅ Loaded checkpoint from {ckpt_path}")
        except Exception as e:
            print(f"⚠️ Could not load checkpoint: {e}")
            print("Using randomly initialized model (results will not be meaningful)")
    else:
        print(f"⚠️ No checkpoint found at {ckpt_path}")
        print("Using randomly initialized model — train on Kaggle first for real results")

    model.eval()
    MODEL = model
    DEMO = inference_learning.InferenceLearningDemo(model)
    return model


# ─── Custom CSS ─────────────────────────────────────────────────────────────

CUSTOM_CSS = """
/* ═══ Dragon Hatchling — Premium Dark Theme ═══ */
:root {
    --bg-primary: #0a0a0f;
    --bg-secondary: #0d0d1a;
    --bg-card: #12121f;
    --bg-elevated: #181828;

    /* Accent palette */
    --accent-gold: #d4af37;
    --accent-gold-light: #e8c84a;
    --accent-teal: #00d4aa;
    --accent-purple: #9b59b6;
    --accent-red: #e74c3c;
    --accent-blue: #7EC8E3;

    /* Rich text palette — warm ivory tones, not plain white */
    --text-body: #F0E6D3;          /* Warm ivory — main body text */
    --text-secondary: #C9B99A;     /* Muted champagne — secondary info */
    --text-muted: #9B8E7B;         /* Warm taupe — subtle/meta text */
    --text-table: #E8DCC8;         /* Soft champagne — table cells */
    --text-bright: #FAF3E8;        /* Near-white ivory — emphasis */

    --border-subtle: rgba(212, 175, 55, 0.12);
    --border-table: rgba(212, 175, 55, 0.18);
    --row-stripe: rgba(212, 175, 55, 0.03);
}

.gradio-container {
    background: var(--bg-primary) !important;
    max-width: 1200px !important;
}

/* ═══ GLOBAL TEXT — Warm Ivory Palette (Nuclear Override) ═══ */
/* Override ALL Gradio internal CSS variables that control text color */
.gradio-container, .gradio-container *,
.dark, .dark * {
    --body-text-color: #F0E6D3 !important;
    --body-text-color-subdued: #C9B99A !important;
    --color-text-body: #F0E6D3 !important;
    --color-text-label: #d4af37 !important;
    --color-text-placeholder: #9B8E7B !important;
    --neutral-900: #F0E6D3 !important;
    --neutral-800: #E8DCC8 !important;
    --neutral-700: #C9B99A !important;
    --neutral-600: #C9B99A !important;
    --neutral-500: #9B8E7B !important;
    --neutral-400: #9B8E7B !important;
    --block-info-text-color: #C9B99A !important;
    --block-title-text-color: #d4af37 !important;
    --block-label-text-color: #d4af37 !important;
    --input-text-color: #F0E6D3 !important;
}

/* Universal text color fallback */
.gradio-container *:not(button):not(.primary-btn):not(.teal-btn):not(.danger-btn):not(svg):not(path) {
    color: #F0E6D3;
}

/* Body text */
.gradio-container p,
.gradio-container span,
.gradio-container li,
.gradio-container ol li,
.gradio-container ul li,
.gradio-container label,
.gradio-container div,
.gradio-container .prose p,
.gradio-container .prose span,
.gradio-container .prose li,
.gradio-container .md p,
.gradio-container .md span,
.gradio-container .md li {
    color: var(--text-body) !important;
}

/* Italic / emphasis — slightly softer */
.gradio-container em,
.gradio-container .prose em,
.gradio-container .md em {
    color: var(--text-secondary) !important;
    font-style: italic;
}

/* ═══ TABLES — Rich & Readable ═══ */
.gradio-container table {
    border-collapse: separate !important;
    border-spacing: 0 !important;
    border: 1px solid var(--border-table) !important;
    border-radius: 8px !important;
    overflow: hidden !important;
}

.gradio-container table th {
    color: var(--accent-gold-light) !important;
    background: rgba(212, 175, 55, 0.08) !important;
    border-bottom: 2px solid var(--border-table) !important;
    font-weight: 600 !important;
    padding: 10px 14px !important;
    text-transform: uppercase !important;
    font-size: 0.85em !important;
    letter-spacing: 0.5px !important;
}

.gradio-container table td {
    color: var(--text-table) !important;
    border-bottom: 1px solid rgba(255, 255, 255, 0.06) !important;
    padding: 10px 14px !important;
}

/* Subtle row striping */
.gradio-container table tr:nth-child(even) td {
    background: var(--row-stripe) !important;
}

.gradio-container table tr:hover td {
    background: rgba(212, 175, 55, 0.06) !important;
}

/* ═══ ACCORDION — Gradient Labels ═══ */
.gradio-container .label-wrap span,
.gradio-container .label-wrap {
    color: var(--text-secondary) !important;
    font-weight: 500 !important;
}

.gradio-container .label-wrap:hover span {
    color: var(--accent-gold-light) !important;
}

/* ═══ INPUT LABELS ═══ */
.gradio-container .block label span,
.gradio-container .block .label-wrap span {
    color: var(--accent-gold) !important;
}

/* ═══ LINKS — Soft Sky Blue ═══ */
.gradio-container a,
.gradio-container .prose a,
.gradio-container .md a {
    color: var(--accent-blue) !important;
    text-decoration: none !important;
    transition: color 0.2s ease !important;
}

.gradio-container a:hover {
    color: var(--accent-gold-light) !important;
    text-decoration: underline !important;
}

/* ═══ TABS ═══ */
.tab-nav button {
    color: var(--text-muted) !important;
    border-bottom: 2px solid transparent !important;
    font-size: 15px !important;
    padding: 12px 20px !important;
    transition: all 0.3s ease !important;
}

.tab-nav button.selected {
    color: var(--accent-gold) !important;
    border-bottom: 2px solid var(--accent-gold) !important;
    background: rgba(212, 175, 55, 0.05) !important;
}

.tab-nav button:hover {
    color: var(--text-body) !important;
    background: rgba(212, 175, 55, 0.03) !important;
}

/* ═══ CARDS ═══ */
.group-card {
    background: var(--bg-card) !important;
    border: 1px solid var(--border-subtle) !important;
    border-radius: 12px !important;
    padding: 20px !important;
}

.stat-card {
    background: linear-gradient(135deg, var(--bg-card) 0%, rgba(212, 175, 55, 0.05) 100%) !important;
    border: 1px solid var(--border-subtle) !important;
    border-radius: 10px !important;
    padding: 16px !important;
    text-align: center !important;
}

/* ═══ BUTTONS ═══ */
.primary-btn {
    background: linear-gradient(135deg, var(--accent-gold) 0%, #c49b2f 100%) !important;
    color: #0a0a0f !important;
    border: none !important;
    font-weight: 600 !important;
    border-radius: 8px !important;
    padding: 10px 24px !important;
    transition: all 0.3s ease !important;
    box-shadow: 0 2px 8px rgba(212, 175, 55, 0.2) !important;
}

.primary-btn:hover {
    transform: translateY(-1px) !important;
    box-shadow: 0 4px 15px rgba(212, 175, 55, 0.35) !important;
}

.danger-btn {
    background: linear-gradient(135deg, var(--accent-red) 0%, #c0392b 100%) !important;
    color: var(--text-bright) !important;
    border: none !important;
    border-radius: 8px !important;
}

.teal-btn {
    background: linear-gradient(135deg, var(--accent-teal) 0%, #00b894 100%) !important;
    color: #0a0a0f !important;
    border: none !important;
    font-weight: 600 !important;
    border-radius: 8px !important;
    box-shadow: 0 2px 8px rgba(0, 212, 170, 0.2) !important;
}

/* ═══ HEADER ═══ */
.dragon-header {
    text-align: center;
    padding: 20px 0 10px 0;
}

.dragon-header h1 {
    background: linear-gradient(135deg, var(--accent-gold), var(--accent-teal));
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    font-size: 2.2em !important;
    margin-bottom: 4px;
}

/* ═══ MARKDOWN HEADINGS ═══ */
.prose h2, .prose h3,
.md h2, .md h3 {
    color: var(--accent-gold) !important;
}

.prose h4, .md h4 {
    color: var(--accent-gold-light) !important;
}

/* Bold / strong — teal accent */
.prose strong, .md strong {
    color: var(--accent-teal) !important;
}

/* Inline code — amber glow */
.prose code, .md code {
    background: rgba(212, 175, 55, 0.12) !important;
    color: var(--accent-gold-light) !important;
    padding: 2px 6px !important;
    border-radius: 4px !important;
    border: 1px solid rgba(212, 175, 55, 0.15) !important;
}

/* Code blocks */
.prose pre, .md pre {
    background: var(--bg-elevated) !important;
    color: var(--text-body) !important;
    border: 1px solid var(--border-subtle) !important;
    border-radius: 8px !important;
}

.prose pre code, .md pre code {
    color: var(--text-body) !important;
    background: transparent !important;
    border: none !important;
}

/* ═══ PLOTS ═══ */
.plotly-graph-div {
    border-radius: 8px !important;
    overflow: hidden !important;
}

/* ═══ RADIO / CHECKBOXES ═══ */
.gradio-container .gr-radio-row label span,
.gradio-container input[type="radio"] + label {
    color: var(--text-body) !important;
}

/* ═══ DESCRIPTION TEXT ═══ */
.gradio-container .gr-form .info,
.gradio-container .gr-box .caption {
    color: var(--text-secondary) !important;
}

/* ═══ HR / DIVIDERS ═══ */
.gradio-container hr,
.prose hr, .md hr {
    border-color: var(--border-subtle) !important;
    opacity: 0.6 !important;
}
"""


# ─── Header ─────────────────────────────────────────────────────────────────

HEADER_MD = """
<div class="dragon-header">
<h1>🐉 Dragon Hatchling Playground</h1>
<p style="color: #C9B99A; font-size: 1.1em; margin-top: 4px;">
Interactive Explorer for the <strong style="color: #d4af37;">BDH Post-Transformer Architecture</strong>
(<a href="https://arxiv.org/abs/2509.26507" style="color: #7EC8E3;">Paper</a> · <a href="https://github.com/pathwaycom/bdh" style="color: #7EC8E3;">Code</a>)
</p>
<p style="color: #9B8E7B; font-size: 0.85em;">
Post-Transformer Hackathon by <a href="https://pathway.com" style="color: #C9B99A;">Pathway</a> @ IIT Ropar — Path C: Open-Ended Frontier Exploration
</p>
</div>
"""


# ─── Tab 1: Memory Scaling ──────────────────────────────────────────────────

def build_tab_scaling():
    """Build the Memory Scaling tab."""
    with gr.Tab("📊 Memory Scaling"):
        gr.Markdown("""
### Breaking the Memory Wall
BDH maintains a **fixed-size synaptic state σ ∈ ℝ^(n×d)** — its memory usage stays constant
regardless of context length T. Transformers must cache K,V pairs for every token,
growing as **O(T·d·L)** until they crash. This is not just an efficiency gain — it's a
**reasoning capability gap**: transformers literally cannot reason across documents
longer than their context window.
([BDH Paper §5](https://arxiv.org/html/2509.26507v1) · [glass-brain](https://github.com/sharmilcd/glass-brain) · [Eye on AI podcast](https://www.youtube.com/watch?v=E6WmXnEFDgc))
        """)

        with gr.Row():
            with gr.Column(scale=2):
                memory_plot = gr.Plot(label="Memory Scaling", elem_id="memory-plot")
            with gr.Column(scale=1):
                stats_md = gr.Markdown(label="Key Stats")

        with gr.Row():
            time_plot = gr.Plot(label="Inference Time")
            sparsity_bar = gr.Plot(label="Activation Density")

        with gr.Row():
            sparsity_evo_plot = gr.Plot(label="Sparsity Evolution")

        gr.Markdown("---")

        gr.Markdown("### 📊 Frontier Metrics (TMI · SPS · SEC)")
        gr.Markdown("*Quantitative evaluation of BDH's structural properties. "
                     "Methodology from [Pragadhishnitt](https://github.com/Pragadhishnitt/bdh-pragadhishraajofficial).*")
        metrics_btn = gr.Button("🧪 Compute Frontier Metrics (~20s)", elem_classes=["primary-btn"])
        metrics_md = gr.Markdown()

        def run_metrics():
            if MODEL is None:
                return "⚠️ No model loaded"
            try:
                _, md = frontier_metrics.compute_all_metrics(MODEL)
                return md
            except Exception as e:
                return f"Error: {e}"

        metrics_btn.click(fn=run_metrics, outputs=[metrics_md])

        gr.Markdown("---")
        gr.Markdown("### 🔬 Live Sparsity Analysis")
        gr.Markdown("*Run text through the actual BDH model and see activation sparsity in real-time. "
                     "Note: the ~5% activation rate emerges naturally from ReLU — it is not forced. "
                     "([Paper §6](https://arxiv.org/html/2509.26507v1) · "
                     "[SDS Podcast](https://www.superdatascience.com/podcast/sds-929))*")

        with gr.Row():
            live_text_input = gr.Textbox(
                value="To be or not to be, that is the question",
                label="Input Text",
                lines=2,
                placeholder="Enter text to analyze...",
            )
            live_run_btn = gr.Button("🔍 Analyze", elem_classes=["teal-btn"])

        with gr.Row():
            live_heatmap = gr.Plot(label="Live Activation Heatmap")
            live_stats = gr.Markdown(label="Sparsity Stats")

        # Load pre-computed data on startup
        def load_scaling_data():
            try:
                charts, stats = memory_scaling.build_scaling_tab(MODEL)
                return (
                    charts["memory"],
                    stats,
                    charts["time"],
                    charts["sparsity_bar"],
                    charts["sparsity_evo"],
                    charts.get("live_heatmap"),
                    charts.get("live_stats", ""),
                )
            except Exception as e:
                err = f"Error loading scaling data: {e}"
                return None, err, None, None, None, None, err

        def run_live_analysis(text):
            if MODEL is None:
                return None, "⚠️ No model loaded"
            try:
                fig, stats = memory_scaling.create_live_sparsity_heatmap(MODEL, text)
                return fig, stats
            except Exception as e:
                return None, f"Error: {e}"

        live_run_btn.click(
            fn=run_live_analysis,
            inputs=[live_text_input],
            outputs=[live_heatmap, live_stats],
        )

        # Auto-load on tab render
        return {
            "loader": load_scaling_data,
            "outputs": [memory_plot, stats_md, time_plot, sparsity_bar,
                       sparsity_evo_plot, live_heatmap, live_stats],
        }


# ─── Tab 2: Monosemanticity ─────────────────────────────────────────────────

def build_tab_monosemanticity():
    """Build the Monosemanticity Explorer tab."""
    with gr.Tab("🧬 Synapse Explorer"):
        gr.Markdown("""
### Monosemantic Synapse Discovery
BDH's individual synapses reliably activate for specific concepts.
**Currency synapses** fire for financial terms. **Country synapses** fire for nations.
This monosemanticity is **built into the architecture**, not forced — it emerges
naturally from `ReLU` + `linear attention` + `sparse positive activations`
([Paper §6.3](https://arxiv.org/html/2509.26507v1) ·
[SDS Podcast](https://www.superdatascience.com/podcast/sds-929)).

This analysis identifies which synapses are specialized, quantifies selectivity,
and verifies consistency across EN, FR, and DE.
([Pragadhishnitt](https://github.com/Pragadhishnitt/bdh-pragadhishraajofficial) ·
[CNN Explainer](https://poloclub.github.io/cnn-explainer) interaction pattern)
        """)

        with gr.Row():
            run_analysis_btn = gr.Button(
                "🔬 Run Monosemanticity Analysis (takes ~30s)",
                elem_classes=["primary-btn"],
            )

        scatter_plot = gr.Plot(label="Synapse Selectivity Map")
        table_md = gr.Markdown(label="Top Synapses")

        gr.Markdown("---")
        gr.Markdown("### 🖊️ Interactive Synapse Probe")
        gr.Markdown("*Type any sentence and see which synapses fire.*")

        with gr.Row():
            probe_input = gr.Textbox(
                value="The dollar rose sharply against the euro today",
                label="Sentence to Probe",
                lines=2,
            )
            probe_btn = gr.Button("⚡ Probe Synapses", elem_classes=["teal-btn"])

        with gr.Row():
            probe_heatmap = gr.Plot(label="Synapse Activation Heatmap")
            probe_stats = gr.Markdown(label="Activation Stats")

        gr.Markdown("---")
        gr.Markdown("### 🌐 Cross-Language Consistency")
        gr.Markdown("*Same concept tested in English, French, and German — "
                     "do the same synapses fire?*")

        cross_lang_btn = gr.Button("🌍 Run Cross-Language Test", elem_classes=["primary-btn"])
        cross_lang_plot = gr.Plot(label="Cross-Language Synapse Consistency")

        gr.Markdown("---")
        methodology_md = gr.Markdown(
            value=monosemanticity.get_methodology_markdown(),
            label="Methodology"
        )

        def run_analysis():
            global MONO_RESULTS
            if MODEL is None:
                return None, "⚠️ No model loaded. Load a checkpoint first."
            try:
                MONO_RESULTS = monosemanticity.analyze_monosemanticity(MODEL, max_sentences_per_cat=10)
                scatter = monosemanticity.create_synapse_scatter(MONO_RESULTS)
                table = monosemanticity.create_top_synapses_table(MONO_RESULTS)
                n_mono = sum(1 for r in MONO_RESULTS if r.get("is_monosemantic"))
                table = f"**Found {n_mono} monosemantic synapses** out of {len(MONO_RESULTS)} analyzed.\n\n" + table
                return scatter, table
            except Exception as e:
                return None, f"Error: {traceback.format_exc()}"

        def probe_sentence(text):
            if MODEL is None:
                return None, "⚠️ No model loaded"
            try:
                fig, stats = monosemanticity.create_live_synapse_heatmap(MODEL, text)
                return fig, stats
            except Exception as e:
                return None, f"Error: {e}"

        def run_cross_lang():
            if MODEL is None:
                return None
            try:
                return monosemanticity.create_cross_language_chart(MODEL)
            except Exception as e:
                return None

        run_analysis_btn.click(fn=run_analysis, outputs=[scatter_plot, table_md])
        probe_btn.click(fn=probe_sentence, inputs=[probe_input], outputs=[probe_heatmap, probe_stats])
        cross_lang_btn.click(fn=run_cross_lang, outputs=[cross_lang_plot])


# ─── Tab 3: Inference-Time Learning ─────────────────────────────────────────

def build_tab_learning():
    """Build the Inference-Time Learning tab."""
    with gr.Tab("🧠 Live Learning"):
        gr.Markdown("""
### Learning Without Training
BDH learns new facts **during inference** using Hebbian synaptic plasticity —
no backpropagation, no gradient updates, no fine-tuning.
This is something transformers **fundamentally cannot do**.

Organizations like **Formula 1, NATO, and La Poste** need AI that adapts in
real-time without expensive retraining cycles — BDH makes this possible.
([BDH Paper §7.2](https://arxiv.org/html/2509.26507v1) · [Lig17/Track2](https://github.com/Lig17/Track2) · [The Neuron Podcast](https://youtu.be/duw7RUif8hE))

Follow the protocol below to see it in action.
        """)

        with gr.Accordion("📋 Protocol & Methodology", open=False):
            protocol_md = gr.Markdown(value=inference_learning.get_protocol_markdown())
        with gr.Accordion("🚫 Why Transformers Cannot Do This", open=False):
            gr.Markdown(value=inference_learning.get_transformer_comparison_markdown())

        gr.Markdown("---")
        gr.Markdown("### 🎮 Interactive Demo")

        with gr.Row():
            concept_choice = gr.Radio(
                choices=["glip", "zembla", "vorpal"],
                value="glip",
                label="Choose a Concept to Teach",
                info="Each concept has 10 pre-written teaching sentences",
            )
            concept_info = gr.Markdown()

        def update_concept_info(concept):
            data = inference_learning.get_teaching_sentences(concept)
            return (
                f"**{data['description']}**\n\n"
                f"Fact: *\"{data['fact']}\"*\n\n"
                f"Test query: `{data['test_query']}`\n\n"
                f"Teaching sentences: {len(data['sentences'])}"
            )

        concept_choice.change(fn=update_concept_info, inputs=[concept_choice], outputs=[concept_info])

        gr.Markdown("---")

        with gr.Row():
            step1_btn = gr.Button("1️⃣ Reset & Baseline", elem_classes=["danger-btn"])
            step2_btn = gr.Button("2️⃣ Teach (Hebbian)", elem_classes=["primary-btn"])
            step3_btn = gr.Button("3️⃣ Test Query", elem_classes=["teal-btn"])

        with gr.Row():
            save_btn = gr.Button("💾 Save Session", elem_classes=["primary-btn"])
            load_btn = gr.Button("📂 Load Session", elem_classes=["primary-btn"])

        with gr.Row():
            with gr.Column():
                result_md = gr.Markdown(label="Step Result", value="*Click a step button to begin.*")
            with gr.Column():
                sigma_plot = gr.Plot(label="σ Evolution")

        sentence_sigma_plot = gr.Plot(label="Per-Sentence σ Delta")

        comparison_md = gr.Markdown(label="Before vs After")
        diagnostics_md = gr.Markdown(label="Diagnostics")

        def step1_reset(concept):
            if DEMO is None:
                return "⚠️ No model loaded", None, None, "", ""
            try:
                DEMO.reset()
                data = inference_learning.get_teaching_sentences(concept)
                result = DEMO.baseline_query(data["test_query"])
                md = (
                    f"### Step 1: Baseline Query\n\n"
                    f"**Query:** `{result['query']}`\n\n"
                    f"**Generation (model doesn't know this yet):**\n"
                    f"```\n{result['generation'][:300]}\n```\n\n"
                    f"σ state: {'inactive ✅' if not result['sigma_state']['active'] else 'active'}\n\n"
                    f"*The model produces random text — it has never seen this concept.*"
                )
                return md, None, None, "", ""
            except Exception as e:
                return f"Error: {traceback.format_exc()}", None, None, "", ""

        def step2_teach(concept):
            if DEMO is None:
                return "⚠️ No model loaded", None, None, "", ""
            try:
                data = inference_learning.get_teaching_sentences(concept)
                result = DEMO.teach(data["sentences"], n_repetitions=3)
                sigma_fig = inference_learning.create_sigma_evolution_chart(DEMO)
                sentence_fig = inference_learning.create_per_sentence_sigma_chart(DEMO)
                diag = inference_learning.create_diagnostics_display(DEMO)
                md = (
                    f"### Step 2: Teaching Complete ✅\n\n"
                    f"**Fact taught:** *\"{data['fact']}\"*\n\n"
                    f"- Sentences exposed: {len(data['sentences'])}\n"
                    f"- Repetitions: {result['n_repetitions']}\n"
                    f"- Total exposures: {result['total_exposures']}\n"
                    f"- Final σ norm: **{result['final_sigma_state']['norm']:.1f}**\n"
                    f"- Active synapses: **{result['final_sigma_state']['nonzero_pct']:.1f}%**\n\n"
                    f"*Hebbian associations have been strengthened. "
                    f"The model's internal wiring has physically changed.*"
                )
                return md, sigma_fig, sentence_fig, "", diag
            except Exception as e:
                return f"Error: {traceback.format_exc()}", None, None, "", ""

        def step3_test(concept):
            if DEMO is None:
                return "⚠️ No model loaded", None, None, "", ""
            try:
                data = inference_learning.get_teaching_sentences(concept)
                result = DEMO.test_query(data["test_query"])
                comparison = inference_learning.create_before_after_comparison(DEMO)
                md = (
                    f"### Step 3: Post-Teaching Query\n\n"
                    f"**Query:** `{result['query']}`\n\n"
                    f"**Generation (after Hebbian learning):**\n"
                    f"```\n{result['generation'][:300]}\n```\n\n"
                    f"σ state: norm={result['sigma_state']['norm']:.1f}, "
                    f"nonzero={result['sigma_state']['nonzero_pct']:.1f}%\n\n"
                    f"*Compare this with the baseline above. The σ state has changed "
                    f"the model's generation behavior.*"
                )
                return md, None, None, comparison, ""
            except Exception as e:
                return f"Error: {traceback.format_exc()}", None, None, "", ""

        def save_session():
            if DEMO is None:
                return "⚠️ No model loaded"
            return DEMO.save_session("playground_session")

        def load_session():
            if DEMO is None:
                return "⚠️ No model loaded"
            return DEMO.load_session("playground_session")

        step1_btn.click(
            fn=step1_reset, inputs=[concept_choice],
            outputs=[result_md, sigma_plot, sentence_sigma_plot, comparison_md, diagnostics_md],
        )
        step2_btn.click(
            fn=step2_teach, inputs=[concept_choice],
            outputs=[result_md, sigma_plot, sentence_sigma_plot, comparison_md, diagnostics_md],
        )
        step3_btn.click(
            fn=step3_test, inputs=[concept_choice],
            outputs=[result_md, sigma_plot, sentence_sigma_plot, comparison_md, diagnostics_md],
        )
        save_btn.click(fn=save_session, outputs=[result_md])
        load_btn.click(fn=load_session, outputs=[result_md])


# ─── Tab 4: About ───────────────────────────────────────────────────────────

def build_tab_about():
    """Build the About tab with methodology and references."""
    with gr.Tab("ℹ️ About"):
        gr.Markdown("""
## About Dragon Hatchling Playground

An interactive demonstration showcasing three breakthrough capabilities of the
**Baby Dragon Hatchling (BDH)** architecture — a biologically-inspired
post-transformer model developed by [Pathway](https://pathway.com).

BDH is *"the missing link between transformers and models of the brain"*
([SuperDataScience #929](https://www.superdatascience.com/podcast/sds-929)).

### What makes BDH different?

| Feature | Transformer | BDH | Also vs. Mamba / Linear Attn |
|---------|-------------|-----|------------------------------|
| **Memory model** | KV-cache (grows with context) | Synaptic state σ (fixed size) | Mamba: O(1) state but no interpretability |
| **Activations** | Dense (~94% active) | Sparse (~5% active) | Linear Attn: Dense activations |
| **Learning** | Only during training | During inference too (Hebbian) | Neither Mamba nor Lin. Attn can learn at inference |
| **Interpretability** | Polysemantic (superposition) | Monosemantic (one concept per synapse) | Mamba: black-box hidden state |
| **Scaling** | O(T²) attention | O(T) linear attention | Mamba: O(T) but different mechanism |
| **Model merging** | Requires SLERP/DARE/complex methods | Simple concatenation ([§7](https://arxiv.org/html/2509.26507v1)) | Not supported |

BDH outperforms or matches all of these architectures on key benchmarks
([Paper §4.3](https://arxiv.org/html/2509.26507v1)).

### Core Architecture — Equation 8

```
Input tokens → Embed → [Layer 1..6] → Logits

Each layer (Paper Eq. 8):
  x_latent = x @ Encoder           (project to high-dim neuron space, nh × D × N)
  x_sparse = ReLU(x_latent)        (sparse activation — ~5% non-zero, EMERGES from ReLU)
  yKV = Attention(x_sparse, x)     (linear attention with RoPE, O(T) not O(T²))
  y_sparse = ReLU(yKV @ Encoder_v) (context-weighted sparse activation)
  σ = x_sparse × y_sparse          (THE HEBBIAN SYNAPTIC PRODUCT — core innovation)
  output = σ @ Decoder + residual   (decode back to embedding space)
```

**The key insight:** `σ = x_sparse × y_sparse` is the Hebbian learning rule
("neurons that fire together, wire together"). This creates a working memory
that accumulates knowledge during inference — something **no other architecture** does.

The graph structure is directly visualizable unlike transformer matrices.
Excitatory and inhibitory circuits mirror biological neural networks.
The scale-free topology and hub neurons emerge spontaneously during training
(Section 5.5: parameter distributions follow power law).

---

### 📊 Quantitative Metrics Reported

| Metric | Source | What It Measures |
|--------|--------|------------------|
| **Sparsity %** | Measured live | % of zero activations (target: ~95%) |
| **Memory at 50k tokens** | Benchmark data | GPU MB for BDH vs Transformer OOM |
| **TMI** (Topological Modularity Index) | [Pragadhishnitt](https://github.com/Pragadhishnitt/bdh-pragadhishraajofficial) | How modular the neuron graph is |
| **SPS** (Synaptic Persistence Score) | [Pragadhishnitt](https://github.com/Pragadhishnitt/bdh-pragadhishraajofficial) | Stability of synapses over runs |
| **SEC** (Sparsity-Entropy Correlation) | [Pragadhishnitt](https://github.com/Pragadhishnitt/bdh-pragadhishraajofficial) | Sparsity ↔ information relationship |
| **Selectivity** | Paper §6.3 | Per-synapse concept specialization |
| **Consistency** | Paper §6.3 | Cross-language synapse reliability |
| **σ Norm** | [Lig17/Track2](https://github.com/Lig17/Track2) | Hebbian learning strength |

### 🏢 Enterprise Applications

BDH's unique capabilities address real-world needs:

- **Formula 1, NATO, La Poste** — Already using BDH for real-time data adaptation
  ([Neuron Podcast](https://youtu.be/duw7RUif8hE))
- **Finance & Healthcare** — Monosemantic synapses create auditable AI decisions
  (regulated industries require interpretability by law)
- **Long-document reasoning** — O(1) memory means BDH can process documents that
  crash transformers ([Eye on AI](https://www.youtube.com/watch?v=E6WmXnEFDgc))

---

### 📄 Research Paper

- 📄 [The Dragon Hatchling Paper (PDF)](https://arxiv.org/abs/2509.26507) — Kosowski et al.
- 🌐 [Paper HTML version](https://arxiv.org/html/2509.26507v1) — easier to navigate
- 📎 Appendix B: Exact experiment methodologies used in our implementation
- 📎 Appendix E: Complete PyTorch reference implementation

### 💻 Official Code

- 🐙 [pathwaycom/bdh](https://github.com/pathwaycom/bdh) — Official BDH (our code is based on this)
- 🐙 [jploski/bdh-transformers](https://github.com/jploski/bdh-transformers) — HuggingFace-compatible
- 🍎 [severian42/BDH-MLX](https://github.com/severian42/BDH-MLX) — Apple Silicon optimized
- 🦀 [mosure/burn_dragon_hatchling](https://github.com/mosure/burn_dragon_hatchling) — Burn/Rust port
- 🔧 [adamskrodzki/bdh](https://github.com/adamskrodzki/bdh) — Dynamic vocabulary + stateful attention

### 🎙️ Podcasts & Talks

| Source | Key Insight | Link |
|--------|-------------|------|
| SuperDataScience #929 | "BDH is the missing link between transformers and the brain" | [Listen](https://www.superdatascience.com/podcast/sds-929-dragon-hatchling-the-missing-link-between-transformers-and-the-brain-with-adrian-kosowski) |
| The Neuron Podcast | F1, NATO, La Poste using BDH; infinite context in production | [YouTube](https://youtu.be/duw7RUif8hE) |
| Eye on AI | Post-transformer era: memory is a reasoning capability gap | [YouTube](https://www.youtube.com/watch?v=E6WmXnEFDgc) |
| Pathway Research Talk | Post-transformer = reasoning beyond next-token prediction | [YouTube](https://www.youtube.com/watch?v=o9o7fU_ZSIE) |

### 🏆 Community Showcases (studied and credited)

| Project | What We Learned | How We Differentiate |
|---------|-----------------|---------------------|
| [krychu/bdh](https://github.com/krychu/bdh) | Neuron dynamics GIFs, sparsity visualization | We add interactive **semantic** analysis on language data |
| [glass-brain](https://github.com/sharmilcd/glass-brain) | 50k+ token memory proof, recurrent mode | We add **sparsity evolution** + **live activation heatmaps** |
| [Lig17/Track2](https://github.com/Lig17/Track2) | σ save/reload, fast weights | We add **metaplasticity (H matrix)** + visual σ dashboard |
| [Pragadhishnitt](https://github.com/Pragadhishnitt/bdh-pragadhishraajofficial) | TMI/SPS/SEC metrics, 14M BDH > 67M DistilBERT | We implement their metrics + add**cross-language** verification |
| [takzen/vision-bdh](https://github.com/takzen/vision-bdh) | 79.54% CIFAR-10 with 3.2M params (vs ViT 74%/5.7M) | Proves BDH generalizes beyond language |

### 🎨 Visualization Inspiration

- [Transformer Explainer](https://poloclub.github.io/transformer-explainer) — Georgia Tech (GPT-2 in-browser) · [Code](https://github.com/poloclub/transformer-explainer)
- [LLM Viz](https://bbycroft.net/llm) — Brendan Bycroft (3D transformer walkthrough) · [Code](https://github.com/bbycroft/llm-viz)
- [CNN Explainer](https://poloclub.github.io/cnn-explainer) — Georgia Tech · [Code](https://github.com/poloclub/cnn-explainer)

### 🛠️ Tech Stack

| Component | Tool |
|-----------|------|
| **Model** | [pathwaycom/bdh](https://github.com/pathwaycom/bdh) — 10.8M parameters, byte-level, 6 layers |
| **Training** | Based on [nanoGPT](https://github.com/karpathy/nanoGPT) loop ([Karpathy's GPT video](https://www.youtube.com/watch?v=kCc8FmEb1nY)) |
| **Metrics** | TMI/SPS/SEC from [Pragadhishnitt](https://github.com/Pragadhishnitt/bdh-pragadhishraajofficial) |
| **UI** | Gradio 6.x with custom dark dragon theme |
| **Visualization** | Plotly.js interactive charts |
| **Training data** | Tiny Shakespeare (1.1MB, byte-level encoding) |
| **Training Hardware** | Kaggle Notebooks (T4/P100 GPU) |
| **Hosting** | [HuggingFace Spaces](https://huggingface.co/spaces) |

### ⚠️ Limitations (Honest Assessment)

1. **Byte-level model:** BDH operates on raw bytes (vocab_size=256), not word tokens.
   Monosemanticity results reflect byte-pattern associations, not deep NLU.
2. **Small scale:** Our demo uses a 10.8M parameter model trained on Tiny Shakespeare.
   The paper's claims are validated at GPT-2 scale (124M+).
3. **Inference-time learning:** The Hebbian state captures co-occurrence statistics,
   not semantic understanding. Text generation after teaching is biased but noisy.
4. **Scaling benchmarks:** Memory benchmarks may use paper-informed estimates.
   Run `notebooks/train_and_benchmark.py` on Kaggle to verify with real GPU measurements.

### Built by

Solo project for the Post-Transformer Hackathon by [Pathway](https://pathway.com) | IIT Ropar E-Summit

---

*"BDH formalizes a bridge between neural computation and machine-based language
understanding. It shows how macro reasoning behavior in large AI models emerges
from micro-level neuron dynamics."* — [BDH Paper](https://arxiv.org/abs/2509.26507)
        """)


# ─── Main App ───────────────────────────────────────────────────────────────

def build_app():
    """Build the complete Gradio application."""
    with gr.Blocks(
        css=CUSTOM_CSS,
        title="🐉 Dragon Hatchling Playground",
        theme=gr.themes.Base(
            primary_hue="amber",
            secondary_hue="purple",
            neutral_hue="gray",
            font=gr.themes.GoogleFont("Inter"),
        ).set(
            body_background_fill="#0a0a0f",
            body_background_fill_dark="#0a0a0f",
            body_text_color="#F0E6D3",
            body_text_color_dark="#F0E6D3",
            body_text_color_subdued="#C9B99A",
            body_text_color_subdued_dark="#C9B99A",
            block_background_fill="#12121f",
            block_background_fill_dark="#12121f",
            block_border_color="rgba(212,175,55,0.12)",
            block_label_text_color="#d4af37",
            block_label_text_color_dark="#d4af37",
            block_title_text_color="#d4af37",
            block_title_text_color_dark="#d4af37",
            block_info_text_color="#C9B99A",
            block_info_text_color_dark="#C9B99A",
            input_background_fill="#1a1a2e",
            input_background_fill_dark="#1a1a2e",
            input_border_color="rgba(212,175,55,0.15)",
            button_primary_background_fill="#d4af37",
            button_primary_text_color="#0a0a0f",
            accordion_text_color="#C9B99A",
            accordion_text_color_dark="#C9B99A",
            table_text_color="#E8DCC8",
            table_text_color_dark="#E8DCC8",
            link_text_color="#7EC8E3",
            link_text_color_dark="#7EC8E3",
        ),
    ) as app:
        gr.HTML(HEADER_MD)

        with gr.Tabs():
            scaling_tab = build_tab_scaling()
            build_tab_monosemanticity()
            build_tab_learning()
            build_tab_about()

        # Auto-load scaling data on app start
        app.load(
            fn=scaling_tab["loader"],
            outputs=scaling_tab["outputs"],
        )

    return app


# ─── Entry Point ────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("🐉 Dragon Hatchling Playground")
    print("=" * 50)

    # Load model
    load_model()

    # Build and launch app
    app = build_app()
    app.launch(
        server_name="0.0.0.0",
        server_port=7860,
        share=False,
        show_error=True,
    )
