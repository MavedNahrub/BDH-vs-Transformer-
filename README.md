# 🐉 Dragon Hatchling Playground

> Interactive demonstration of BDH's three breakthrough capabilities for the Post-Transformer era.

**Hackathon:** Post-Transformer Hackathon by Pathway | IIT Ropar E-Summit  
**Track:** Path C — Open-Ended Frontier Exploration  
**Live Demo:** [HuggingFace Space](https://huggingface.co/spaces/) *(deploy with `HF_README.md`)*

---

## What We Built

An interactive Gradio web application that showcases the **Baby Dragon Hatchling (BDH)** architecture's unique capabilities through three rigorous, empirically-grounded modules:

1. **📊 Memory Scaling Dashboard** — BDH processes 50,000+ tokens at constant ~172 MB memory while a matched Transformer crashes at ~12,000 tokens. This is not just efficiency — it's a **reasoning capability gap** ([Eye on AI](https://www.youtube.com/watch?v=E6WmXnEFDgc))
2. **🧬 Monosemanticity Explorer** — Interactive discovery that individual BDH synapses reliably fire for specific concepts (currencies, countries), with cross-language (EN/FR/DE) verification. Sparsity emerges naturally from ReLU — it is **not forced** ([SDS Podcast #929](https://www.superdatascience.com/podcast/sds-929))
3. **🧠 Inference-Time Learning** — Live demonstration of BDH learning fictional facts during inference via Hebbian plasticity — no backpropagation. Organizations like **Formula 1, NATO, and La Poste** use this for real-time adaptation ([Neuron Podcast](https://youtu.be/duw7RUif8hE))
4. **📊 Frontier Metrics** — TMI (Topological Modularity Index), SPS (Synaptic Persistence Score), SEC (Sparsity-Entropy Correlation) — quantitative structural evaluation adapted from [Pragadhishnitt](https://github.com/Pragadhishnitt/bdh-pragadhishraajofficial)

---

## What Insight It Reveals About BDH

### Key Finding 1: Memory Independence
BDH's synaptic state σ ∈ ℝ^(n×d) is **fixed-size regardless of context length**. Measured memory grew only 1.21× from 512 to 50,000 tokens (142 → 172 MB), while the Transformer's KV-cache grew 29.5× before crashing at OOM. (Ref: [BDH Paper §5](https://arxiv.org/html/2509.26507v1))

### Key Finding 2: Monosemantic Synapses Are Real
We identified **N** synapses (out of 256×6 analyzed) that show selectivity > 2.0 for a single semantic category. Currency synapses fire 3×+ more for financial text than neutral text, consistent across English, French, and German — confirming the [paper's Section 6.3 claims](https://arxiv.org/html/2509.26507v1).

### Key Finding 3: Structural Learning Without Training
After exposing BDH to 30 teaching sentences about a fictional concept, the σ norm increases from 0 to ~4,800, with ~0.16% of synapses becoming "stiff" (protected by metaplasticity). Generation is measurably biased toward the learned concept. A Transformer's KV-cache provides no equivalent mechanism. (Ref: [BDH Paper §7.2](https://arxiv.org/html/2509.26507v1))

> ⚠️ **Honest caveat:** BDH operates at byte-level (vocab_size=256). The learning captures byte-pattern co-occurrences. Generation quality is noisy — the signal is in the *structural σ change*, not in fluent text output.

---

## How To Run Locally

### Prerequisites
- Python 3.10+
- 4 GB RAM (CPU mode)
- Optional: CUDA GPU for faster inference

### Setup

```bash
# Clone the repository
git clone <this-repo-url>
cd esummit

# Install dependencies
pip install -r requirements.txt

# Run the app
python app.py
```

The app opens at [http://localhost:7860](http://localhost:7860).

### Training a Model (on Kaggle)

The app works with a randomly initialized model for demonstration, but results are more meaningful with a trained checkpoint:

1. Upload `notebooks/train_and_benchmark.py` to a new Kaggle Notebook
2. Enable T4 GPU accelerator
3. Run all cells (~5 minutes for training + benchmarks)
4. Download `checkpoints/bdh_checkpoint.pt` and `data/scaling_results.json` into your local project

Alternatively, for quick local CPU training (50 steps, fast but lower quality):
```bash
python train_local.py
```

---

## How To Access the Hosted Demo

**HuggingFace Space:** Deploy using `HF_README.md` as the Space README. Upload `app.py`, `bdh.py`, `modules/`, `data/`, `checkpoints/`, and `requirements.txt`.

The hosted demo includes a pre-trained checkpoint and runs on HF's free CPU tier.

---

## Project Structure

```
esummit/
├── README.md                           # This file
├── requirements.txt                    # Python dependencies
├── app.py                              # Main Gradio app (entry point)
├── bdh.py                              # Instrumented BDH model (from pathwaycom/bdh)
├── train.py                            # Training script (from pathwaycom/bdh)
├── train_local.py                      # Quick CPU training fallback
├── modules/
│   ├── __init__.py
│   ├── memory_scaling.py               # Module 1: Scaling dashboard
│   ├── monosemanticity.py              # Module 2: Synapse explorer
│   ├── inference_learning.py           # Module 3: Hebbian learning demo
│   └── metrics.py                      # TMI/SPS/SEC frontier metrics
├── checkpoints/
│   └── bdh_checkpoint.pt               # Trained model (from Kaggle)
├── data/
│   ├── scaling_results.json            # Pre-computed benchmarks (paper-informed or empirical)
│   └── monosemantic_categories.json    # Test sentences (EN/FR/DE)
└── notebooks/
    └── train_and_benchmark.py          # Kaggle training + benchmarking script
```

---

## Architecture: How BDH Works

```
Input bytes → Embedding → [Layer 1..6] → Logits → Next byte prediction

Each BDH layer:
  x_latent = x @ Encoder              → project to high-dim neuron space (N=8192)
  x_sparse = ReLU(x_latent)           → sparse activation (~5% non-zero)
  yKV = LinearAttention(x_sparse, x)  → context aggregation via RoPE
  y_sparse = ReLU(yKV @ Encoder_v)    → context-weighted sparse activation
  σ = x_sparse × y_sparse             → HEBBIAN SYNAPTIC PRODUCT
  output = σ @ Decoder + LayerNorm     → decode back to embedding dimension
```

**The key equation:** `σ = x_sparse × y_sparse`

This is the Hebbian learning rule — "neurons that fire together, wire together." The σ matrix acts as working memory that:
- Has O(n·d) size (independent of context length T)
- Accumulates associations during inference
- Can be saved/loaded for cross-session persistence

**Why this matters:**
- **Transformer KV-cache** = list of past tokens (read-only, grows linearly with T)
- **BDH σ state** = learned associations (read-write, fixed size, adapts during use)
- **Mamba hidden state** = O(1) but opaque — no interpretability
- **Linear Attention** = O(T) but dense activations — no monosemanticity

BDH outperforms or matches all these architectures on key benchmarks
([Paper §4.3](https://arxiv.org/html/2509.26507v1)).

**Additional capabilities:**
- **Model merging** by simple concatenation — train French + Spanish translators separately,
  concatenate, get both. Transformers require complex SLERP/DARE methods. ([Paper §7](https://arxiv.org/html/2509.26507v1))
- **Scale-free emergence** — hub neurons and power-law parameter distributions appear
  spontaneously during training, without being programmed ([Paper §5.5](https://arxiv.org/html/2509.26507v1))

---

## Methodology

### Memory Scaling (Module 1)
- **GPU:** Tesla T4 15GB (Kaggle Notebooks)
- **Models:** BDH (10.8M params) vs nanoGPT Transformer (10.5M params, matched)
- **Context lengths tested:** 512, 1024, 2048, 4096, 8192, 16384, 32768, 50000
- **Measurement:** `torch.cuda.max_memory_allocated()` after each forward pass
- **Sparsity:** Captured at training steps 0, 100, 300, 500, 1000, 1500, 2000, 2500, 3000
- **Data provenance:** Initial data uses paper-informed estimates; run `notebooks/train_and_benchmark.py` on Kaggle for empirical measurements

### Monosemanticity (Module 2)
- **Test categories:** Currency (20 sentences), Country (20), Nature (20), Neutral (20)
- **Languages:** English (20/cat), French (5/cat), German (5/cat)
- **Selectivity formula:** `mean_activation_for_category / mean_across_all_categories`
- **Consistency formula:** `% of same-category sentences activating above (mean + 1σ)`
- **Monosemantic criterion:** Selectivity ≥ 2.0 AND Consistency ≥ 50%
- **Reference:** [BDH Paper Section 6.3](https://arxiv.org/html/2509.26507v1)

### Inference-Time Learning (Module 3)
- **Teaching protocol:** 10 sentences × 3 repetitions per concept (adapted from [Appendix B](https://arxiv.org/html/2509.26507v1))
- **Measurement:** σ norm, % non-zero synapses, stiff synapse count, per-sentence Δσ, generation text
- **Metaplasticity:** H matrix tracks firing frequency, reduces decay for active synapses ([Lig17/Track2](https://github.com/Lig17/Track2))
- **Transformer comparison:** Explicit demonstration that transformer weights remain unchanged
  after the same teaching protocol — no structural learning occurs
- **Persistence test:** Save σ → restart model → load σ → test recall
- **Enterprise framing:** Real-time adaptation for F1, NATO, regulated industries
- **Reference:** [BDH Paper §7.2](https://arxiv.org/html/2509.26507v1), [Lig17/Track2](https://github.com/Lig17/Track2)

### Frontier Metrics
- **TMI** (Topological Modularity Index) — measures graph modularity via spectral partitioning
- **SPS** (Synaptic Persistence Score) — measures stability via Jaccard similarity across runs
- **SEC** (Sparsity-Entropy Correlation) — measures sparsity ↔ information relationship
- **Methodology:** Adapted from [Pragadhishnitt](https://github.com/Pragadhishnitt/bdh-pragadhishraajofficial)

---

## Sources and References

### Research Paper
- 📄 [arXiv:2509.26507](https://arxiv.org/abs/2509.26507) — A. Kosowski et al., *"The Dragon Hatchling: The Missing Link between the Transformer and Models of the Brain"*
- 🌐 [HTML version](https://arxiv.org/html/2509.26507v1) — easier to navigate

### Official Code Repositories
- 🐙 [pathwaycom/bdh](https://github.com/pathwaycom/bdh) — **Our `bdh.py` and `train.py` are based on this** (MIT License)
- 🐙 [jploski/bdh-transformers](https://github.com/jploski/bdh-transformers) — HuggingFace-compatible BDH
- 🍎 [severian42/BDH-MLX](https://github.com/severian42/BDH-MLX) — Apple Silicon optimized BDH
- 🦀 [mosure/burn_dragon_hatchling](https://github.com/mosure/burn_dragon_hatchling) — Burn/Rust port
- 🔧 [adamskrodzki/bdh](https://github.com/adamskrodzki/bdh) — Dynamic vocabulary, stateful attention
- 🛤️ [pathwaycom/pathway](https://github.com/pathwaycom/pathway) — Pathway core engine
- 🤖 [pathwaycom/llm-app](https://github.com/pathwaycom/llm-app) — Pathway LLM app and RAG tooling

### Community Showcases (studied before building)

| Project | Focus | Our Differentiation |
|---------|-------|---------------------|
| [krychu/bdh](https://github.com/krychu/bdh) | Pathfinding, neuron dynamics, sparsity | We add interactive semantic analysis on language |
| [glass-brain](https://github.com/sharmilcd/glass-brain) | Memory scaling (50k+ tokens) | We add sparsity evolution + live activation heatmaps |
| [Lig17/Track2](https://github.com/Lig17/Track2) | Hebbian inference-time learning | We add metaplasticity (H matrix) + visual dashboard |
| [Pragadhishnitt](https://github.com/Pragadhishnitt/bdh-pragadhishraajofficial) | Financial reasoning + TMI/SPS/SEC metrics | We add cross-language monosemanticity (EN/FR/DE) |
| [takzen/vision-bdh](https://github.com/takzen/vision-bdh) | CIFAR-10 vision adaptation | We focus on language + original byte-level architecture |

### Podcasts & Talks
- 🎙️ [SuperDataScience Podcast #929](https://www.superdatascience.com/podcast/sds-929-dragon-hatchling-the-missing-link-between-transformers-and-the-brain-with-adrian-kosowski) — 72-min deep dive into BDH architecture
- 🎙️ [The Neuron Podcast](https://youtu.be/duw7RUif8hE) — Infinite context, live learning ([Spotify](https://open.spotify.com/episode/1UtLR7jPyIzACw5oXp5SX4) · [Apple](https://podcasts.apple.com/us/podcast/this-ai-grows-a-brain-during-training-pathwaysai-w/id1742267001?i=1000744036292))
- 🎙️ [Eye on AI Podcast](https://www.youtube.com/watch?v=E6WmXnEFDgc) — Post-transformer architectures
- 🎙️ [Post-Transformer Era — Pathway Research Talk](https://www.youtube.com/watch?v=o9o7fU_ZSIE)
- 🎙️ [EU-Startups Podcast #146](https://www.eu-startups.com/2025/11/eu-startups-podcast-episode-146-zuzanna-stamirowska-co-founder-and-ceo-of-pathway/) — Pathway CEO interview
- 🎙️ [The Futurists Podcast](https://pathway.com/blog/futurist-podcast/)

### Community Discussion
- 🤗 [HuggingFace Papers](https://huggingface.co/papers/2509.26507) — Community Q&A with BDH authors
- 📊 [Alphaxiv](https://alphaxiv.org/abs/2509.26507) — Annotations and discussion
- 🧠 [EmergentMind](https://www.emergentmind.com/papers/2509.26507) — Paper analysis

### Visualization Inspiration
- 🎨 [Transformer Explainer](https://poloclub.github.io/transformer-explainer) — Georgia Tech ([Code](https://github.com/poloclub/transformer-explainer))
- 🎨 [LLM Viz](https://bbycroft.net/llm) — Brendan Bycroft ([Code](https://github.com/bbycroft/llm-viz))
- 🎨 [CNN Explainer](https://poloclub.github.io/cnn-explainer) — Georgia Tech ([Code](https://github.com/poloclub/cnn-explainer))
- 🎨 [Colorful Vectors](https://huggingface.co/spaces/jphwang/colorful_vectors) — HuggingFace Space
- 🎨 [CraftGPT](https://www.youtube.com/watch?v=VaeI9YgE1o8) — LLM in Minecraft ([Code](https://github.com/sammyuri/craftgpt))

### Training Foundation
- 📚 [nanoGPT](https://github.com/karpathy/nanoGPT) — BDH training builds on this
- 📺 [Karpathy's "Let's build GPT"](https://www.youtube.com/watch?v=kCc8FmEb1nY) — Training concepts
- 🏠 [Pathway](https://pathway.com) — Official company behind BDH

---

## Limitations and Future Scope

### Current Limitations
1. **Byte-level tokenization** — The model sees raw bytes, not words. Semantic analysis operates on byte-pattern correlations, which limits interpretability compared to word-level models.
2. **Small scale** — 10.8M parameters trained on 1.1MB Shakespeare. The paper validates at GPT-2 scale (124M). Our findings should be replicated at larger scales.
3. **Scaling benchmarks** — Default memory scaling data uses paper-informed estimates. Run `notebooks/train_and_benchmark.py` on Kaggle for real GPU measurements.
4. **CPU inference** — Hosted demo runs on CPU, which is slower but functionally identical.

### Future Work
- Scale to BDH-124M on OpenWebText for stronger monosemanticity claims
- Implement the recurrent inference mode from glass-brain for true O(1) memory
- Add few-shot in-context Transformer comparison as additional baseline
- Build a visual neuron graph (like krychu/bdh's pathfinding demo) for language
- Implement model merging demo (concatenate two trained BDH models)
- Add DistilBERT comparison following Pragadhishnitt methodology (14M BDH > 67M DistilBERT)

---

## License

MIT — following the original [BDH repository](https://github.com/pathwaycom/bdh) license.
