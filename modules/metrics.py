"""
Advanced BDH Metrics — TMI, SPS, SEC
Implements the three frontier metrics from Pragadhishnitt/bdh-pragadhishraajofficial
for quantitative evaluation of BDH's structural properties.

References:
  - TMI: Topological Modularity Index — measures graph modularity of synapse structure
  - SPS: Synaptic Persistence Score — measures stability of synapses over time
  - SEC: Sparsity-Entropy Correlation — measures relationship between sparsity and information
  - Paper: arxiv.org/abs/2509.26507 Section 5 (Emergence) and Section 6 (Interpretability)
  - Community: github.com/Pragadhishnitt/bdh-pragadhishraajofficial
"""

import numpy as np
import torch


def compute_tmi(model, text_samples, top_k_neurons=128):
    """
    Topological Modularity Index (TMI)
    
    Measures how modular BDH's internal graph structure is.
    High TMI = neurons organize into distinct functional communities
    (currency neurons cluster together, country neurons cluster together, etc.)
    
    Method:
    1. Run multiple texts through the model
    2. Extract σ (sigma) activation vectors per text
    3. Compute neuron-neuron co-activation matrix
    4. Measure modularity: ratio of within-cluster vs between-cluster connections
    
    Returns: TMI score in [0, 1], where 1 = perfectly modular
    """
    co_activation = None
    n_samples = 0

    for text in text_samples:
        tokens = torch.tensor(
            bytearray(text, "utf-8"), dtype=torch.long
        ).unsqueeze(0)

        model.capture_mode = True
        model.reset_capture()
        with torch.no_grad():
            model(tokens)
        model.capture_mode = False

        if not model.captured["sigma"]:
            continue

        # Use first layer sigma, mean over tokens
        sigma = model.captured["sigma"][0]["state"]  # [T, N]
        n_show = min(top_k_neurons, sigma.shape[1])
        sigma_mean = sigma.mean(axis=0)[:n_show]  # [N]

        # Binary activation: 1 if above mean
        binary = (sigma_mean > sigma_mean.mean()).astype(np.float32)

        # Outer product gives co-activation
        outer = np.outer(binary, binary)
        if co_activation is None:
            co_activation = outer
        else:
            co_activation += outer
        n_samples += 1

    if co_activation is None or n_samples == 0:
        return 0.0, {}

    co_activation /= n_samples

    # Compute modularity using spectral method
    # Normalize co-activation matrix
    degree = co_activation.sum(axis=1)
    total_edges = degree.sum()

    if total_edges < 1e-8:
        return 0.0, {"n_samples": n_samples, "n_neurons": top_k_neurons}

    # Expected connections under null model
    expected = np.outer(degree, degree) / total_edges

    # Modularity matrix B = A - expected
    B = co_activation - expected

    # Use sign of leading eigenvector for 2-community partition
    try:
        eigenvalues, eigenvectors = np.linalg.eigh(B)
        leading = eigenvectors[:, -1]
        partition = (leading > 0).astype(np.float32)
    except np.linalg.LinAlgError:
        partition = np.random.randint(0, 2, size=len(degree)).astype(np.float32)

    # Compute Q (Newman modularity)
    Q = 0.0
    n = len(degree)
    for i in range(n):
        for j in range(n):
            if partition[i] == partition[j]:
                Q += B[i, j]
    Q /= total_edges if total_edges > 0 else 1.0

    # Normalize to [0, 1]
    tmi = max(0.0, min(1.0, Q))

    details = {
        "n_samples": n_samples,
        "n_neurons": n_show,
        "modularity_Q": float(Q),
        "cluster_sizes": [int(partition.sum()), int(len(partition) - partition.sum())],
    }

    return float(tmi), details


def compute_sps(model, text_samples, n_repetitions=3):
    """
    Synaptic Persistence Score (SPS)
    
    Measures how stable BDH synapses are over repeated exposures.
    High SPS = synapses maintain consistent activation patterns
    (important for reliable memory and interpretability)
    
    Method:
    1. Run same texts through model multiple times
    2. Track which synapses fire each time
    3. Compute Jaccard similarity of active synapse sets across runs
    
    Returns: SPS score in [0, 1], where 1 = perfectly persistent
    """
    all_patterns = []

    for rep in range(n_repetitions):
        rep_pattern = []
        for text in text_samples:
            tokens = torch.tensor(
                bytearray(text, "utf-8"), dtype=torch.long
            ).unsqueeze(0)

            model.capture_mode = True
            model.reset_capture()
            with torch.no_grad():
                model(tokens)
            model.capture_mode = False

            if model.captured["sigma"]:
                sigma = model.captured["sigma"][0]["state"]
                # Binary: which synapses are active (above threshold)
                active = (sigma.mean(axis=0) > 0).astype(np.float32)
                rep_pattern.append(active)

        if rep_pattern:
            all_patterns.append(np.concatenate(rep_pattern))

    if len(all_patterns) < 2:
        return 0.0, {}

    # Compute pairwise Jaccard similarity between repetitions
    jaccard_scores = []
    for i in range(len(all_patterns)):
        for j in range(i + 1, len(all_patterns)):
            a = all_patterns[i]
            b = all_patterns[j]
            min_len = min(len(a), len(b))
            a, b = a[:min_len], b[:min_len]
            intersection = np.sum(a * b)
            union = np.sum(np.maximum(a, b))
            if union > 0:
                jaccard_scores.append(intersection / union)

    sps = float(np.mean(jaccard_scores)) if jaccard_scores else 0.0

    details = {
        "n_repetitions": n_repetitions,
        "n_samples": len(text_samples),
        "jaccard_scores": [float(j) for j in jaccard_scores],
        "min_jaccard": float(min(jaccard_scores)) if jaccard_scores else 0,
        "max_jaccard": float(max(jaccard_scores)) if jaccard_scores else 0,
    }

    return sps, details


def compute_sec(model, text_samples):
    """
    Sparsity-Entropy Correlation (SEC)
    
    Measures the relationship between activation sparsity and information content.
    Negative SEC = higher sparsity concentrates information into fewer synapses
    (this is the desirable behavior — sparse but informative)
    
    Method:
    1. For each text, compute sparsity (% zero activations) and entropy
    2. Entropy = Shannon entropy of the non-zero activation distribution
    3. Compute Pearson correlation between sparsity and entropy
    
    Returns: SEC in [-1, 1], where negative = sparsity concentrates info
    """
    sparsities = []
    entropies = []

    for text in text_samples:
        tokens = torch.tensor(
            bytearray(text, "utf-8"), dtype=torch.long
        ).unsqueeze(0)

        model.capture_mode = True
        model.reset_capture()
        with torch.no_grad():
            model(tokens)
        model.capture_mode = False

        if not model.captured["sigma"]:
            continue

        for sigma_data in model.captured["sigma"]:
            state = sigma_data["state"]  # [T, N]
            flat = state.flatten()

            # Sparsity
            sparsity = float((flat == 0).sum() / len(flat))
            sparsities.append(sparsity)

            # Shannon entropy of non-zero activations
            nonzero = flat[flat > 0]
            if len(nonzero) > 0:
                # Normalize to probability distribution
                probs = nonzero / nonzero.sum()
                entropy = -float(np.sum(probs * np.log2(probs + 1e-10)))
            else:
                entropy = 0.0
            entropies.append(entropy)

    if len(sparsities) < 3:
        return 0.0, {}

    # Pearson correlation
    sparsities = np.array(sparsities)
    entropies = np.array(entropies)

    if np.std(sparsities) < 1e-10 or np.std(entropies) < 1e-10:
        sec = 0.0
    else:
        sec = float(np.corrcoef(sparsities, entropies)[0, 1])

    details = {
        "n_measurements": len(sparsities),
        "mean_sparsity": float(np.mean(sparsities)),
        "mean_entropy": float(np.mean(entropies)),
        "std_sparsity": float(np.std(sparsities)),
        "std_entropy": float(np.std(entropies)),
    }

    return sec, details


def compute_all_metrics(model, text_samples=None):
    """
    Run all three frontier metrics (TMI, SPS, SEC) on the model.
    Returns formatted results dict + markdown summary.
    """
    if text_samples is None:
        text_samples = [
            "The dollar rose sharply against the euro today",
            "France and Germany signed a new trade agreement",
            "The ancient forest stretched beyond the horizon",
            "She walked to the store and bought some bread",
            "Bitcoin crashed below thirty thousand dollars",
            "Japan and India discussed military cooperation",
            "The river flowed gently through the green valley",
            "He turned on the computer and checked his email",
            "The pound sterling weakened after the vote",
            "Brazil hosted the international climate summit",
            "Snow covered the mountain peaks at dawn",
            "The meeting was scheduled for three o clock",
        ]

    tmi, tmi_details = compute_tmi(model, text_samples)
    sps, sps_details = compute_sps(model, text_samples, n_repetitions=3)
    sec, sec_details = compute_sec(model, text_samples)

    results = {
        "tmi": {"score": tmi, "details": tmi_details},
        "sps": {"score": sps, "details": sps_details},
        "sec": {"score": sec, "details": sec_details},
    }

    markdown = f"""
### 📊 Frontier Metrics (TMI · SPS · SEC)

*Methodology adapted from [Pragadhishnitt](https://github.com/Pragadhishnitt/bdh-pragadhishraajofficial)*

| Metric | Score | Interpretation |
|--------|-------|----------------|
| **TMI** (Topological Modularity Index) | **{tmi:.3f}** | {'High — neurons form distinct functional communities' if tmi > 0.3 else 'Moderate — some clustering visible' if tmi > 0.1 else 'Low — neurons not strongly clustered'} |
| **SPS** (Synaptic Persistence Score) | **{sps:.3f}** | {'High — synapses fire consistently across runs' if sps > 0.8 else 'Moderate — reasonable stability' if sps > 0.5 else 'Low — activation patterns vary'} |
| **SEC** (Sparsity-Entropy Correlation) | **{sec:.3f}** | {'Negative (desirable) — sparsity concentrates information' if sec < -0.1 else 'Near zero — no strong relationship' if abs(sec) < 0.1 else 'Positive — sparser = less informative'} |

**What these metrics mean:**
- **TMI** measures whether BDH's neurons self-organize into functional modules
  (like currency-detecting clusters vs country-detecting clusters). The BDH paper
  Section 5 shows this emerges spontaneously from the scale-free graph structure.
- **SPS** measures whether the same synapses fire reliably for the same input
  across repeated runs. High SPS = deterministic, interpretable behavior.
- **SEC** measures whether BDH achieves the ideal: high sparsity WITH high information
  density. Negative SEC means fewer active neurons carry MORE information — exactly
  what the ~5% activation rate from Section 6 predicts.

*Measured on {len(text_samples)} text samples spanning currency, country, nature, and neutral categories.*
"""

    return results, markdown
