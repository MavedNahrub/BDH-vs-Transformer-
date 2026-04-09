# Baby Dragon Hatchling (BDH) — Instrumented Version
# Original: https://github.com/pathwaycom/bdh
# Copyright Pathway Technology, Inc. — MIT License
#
# Instrumentation added for Dragon Hatchling Playground:
#   - capture_mode: records activations, sigma states, sparsity per layer
#   - Hebbian persistent state for inference-time learning (Module 3)
#   - Synaptic state save/load for cross-session persistence

import dataclasses
import math
import os

import torch
import torch.nn.functional as F
from torch import nn


@dataclasses.dataclass
class BDHConfig:
    n_layer: int = 6
    n_embd: int = 256
    dropout: float = 0.1
    n_head: int = 4
    mlp_internal_dim_multiplier: int = 128
    vocab_size: int = 256


def get_freqs(n, theta, dtype):
    def quantize(t, q=2):
        return (t / q).floor() * q

    return (
        1.0
        / (theta ** (quantize(torch.arange(0, n, 1, dtype=dtype)) / n))
        / (2 * math.pi)
    )


class Attention(torch.nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        nh = config.n_head
        D = config.n_embd
        N = config.mlp_internal_dim_multiplier * D // nh
        self.freqs = torch.nn.Buffer(
            get_freqs(N, theta=2**16, dtype=torch.float32).view(1, 1, 1, N)
        )

    @staticmethod
    def phases_cos_sin(phases):
        phases = (phases % 1) * (2 * math.pi)
        phases_cos = torch.cos(phases)
        phases_sin = torch.sin(phases)
        return phases_cos, phases_sin

    @staticmethod
    def rope(phases, v):
        v_rot = torch.stack((-v[..., 1::2], v[..., ::2]), dim=-1).view(*v.size())
        phases_cos, phases_sin = Attention.phases_cos_sin(phases)
        return (v * phases_cos).to(v.dtype) + (v_rot * phases_sin).to(v.dtype)

    def forward(self, Q, K, V):
        assert self.freqs.dtype == torch.float32
        assert K is Q
        _, _, T, _ = Q.size()

        r_phases = (
            torch.arange(
                0,
                T,
                device=self.freqs.device,
                dtype=self.freqs.dtype,
            ).view(1, 1, -1, 1)
        ) * self.freqs
        QR = self.rope(r_phases, Q)
        KR = QR

        # Current attention
        scores = (QR @ KR.mT).tril(diagonal=-1)
        return scores @ V


class BDH(nn.Module):
    def __init__(self, config: BDHConfig):
        super().__init__()
        assert config.vocab_size is not None
        self.config = config
        nh = config.n_head
        D = config.n_embd
        N = config.mlp_internal_dim_multiplier * D // nh

        self.decoder = nn.Parameter(torch.zeros((nh * N, D)).normal_(std=0.02))
        self.encoder = nn.Parameter(torch.zeros((nh, D, N)).normal_(std=0.02))

        self.attn = Attention(config)

        self.ln = nn.LayerNorm(D, elementwise_affine=False, bias=False)
        self.embed = nn.Embedding(config.vocab_size, D)
        self.drop = nn.Dropout(config.dropout)
        self.encoder_v = nn.Parameter(torch.zeros((nh, D, N)).normal_(std=0.02))

        self.lm_head = nn.Parameter(
            torch.zeros((D, config.vocab_size)).normal_(std=0.02)
        )

        self.apply(self._init_weights)

        # === Instrumentation ===
        self.capture_mode = False
        self.captured = {"activations": [], "sigma": [], "attention": []}

        # === Inference-time learning (Module 3) ===
        self.hebbian_state = None
        self.hebbian_lr = 0.01  # Learning rate for Hebbian updates
        self.inference_learning_mode = False

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def reset_capture(self):
        """Clear all captured data for a fresh run."""
        self.captured = {"activations": [], "sigma": [], "attention": []}

    def forward(self, idx, targets=None):
        C = self.config

        B, T = idx.size()
        D = C.n_embd
        nh = C.n_head
        N = D * C.mlp_internal_dim_multiplier // nh

        x = self.embed(idx).unsqueeze(1)
        x = self.ln(x)  # B, 1, T, D

        for level in range(C.n_layer):
            x_latent = x @ self.encoder

            x_sparse = F.relu(x_latent)  # B, nh, T, N

            # === Capture activations ===
            if self.capture_mode:
                sparsity = (x_sparse == 0).float().mean().item()
                self.captured["activations"].append(
                    {
                        "layer": level,
                        "type": "x_sparse",
                        "map": x_sparse[0, 0].detach().cpu().numpy(),  # [T, N]
                        "sparsity_pct": sparsity * 100,
                        "active_count": int((x_sparse[0, 0] > 0).sum().item()),
                        "total_count": int(x_sparse[0, 0].numel()),
                    }
                )

            yKV = self.attn(
                Q=x_sparse,
                K=x_sparse,
                V=x,
            )
            yKV = self.ln(yKV)

            y_latent = yKV @ self.encoder_v
            y_sparse = F.relu(y_latent)

            # === Capture y_sparse activations ===
            if self.capture_mode:
                y_sparsity = (y_sparse == 0).float().mean().item()
                self.captured["activations"].append(
                    {
                        "layer": level,
                        "type": "y_sparse",
                        "map": y_sparse[0, 0].detach().cpu().numpy(),
                        "sparsity_pct": y_sparsity * 100,
                        "active_count": int((y_sparse[0, 0] > 0).sum().item()),
                        "total_count": int(y_sparse[0, 0].numel()),
                    }
                )

            xy_sparse = x_sparse * y_sparse  # B, nh, T, N — Hebbian product (σ)

            # === Capture sigma state ===
            if self.capture_mode:
                sigma_sparsity = (xy_sparse == 0).float().mean().item()
                self.captured["sigma"].append(
                    {
                        "layer": level,
                        "state": xy_sparse[0, 0].detach().cpu().numpy(),  # [T, N]
                        "sparsity_pct": sigma_sparsity * 100,
                        "mean_activation": float(xy_sparse[0, 0].mean().item()),
                        "max_activation": float(xy_sparse[0, 0].max().item()),
                    }
                )

            # === Inference-time learning: accumulate Hebbian state ===
            if self.inference_learning_mode:
                xy_mean = xy_sparse.mean(dim=2)  # B, nh, N — mean over tokens
                if self.hebbian_state is None:
                    self.hebbian_state = xy_mean.detach().clone()
                else:
                    self.hebbian_state = (
                        self.hebbian_state + self.hebbian_lr * xy_mean.detach()
                    )

            xy_sparse = self.drop(xy_sparse)

            yMLP = (
                xy_sparse.transpose(1, 2).reshape(B, 1, T, N * nh) @ self.decoder
            )  # B, 1, T, D
            y = self.ln(yMLP)
            x = self.ln(x + y)

        logits = x.view(B, T, D) @ self.lm_head
        loss = None
        if targets is not None:
            loss = F.cross_entropy(
                logits.view(-1, logits.size(-1)), targets.view(-1)
            )

        return logits, loss

    @torch.no_grad()
    def generate(
        self,
        idx: torch.Tensor,
        max_new_tokens: int,
        temperature: float = 1.0,
        top_k: int | None = None,
    ) -> torch.Tensor:

        for _ in range(max_new_tokens):
            idx_cond = idx
            logits, _ = self(idx_cond)
            logits = logits[:, -1, :] / temperature
            if top_k is not None:
                values, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < values[:, [-1]]] = float("-inf")
            probs = F.softmax(logits, dim=-1)
            idx_next = torch.multinomial(probs, num_samples=1)
            idx = torch.cat((idx, idx_next), dim=1)
        return idx

    # === Inference-time learning helpers ===

    def reset_hebbian_state(self):
        """Reset the accumulated Hebbian state."""
        self.hebbian_state = None

    def get_hebbian_state_info(self):
        """Return info about the current Hebbian state for display."""
        if self.hebbian_state is None:
            return {"active": False, "norm": 0.0, "shape": None}
        return {
            "active": True,
            "norm": float(self.hebbian_state.norm().item()),
            "mean": float(self.hebbian_state.mean().item()),
            "max": float(self.hebbian_state.max().item()),
            "nonzero_pct": float(
                (self.hebbian_state > 0).float().mean().item() * 100
            ),
            "shape": list(self.hebbian_state.shape),
        }

    def save_synaptic_state(self, path: str):
        """Save the Hebbian state for cross-session persistence."""
        os.makedirs(os.path.dirname(path) if os.path.dirname(path) else ".", exist_ok=True)
        state = {
            "hebbian_state": self.hebbian_state,
            "config": dataclasses.asdict(self.config),
        }
        torch.save(state, path)

    def load_synaptic_state(self, path: str):
        """Load a previously saved Hebbian state."""
        if os.path.exists(path):
            state = torch.load(path, map_location="cpu", weights_only=False)
            self.hebbian_state = state["hebbian_state"]
            return True
        return False

    # === Monosemanticity analysis helpers ===

    def get_synapse_activations_for_text(self, text: str):
        """
        Run a text through the model and return per-synapse activations.
        Returns dict with per-layer sigma data.
        """
        tokens = torch.tensor(
            bytearray(text, "utf-8"), dtype=torch.long
        ).unsqueeze(0)

        self.capture_mode = True
        self.reset_capture()

        with torch.no_grad():
            self(tokens)

        self.capture_mode = False

        result = {
            "text": text,
            "n_tokens": tokens.shape[1],
            "layers": [],
        }

        for sigma_data in self.captured["sigma"]:
            layer_info = {
                "layer": sigma_data["layer"],
                "mean_activations": sigma_data["state"].mean(axis=0).tolist(),
                "max_activations": sigma_data["state"].max(axis=0).tolist(),
                "sparsity_pct": sigma_data["sparsity_pct"],
            }
            result["layers"].append(layer_info)

        return result
