"""Track 2: Pure Machine Learning S-box constructor (zero-algebra neural policy).

Trains a PyTorch neural permutation policy via Gumbel-Sinkhorn doubly-stochastic
relaxation, differentiable Walsh-Hadamard & SAC objectives, and discrete
REINFORCE feedback, projected onto exact bijections via the Hungarian algorithm.
Contains zero algebraic primitives (no GF(2^8) polynomials, inverses, or affine maps).
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Dict, List, Optional

import numpy as np
import torch
import torch.nn as nn
from scipy.optimize import linear_sum_assignment

from sbox_metrics import PARITY_LUT, _eval_sac_numba, evaluate_sbox
from sbox_pure_perm import _pure_perm_cost_numba


def _build_hadamard_256(device: torch.device) -> torch.Tensor:
    """Build exact 256x256 Walsh-Hadamard matrix H[u, x] = (-1)^<u, x> on device."""
    idx = torch.arange(256, device=device, dtype=torch.int64)
    u = idx.unsqueeze(1)
    x = idx.unsqueeze(0)
    ux = u & x
    pop = torch.zeros_like(ux)
    for b in range(8):
        pop = pop + ((ux >> b) & 1)
    return torch.where((pop & 1) == 0, 1.0, -1.0)


def _build_output_parity_matrix(device: torch.device) -> torch.Tensor:
    """Build 256x255 matrix B[y, v-1] = (-1)^parity(y & v) for v in 1..255."""
    y = torch.arange(256, device=device, dtype=torch.int64).unsqueeze(1)
    v = torch.arange(1, 256, device=device, dtype=torch.int64).unsqueeze(0)
    yv = y & v
    pop = torch.zeros_like(yv)
    for b in range(8):
        pop = pop + ((yv >> b) & 1)
    return torch.where((pop & 1) == 0, 1.0, -1.0)


def _build_output_bits_matrix(device: torch.device) -> torch.Tensor:
    """Build 256x8 matrix Y_bits[y, j] in {+1, -1} for SAC computation."""
    y = torch.arange(256, device=device, dtype=torch.int64).unsqueeze(1)
    bits = torch.arange(8, device=device, dtype=torch.int64).unsqueeze(0)
    return torch.where(((y >> bits) & 1) == 0, 1.0, -1.0)


def _build_input_bit_features(device: torch.device) -> torch.Tensor:
    """Build 256x8 binary feature tensor for inputs 0..255."""
    x = torch.arange(256, device=device, dtype=torch.int64).unsqueeze(1)
    bits = torch.arange(8, device=device, dtype=torch.int64).unsqueeze(0)
    return ((x >> bits) & 1).to(dtype=torch.float32)


def _sinkhorn_log(log_alpha: torch.Tensor, n_iters: int = 12) -> torch.Tensor:
    """Batched log-domain Sinkhorn normalization returning doubly-stochastic matrices."""
    Z = log_alpha
    for _ in range(n_iters):
        Z = Z - torch.logsumexp(Z, dim=-1, keepdim=True)
        Z = Z - torch.logsumexp(Z, dim=-2, keepdim=True)
    return torch.exp(Z)


class PermutationPolicyNet(nn.Module):
    """Neural policy network producing 256x256 assignment logits over S_256."""

    def __init__(self, embed_dim: int = 64, hidden_dim: int = 256) -> None:
        super().__init__()
        self.row_embed = nn.Parameter(torch.randn(256, embed_dim) * 0.05)
        self.mlp = nn.Sequential(
            nn.Linear(8 + embed_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 256),
        )
        # Residual logit bias allows fine-grained per-entry permutation adjustments
        self.res_logits = nn.Parameter(torch.randn(256, 256) * 0.02)

    def forward(self, bit_features: torch.Tensor) -> torch.Tensor:
        h = torch.cat([bit_features, self.row_embed], dim=-1)
        logits = self.mlp(h) + self.res_logits
        # Center logits for numerical stability in Sinkhorn
        return logits - logits.mean(dim=-1, keepdim=True)


@dataclass
class PureMLResult:
    best_sbox: np.ndarray
    history: Dict[str, List[float]]
    device_used: str
    elapsed_seconds: float


def optimize_sbox_pure_ml(
    epochs: int = 350,
    batch_size: int = 16,
    lr: float = 8e-3,
    sinkhorn_iters: int = 12,
    seed: int = 42,
    device: Optional[str] = None,
    log_interval: int = 25,
) -> PureMLResult:
    """Train a zero-algebra PyTorch neural policy for 8x8 S-box construction."""
    t0 = time.perf_counter()

    torch.manual_seed(seed)
    np.random.seed(seed)
    if device is None:
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        dev = torch.device(device)
    if dev.type == "cuda":
        torch.cuda.manual_seed_all(seed)

    # Precompute fixed evaluation tensors on target device
    H = _build_hadamard_256(dev)
    B_bits = _build_output_parity_matrix(dev)
    Y_bits = _build_output_bits_matrix(dev)
    bit_features = _build_input_bit_features(dev)
    flip_indices = torch.stack(
        [torch.arange(256, device=dev, dtype=torch.int64) ^ (1 << i) for i in range(8)],
        dim=0,
    )

    # Warmup Numba evaluator
    _pure_perm_cost_numba(np.arange(256, dtype=np.uint8), PARITY_LUT, 16)

    model = PermutationPolicyNet(embed_dim=64, hidden_dim=256).to(dev)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs), eta_min=lr * 0.1)

    best_sbox = np.arange(256, dtype=np.uint8)
    best_nl = -1
    best_ddt = 256
    best_cost = float("inf")
    best_sac_dev = 1.0
    ema_cost: Optional[float] = None

    history: Dict[str, List[float]] = {
        "epoch": [],
        "loss": [],
        "curr_nl": [],
        "best_nl": [],
        "best_ddt": [],
        "best_sac_dev": [],
    }

    for epoch in range(1, epochs + 1):
        progress = (epoch - 1) / max(1, epochs - 1)
        tau = 0.90 * ((0.18 / 0.90) ** progress)
        noise_scale = 0.65 * (1.0 - 0.75 * progress)

        optimizer.zero_grad()
        logits = model(bit_features)  # (256, 256)

        # Sample Gumbel noise for doubly-stochastic relaxation
        u = torch.rand((batch_size, 256, 256), device=dev).clamp_(1e-6, 1.0 - 1e-6)
        gumbel = -torch.log(-torch.log(u))
        perturbed_logits = logits.unsqueeze(0) + noise_scale * gumbel
        P = _sinkhorn_log(perturbed_logits / tau, n_iters=sinkhorn_iters)  # (B, 256, 256)

        # Differentiable Walsh-Hadamard spectrum across all 255 linear output masks
        # Normalize by RMS(F) so temperature softening cannot artificially shrink |W|
        F = torch.matmul(P, B_bits)  # (B, 256, 255)
        f_rms = torch.sqrt(torch.mean(F * F, dim=(1, 2), keepdim=True) + 1e-6)
        W = torch.matmul(H, F) / f_rms  # (B, 256, 255)
        abs_W = torch.abs(W)

        # Smooth max |W| (drives NL upward) + 4th-moment spectral peak penalty
        beta = 0.25
        smooth_max_w = (1.0 / beta) * torch.logsumexp(beta * abs_W.reshape(batch_size, -1), dim=-1)
        spectral_peak_loss = torch.mean((abs_W / 32.0) ** 4, dim=(1, 2))

        # Differentiable SAC loss across all 8 input bit flips x 8 output bits
        out_bits = torch.matmul(P, Y_bits)  # (B, 256, 8)
        bit_rms = torch.sqrt(torch.mean(out_bits * out_bits, dim=(1, 2), keepdim=True) + 1e-6)
        out_bits_norm = out_bits / bit_rms
        flipped = out_bits_norm[:, flip_indices, :]  # (B, 8, 256, 8)
        sac_corr = torch.mean(out_bits_norm.unsqueeze(1) * flipped, dim=2)  # (B, 8, 8)
        sac_loss = torch.mean(sac_corr ** 2, dim=(1, 2))

        per_sample_loss = (smooth_max_w / 16.0) + 2.5 * spectral_peak_loss + 25.0 * sac_loss
        diff_loss = per_sample_loss.mean()

        # Single Hungarian projection per epoch (alternating mean logits and top batch logits)
        with torch.no_grad():
            if epoch % 2 == 1:
                proj_logits = logits.detach().cpu().numpy()
            else:
                top_idx = int(torch.argmin(per_sample_loss).item())
                proj_logits = perturbed_logits[top_idx].detach().cpu().numpy()

        _, col_ind = linear_sum_assignment(-proj_logits)
        curr_sbox = col_ind.astype(np.uint8)
        curr_cost, curr_mw, curr_ddt, _ = _pure_perm_cost_numba(curr_sbox, PARITY_LUT, 16)
        curr_nl = 128 - (curr_mw >> 1)
        _, _, _, curr_sac_max_dev = _eval_sac_numba(curr_sbox)

        if ema_cost is None:
            ema_cost = float(curr_cost)
        else:
            ema_cost = 0.92 * ema_cost + 0.08 * float(curr_cost)

        # REINFORCE policy gradient term from exact discrete S-box evaluation
        advantage = max(-3.0, min(3.0, (ema_cost - float(curr_cost)) / max(1.0, abs(ema_cost) * 0.1)))
        log_probs = torch.log_softmax(logits, dim=-1)
        action_idx = torch.as_tensor(curr_sbox, device=dev, dtype=torch.int64)
        selected_lp = log_probs[torch.arange(256, device=dev), action_idx].mean()
        rl_loss = -0.05 * advantage * selected_lp

        total_loss = diff_loss + rl_loss
        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
        optimizer.step()
        scheduler.step()

        # Update best discrete bijective S-box (prioritizing NL, then DDT & cost)
        if (
            (curr_nl > best_nl)
            or (curr_nl == best_nl and curr_ddt < best_ddt)
            or (curr_nl == best_nl and curr_ddt == best_ddt and curr_cost < best_cost)
        ):
            best_nl = int(curr_nl)
            best_ddt = int(curr_ddt)
            best_cost = float(curr_cost)
            best_sac_dev = float(curr_sac_max_dev)
            best_sbox = curr_sbox.copy()

        history["epoch"].append(float(epoch))
        history["loss"].append(float(total_loss.item()))
        history["curr_nl"].append(float(curr_nl))
        history["best_nl"].append(float(best_nl))
        history["best_ddt"].append(float(best_ddt))
        history["best_sac_dev"].append(float(best_sac_dev))

        if log_interval > 0 and (epoch % log_interval == 0 or epoch == 1 or epoch == epochs):
            print(
                f"  [Track 2 ML | {dev.type.upper()}] Epoch {epoch:3d}/{epochs} | "
                f"Loss={total_loss.item():.4f} | Curr NL={curr_nl} | Best NL={best_nl} | Best DDT={best_ddt}"
            )

    rep = evaluate_sbox(best_sbox, "Track 2: Pure ML")
    assert rep.bijective and rep.balanced, "Pure ML S-box failed bijectivity/balance invariant!"

    return PureMLResult(
        best_sbox=best_sbox,
        history=history,
        device_used=dev.type,
        elapsed_seconds=time.perf_counter() - t0,
    )
