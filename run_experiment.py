"""Unified 1-Reference + 3-Tracks experiment runner: S-box optimization, AES-CBC encryption, and plots."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from image_analysis import analyze_image_encryption, load_benchmark_image
from sbox_hybrid_algebra import optimize_sbox_hybrid_algebra
from sbox_metrics import AES_SBOX, SBoxReport, evaluate_sbox, warmup_numba
from sbox_pure_ml import optimize_sbox_pure_ml
from sbox_pure_perm import optimize_sbox_pure_permutation


def save_plots(
    out_dir: Path,
    pure_hist: Dict[str, List[float]],
    ml_hist: Dict[str, List[float]],
    hybrid_hist: Dict[str, List[float]],
    reports: List[SBoxReport],
    orig_img: np.ndarray,
    cipher_aes: np.ndarray,
    cipher_pure: np.ndarray,
    cipher_ml: np.ndarray,
    cipher_hybrid: np.ndarray,
    dec_hybrid: np.ndarray,
) -> None:
    """Save convergence, NL gap, visual encryption, and histogram comparison plots."""
    # 1. Optimization convergence across all 3 tracks
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))

    axes[0].plot(pure_hist["step"], pure_hist["best_nl"], marker="o", markersize=3, label="Best NL (Track 1)")
    axes[0].axhline(112, color="r", linestyle="--", label="Target / AES NL (112)")
    axes[0].set_title("Track 1: Pure Metaheuristic (MCGA-SA + UCB1)")
    axes[0].set_xlabel("Iteration")
    axes[0].set_ylabel("Nonlinearity (NL)")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    ax_ml_loss = axes[1].twinx()
    l1 = axes[1].plot(ml_hist["epoch"], ml_hist["best_nl"], color="#1E40AF", linewidth=2, label="Best NL (Track 2)")
    l2 = axes[1].axhline(112, color="r", linestyle="--", label="Target / AES NL (112)")
    l3 = ax_ml_loss.plot(ml_hist["epoch"], ml_hist["loss"], color="#64748B", alpha=0.6, linestyle=":", label="Surrogate Loss")
    axes[1].set_title("Track 2: Pure ML (Gumbel-Sinkhorn Policy)")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Nonlinearity (NL)")
    ax_ml_loss.set_ylabel("Loss")
    lines = l1 + [l2] + l3
    axes[1].legend(lines, [ln.get_label() for ln in lines], loc="center right", fontsize=8)
    axes[1].grid(alpha=0.3)

    axes[2].plot(hybrid_hist["iter"], hybrid_hist["sac_mean"], marker="o", markersize=3, label="SAC Mean")
    axes[2].plot(hybrid_hist["iter"], hybrid_hist["bic_sac"], marker="s", markersize=3, label="BIC-SAC Mean")
    axes[2].axhline(0.5, color="r", linestyle="--", label="Ideal (0.500)")
    axes[2].set_title("Track 3: Hybrid GF(2^8) EA (NL=112 Guaranteed)")
    axes[2].set_xlabel("Generation")
    axes[2].set_ylabel("Avalanche Value")
    axes[2].legend()
    axes[2].grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(out_dir / "convergence_plots.png", dpi=150)
    plt.close(fig)

    # 2. Nonlinearity gap chart (Reference + 3 Tracks)
    fig, ax = plt.subplots(figsize=(9, 4.2))
    labels = [r.name for r in reports]
    nls = [r.nl_min for r in reports]
    colors = ["#0F172A", "#D97706", "#7C3AED", "#1E40AF"]
    bars = ax.bar(labels, nls, color=colors, width=0.55)
    ax.axhline(112, color="r", linestyle="--", linewidth=1.3, label="Theoretical Gold Standard (NL = 112)")
    ax.set_ylim(0, 124)
    ax.set_ylabel("Minimum Nonlinearity (NL)")
    ax.set_title("Algebraic vs. Non-Algebraic S-Box Nonlinearity Gap")
    for bar, val in zip(bars, nls):
        ax.text(bar.get_x() + bar.get_width() / 2.0, val + 2.0, f"{val}", ha="center", va="bottom", fontweight="bold")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    plt.xticks(rotation=12, ha="right")
    fig.tight_layout()
    fig.savefig(out_dir / "nl_gap_comparison.png", dpi=150)
    plt.close(fig)

    # 3. Image encryption visual comparison (Original + 4 tracks + Decrypted)
    fig, axes = plt.subplots(2, 3, figsize=(13, 8))
    panels = [
        (orig_img, "Original Image"),
        (cipher_aes, "Encrypted (AES Std)"),
        (cipher_pure, "Encrypted (Track 1: Pure Metaheuristic)"),
        (cipher_ml, "Encrypted (Track 2: Pure ML)"),
        (cipher_hybrid, "Encrypted (Track 3: Hybrid EA)"),
        (dec_hybrid, "Decrypted (Track 3 Lossless)"),
    ]
    for ax, (im, ttl) in zip(axes.ravel(), panels):
        ax.imshow(im)
        ax.set_title(ttl)
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(out_dir / "image_encryption_comparison.png", dpi=150)
    plt.close(fig)

    # 4. Histogram comparison (R, G, B)
    fig, axes = plt.subplots(2, 3, figsize=(14, 7))
    colors_rgb = ("red", "green", "blue")
    names_rgb = ("Red", "Green", "Blue")
    for ch in range(3):
        axes[0, ch].hist(orig_img[:, :, ch].ravel(), bins=256, range=(0, 255), color=colors_rgb[ch], alpha=0.8)
        axes[0, ch].set_title(f"Original Histogram ({names_rgb[ch]})")
        axes[1, ch].hist(cipher_hybrid[:, :, ch].ravel(), bins=256, range=(0, 255), color=colors_rgb[ch], alpha=0.8)
        axes[1, ch].set_title(f"Encrypted Track 3 Hybrid AES-CBC ({names_rgb[ch]})")
    for ax in axes.ravel():
        ax.set_xlim(0, 255)
        ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(out_dir / "histogram_comparison.png", dpi=150)
    plt.close(fig)


def format_sbox_table(reports: List[SBoxReport]) -> str:
    header = (
        f"{'Configuration':<32} | {'Bij':<3} | {'Bal':<3} | {'NL':>3} | {'SAC':>7} | "
        f"{'BIC-NL':>6} | {'BIC-SAC':>7} | {'LAP':>7} | {'DAP':>8} | {'FP':>2}"
    )
    sep = "-" * len(header)
    lines = [header, sep]
    for r in reports:
        lines.append(
            f"{r.name:<32} | {str(r.bijective)[0]:<3} | {str(r.balanced)[0]:<3} | "
            f"{r.nl_min:>3} | {r.sac_mean:>7.4f} | {r.bic_nl:>6} | "
            f"{r.bic_sac:>7.4f} | {r.lap:>7.4f} | {r.dap:>8.6f} | {r.fixed_points:>2}"
        )
    return "\n".join(lines)


def main() -> None:
    out_dir = Path("outputs")
    out_dir.mkdir(parents=True, exist_ok=True)

    print("Warming up Numba JIT...")
    warmup_numba()

    print("\n[1/4] Running Track 1 — Pure Metaheuristik (MCGA-SA + UCB1)...")
    pure_res = optimize_sbox_pure_permutation(pop_size=8, sa_steps=12000, seed=42)
    print(f"  Completed in {pure_res.elapsed_seconds:.2f}s | Arm pulls: {pure_res.arm_counts}")

    print("\n[2/4] Running Track 2 — Pure Machine Learning (Gumbel-Sinkhorn Neural Policy)...")
    ml_res = optimize_sbox_pure_ml(epochs=200, batch_size=12, seed=42, log_interval=50)
    print(f"  Completed in {ml_res.elapsed_seconds:.2f}s on {ml_res.device_used.upper()}")

    print("\n[3/4] Running Track 3 — Hibrid Aljabar + Metaheuristik (GF(2^8) EA + CGWO-SA + UCB1)...")
    hybrid_res = optimize_sbox_hybrid_algebra(
        n_wolves=24, n_iters=220, sa_polish_steps=500, exclude_aes_poly=True, seed=42
    )
    print(
        f"  Completed in {hybrid_res.elapsed_seconds:.2f}s | "
        f"Poly=0x{hybrid_res.best_poly:03X} | c=0x{hybrid_res.best_c:02X}, d=0x{hybrid_res.best_d:02X}"
    )

    rep_aes = evaluate_sbox(AES_SBOX, "Referensi: AES Std (0x11B)")
    rep_pure = evaluate_sbox(pure_res.best_sbox, "Track 1: Pure Metaheuristik")
    rep_ml = evaluate_sbox(ml_res.best_sbox, "Track 2: Pure ML (Neural Policy)")
    rep_hybrid = evaluate_sbox(hybrid_res.best_sbox, "Track 3: Hibrid GF(2^8) EA")
    reports = [rep_aes, rep_pure, rep_ml, rep_hybrid]

    print("\n=== S-BOX CRYPTOGRAPHIC COMPARISON (1 REFERENCE + 3 TRACKS) ===")
    print(format_sbox_table(reports))

    print("\n[4/4] Running AES-128 CBC Image Encryption Analysis...")
    orig_img, img_name = load_benchmark_image(cache_dir="assets", size=(256, 256))
    img_aes, cipher_aes, _ = analyze_image_encryption(orig_img, AES_SBOX, "Referensi: AES Std (0x11B)", img_name)
    img_pure, cipher_pure, _ = analyze_image_encryption(orig_img, pure_res.best_sbox, "Track 1: Pure Metaheuristik", img_name)
    img_ml, cipher_ml, _ = analyze_image_encryption(orig_img, ml_res.best_sbox, "Track 2: Pure ML (Neural Policy)", img_name)
    img_hybrid, cipher_hybrid, dec_hybrid = analyze_image_encryption(
        orig_img, hybrid_res.best_sbox, "Track 3: Hibrid GF(2^8) EA", img_name
    )

    print("\n=== IMAGE ENCRYPTION COMPARISON (AES-128 CBC) ===")
    for ir in (img_aes, img_pure, img_ml, img_hybrid):
        print(
            f"{ir.sbox_name:<32} | Ent={ir.entropy_cipher:.5f} | "
            f"NPCR={ir.npcr_percent:.4f}% | UACI={ir.uaci_percent:.4f}% | "
            f"Chi2={ir.chi2_cipher:.2f} | MSE={ir.decrypt_mse:.1f}"
        )

    save_plots(
        out_dir,
        pure_res.history,
        ml_res.history,
        hybrid_res.history,
        reports,
        orig_img,
        cipher_aes,
        cipher_pure,
        cipher_ml,
        cipher_hybrid,
        dec_hybrid,
    )

    summary = {
        "image_name": img_name,
        "sbox_reports": [r.to_dict() for r in reports],
        "image_reports": [ir.to_dict() for ir in (img_aes, img_pure, img_ml, img_hybrid)],
        "track1_sbox": pure_res.best_sbox.tolist(),
        "track2_ml_sbox": ml_res.best_sbox.tolist(),
        "track2_ml_params": {
            "device": ml_res.device_used,
            "epochs": len(ml_res.history["epoch"]),
            "elapsed_seconds": ml_res.elapsed_seconds,
        },
        "track3_hybrid_sbox": hybrid_res.best_sbox.tolist(),
        "track3_params": {
            "poly_hex": f"0x{hybrid_res.best_poly:03X}",
            "mat_a": hybrid_res.best_mat_a.tolist(),
            "mat_b": hybrid_res.best_mat_b.tolist(),
            "c": int(hybrid_res.best_c),
            "d": int(hybrid_res.best_d),
        },
    }
    (out_dir / "experiment_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nSaved plots and summary to {out_dir.resolve()}")


if __name__ == "__main__":
    main()
