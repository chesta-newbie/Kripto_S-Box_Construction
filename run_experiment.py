"""Unified Dual-Track experiment runner: S-box optimization, AES-CBC encryption, and comparison plots."""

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
from sbox_pure_perm import optimize_sbox_pure_permutation


def save_plots(
    out_dir: Path,
    pure_hist: Dict[str, List[float]],
    hybrid_hist: Dict[str, List[float]],
    orig_img: np.ndarray,
    cipher_hybrid: np.ndarray,
    dec_hybrid: np.ndarray,
    cipher_aes: np.ndarray,
) -> None:
    """Save convergence, visual encryption, and histogram comparison plots."""
    # 1. Optimization convergence
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    axes[0].plot(pure_hist["step"], pure_hist["best_nl"], marker="o", markersize=3, label="Best NL (Pure Perm)")
    axes[0].axhline(112, color="r", linestyle="--", label="Target / AES NL (112)")
    axes[0].set_title("Track 1: Pure Permutation (MCGA-SA + UCB1)")
    axes[0].set_xlabel("Iteration")
    axes[0].set_ylabel("Nonlinearity (NL)")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    axes[1].plot(hybrid_hist["iter"], hybrid_hist["sac_mean"], marker="o", markersize=3, label="SAC Mean")
    axes[1].plot(hybrid_hist["iter"], hybrid_hist["bic_sac"], marker="s", markersize=3, label="BIC-SAC Mean")
    axes[1].axhline(0.5, color="r", linestyle="--", label="Ideal (0.500)")
    axes[1].set_title("Track 2: GF(2^8) EA + CGWO-SA + UCB1 (NL=112 Guaranteed)")
    axes[1].set_xlabel("Generation")
    axes[1].set_ylabel("Avalanche Value")
    axes[1].legend()
    axes[1].grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_dir / "convergence_plots.png", dpi=150)
    plt.close(fig)

    # 2. Image encryption visual comparison
    fig, axes = plt.subplots(1, 4, figsize=(15, 4))
    axes[0].imshow(orig_img)
    axes[0].set_title("Original Image")
    axes[1].imshow(cipher_aes)
    axes[1].set_title("Encrypted (AES Std)")
    axes[2].imshow(cipher_hybrid)
    axes[2].set_title("Encrypted (Hybrid S-Box)")
    axes[3].imshow(dec_hybrid)
    axes[3].set_title("Decrypted (Lossless)")
    for ax in axes:
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(out_dir / "image_encryption_comparison.png", dpi=150)
    plt.close(fig)

    # 3. Histogram comparison (R, G, B)
    fig, axes = plt.subplots(2, 3, figsize=(14, 7))
    colors = ("red", "green", "blue")
    names = ("Red", "Green", "Blue")
    for ch in range(3):
        axes[0, ch].hist(orig_img[:, :, ch].ravel(), bins=256, range=(0, 255), color=colors[ch], alpha=0.8)
        axes[0, ch].set_title(f"Original Histogram ({names[ch]})")
        axes[1, ch].hist(cipher_hybrid[:, :, ch].ravel(), bins=256, range=(0, 255), color=colors[ch], alpha=0.8)
        axes[1, ch].set_title(f"Encrypted Hybrid AES-CBC ({names[ch]})")
    for ax in axes.ravel():
        ax.set_xlim(0, 255)
        ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(out_dir / "histogram_comparison.png", dpi=150)
    plt.close(fig)


def format_sbox_table(reports: List[SBoxReport]) -> str:
    header = (
        f"{'Method':<26} | {'Bij':<3} | {'Bal':<3} | {'NL':>3} | {'SAC':>7} | "
        f"{'BIC-NL':>6} | {'BIC-SAC':>7} | {'LAP':>7} | {'DAP':>8} | {'FP':>2}"
    )
    sep = "-" * len(header)
    lines = [header, sep]
    for r in reports:
        lines.append(
            f"{r.name:<26} | {str(r.bijective)[0]:<3} | {str(r.balanced)[0]:<3} | "
            f"{r.nl_min:>3} | {r.sac_mean:>7.4f} | {r.bic_nl:>6} | "
            f"{r.bic_sac:>7.4f} | {r.lap:>7.4f} | {r.dap:>8.6f} | {r.fixed_points:>2}"
        )
    return "\n".join(lines)


def main() -> None:
    out_dir = Path("outputs")
    out_dir.mkdir(parents=True, exist_ok=True)

    print("Warming up Numba JIT...")
    warmup_numba()

    print("\n[1/3] Running Track 1: Pure Permutation (MCGA-SA + UCB1)...")
    pure_res = optimize_sbox_pure_permutation(pop_size=8, sa_steps=12000, seed=42)
    print(f"  Completed in {pure_res.elapsed_seconds:.2f}s | Arm pulls: {pure_res.arm_counts}")

    print("\n[2/3] Running Track 2: Hybrid GF(2^8) EA + Chaotic GWO-SA + UCB1...")
    hybrid_res = optimize_sbox_hybrid_algebra(
        n_wolves=24, n_iters=220, sa_polish_steps=500, exclude_aes_poly=True, seed=42
    )
    print(
        f"  Completed in {hybrid_res.elapsed_seconds:.2f}s | "
        f"Poly=0x{hybrid_res.best_poly:03X} | c=0x{hybrid_res.best_c:02X}, d=0x{hybrid_res.best_d:02X}"
    )

    rep_aes = evaluate_sbox(AES_SBOX, "AES Standard (0x11B)")
    rep_pure = evaluate_sbox(pure_res.best_sbox, "Track 1: Pure Perm (MCGA-SA)")
    rep_hybrid = evaluate_sbox(hybrid_res.best_sbox, "Track 2: Hybrid GF(2^8) EA")

    print("\n=== S-BOX CRYPTOGRAPHIC COMPARISON ===")
    print(format_sbox_table([rep_aes, rep_pure, rep_hybrid]))

    print("\n[3/3] Running AES-128 CBC Image Encryption Analysis...")
    orig_img, img_name = load_benchmark_image(cache_dir="assets", size=(256, 256))
    img_aes, cipher_aes, _ = analyze_image_encryption(orig_img, AES_SBOX, "AES Standard", img_name)
    img_pure, _, _ = analyze_image_encryption(orig_img, pure_res.best_sbox, "Track 1: Pure Perm", img_name)
    img_hybrid, cipher_hybrid, dec_hybrid = analyze_image_encryption(
        orig_img, hybrid_res.best_sbox, "Track 2: Hybrid GF(2^8) EA", img_name
    )

    print("\n=== IMAGE ENCRYPTION COMPARISON (AES-128 CBC) ===")
    for ir in (img_aes, img_pure, img_hybrid):
        print(
            f"{ir.sbox_name:<26} | Ent={ir.entropy_cipher:.5f} | "
            f"NPCR={ir.npcr_percent:.4f}% | UACI={ir.uaci_percent:.4f}% | "
            f"Chi2={ir.chi2_cipher:.2f} | MSE={ir.decrypt_mse:.1f}"
        )

    save_plots(
        out_dir,
        pure_res.history,
        hybrid_res.history,
        orig_img,
        cipher_hybrid,
        dec_hybrid,
        cipher_aes,
    )

    summary = {
        "image_name": img_name,
        "sbox_reports": [rep_aes.to_dict(), rep_pure.to_dict(), rep_hybrid.to_dict()],
        "image_reports": [img_aes.to_dict(), img_pure.to_dict(), img_hybrid.to_dict()],
        "track1_sbox": pure_res.best_sbox.tolist(),
        "track2_sbox": hybrid_res.best_sbox.tolist(),
        "track2_params": {
            "poly_hex": f"0x{hybrid_res.best_poly:03X}",
            "mat_a": hybrid_res.best_mat_a.tolist(),
            "mat_b": hybrid_res.best_mat_b.tolist(),
            "c": int(hybrid_res.best_c),
            "d": int(hybrid_res.best_d),
        },
    }
    (out_dir / "experiment_summary.json").write_text(json.dumps(summary, indent=2))
    print(f"\nSaved plots and summary to {out_dir.resolve()}")


if __name__ == "__main__":
    main()
