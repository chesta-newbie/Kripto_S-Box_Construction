"""Automated verification tests for S-box metrics, optimizers, AES-128, and image analysis."""

from __future__ import annotations

import numpy as np

from custom_aes import CustomAES128
from image_analysis import analyze_image_encryption
from sbox_hybrid_algebra import (
    generate_irreducible_polys_deg8,
    optimize_sbox_hybrid_algebra,
)
from sbox_metrics import AES_SBOX, build_inverse_sbox, evaluate_sbox
from sbox_pure_ml import optimize_sbox_pure_ml
from sbox_pure_perm import optimize_sbox_pure_permutation


def test_aes_sbox_reference_metrics() -> None:
    rep = evaluate_sbox(AES_SBOX, "AES")
    assert rep.bijective is True
    assert rep.balanced is True
    assert rep.nl_min == 112
    assert rep.bic_nl == 112
    assert abs(rep.lap - 0.0625) < 1e-9
    assert abs(rep.dap - 0.015625) < 1e-9
    assert 0.49 <= rep.sac_mean <= 0.51
    assert 0.49 <= rep.bic_sac <= 0.51


def test_irreducible_polynomials_count() -> None:
    all_polys = generate_irreducible_polys_deg8(exclude_aes=False)
    non_aes = generate_irreducible_polys_deg8(exclude_aes=True)
    assert len(all_polys) == 30
    assert 0x11B in all_polys
    assert len(non_aes) == 29
    assert 0x11B not in non_aes


def test_aes_fips197_appendix_b_vector() -> None:
    key = bytes.fromhex("2b7e151628aed2a6abf7158809cf4f3c")
    pt = bytes.fromhex("3243f6a8885a308d313198a2e0370734")
    expected_ct = bytes.fromhex("3925841d02dc09fbdc118597196a0b32")

    aes = CustomAES128(AES_SBOX)
    ct = aes.encrypt_block(pt, key)
    assert ct == expected_ct
    assert aes.decrypt_block(ct, key) == pt


def test_pure_permutation_optimizer_smoke() -> None:
    res = optimize_sbox_pure_permutation(pop_size=6, sa_steps=300, seed=7)
    rep = evaluate_sbox(res.best_sbox, "Pure-Smoke")
    assert rep.bijective is True
    assert rep.balanced is True
    inv = build_inverse_sbox(res.best_sbox)
    assert np.array_equal(inv[res.best_sbox], np.arange(256, dtype=np.uint8))


def test_pure_ml_optimizer_smoke() -> None:
    from pathlib import Path
    import sbox_pure_ml

    src = Path(sbox_pure_ml.__file__).read_text(encoding="utf-8")
    for forbidden in ("build_gf28_inv_table", "_poly_mul_mod_gf2", "generate_irreducible_polys_deg8"):
        assert forbidden not in src

    res = optimize_sbox_pure_ml(epochs=20, batch_size=4, seed=7, log_interval=0)
    rep = evaluate_sbox(res.best_sbox, "Pure-ML-Smoke")
    assert rep.bijective is True
    assert rep.balanced is True
    assert res.elapsed_seconds > 0.0
    assert res.device_used in ("cpu", "cuda")
    assert len(res.history["epoch"]) == 20
    assert len(res.history["loss"]) == 20
    assert len(res.history["best_nl"]) == 20
    inv = build_inverse_sbox(res.best_sbox)
    assert np.array_equal(inv[res.best_sbox], np.arange(256, dtype=np.uint8))


def test_hybrid_algebra_optimizer_hits_optimal_invariants() -> None:
    res = optimize_sbox_hybrid_algebra(
        n_wolves=8, n_iters=25, sa_polish_steps=50, exclude_aes_poly=True, seed=7
    )
    rep = evaluate_sbox(res.best_sbox, "Hybrid-Smoke")
    assert rep.bijective is True
    assert rep.balanced is True
    assert rep.nl_min == 112
    assert rep.bic_nl == 112
    assert abs(rep.lap - 0.0625) < 1e-9
    assert abs(rep.dap - 0.015625) < 1e-9
    assert abs(rep.sac_mean - 0.5) < 0.01
    inv = build_inverse_sbox(res.best_sbox)
    assert np.array_equal(inv[res.best_sbox], np.arange(256, dtype=np.uint8))


def test_custom_aes_cbc_and_ctr_image_roundtrip() -> None:
    res = optimize_sbox_hybrid_algebra(
        n_wolves=6, n_iters=15, sa_polish_steps=30, exclude_aes_poly=True, seed=11
    )
    rng = np.random.default_rng(123)
    img = rng.integers(0, 64, size=(64, 64, 3), dtype=np.uint8)
    rep, cipher_img, dec_img = analyze_image_encryption(img, res.best_sbox, "Hybrid", "Synthetic")
    assert rep.decrypt_mse == 0.0
    assert np.array_equal(dec_img, img)
    assert cipher_img.shape == img.shape
    assert rep.entropy_cipher > 7.9
    assert rep.npcr_percent > 98.5
    assert 31.0 < rep.uaci_percent < 36.0

    # Also verify CTR mode roundtrip with custom S-box
    aes = CustomAES128(res.best_sbox)
    key = bytes.fromhex("00112233445566778899aabbccddeeff")
    nonce = bytes.fromhex("f0f1f2f3f4f5f6f7f8f9fafbfcfdfeff")
    raw = img.tobytes()
    ct_ctr = aes.encrypt_ctr(raw, key, nonce)
    assert aes.decrypt_ctr(ct_ctr, key, nonce) == raw
