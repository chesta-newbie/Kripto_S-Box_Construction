"""Track 2: Hybrid GF(2^8) Extended Affine + Chaotic GWO-SA + UCB1 Bandit S-box optimizer."""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np
from numba import njit

from sbox_metrics import (
    PARITY_LUT,
    _eval_bic_numba,
    _eval_fixed_points_numba,
    _eval_sac_numba,
    evaluate_sbox,
)


def _poly_mul_mod_gf2(a: int, b: int, mod: int) -> int:
    """Multiply two polynomials in GF(2)[x] modulo `mod`."""
    res = 0
    deg_mask = 1 << (mod.bit_length() - 1)
    while b:
        if b & 1:
            res ^= a
        b >>= 1
        a <<= 1
        if a & deg_mask:
            a ^= mod
    return res


def _poly_mod_gf2(a: int, b: int) -> int:
    """Return remainder of a(x) divided by b(x) over GF(2)."""
    deg_b = b.bit_length() - 1
    while a.bit_length() - 1 >= deg_b and a != 0:
        shift = (a.bit_length() - 1) - deg_b
        a ^= b << shift
    return a


def generate_irreducible_polys_deg8(exclude_aes: bool = False) -> List[int]:
    """Generate all 30 irreducible polynomials of degree 8 over GF(2)."""
    polys: List[int] = []
    # Any degree-8 polynomial over GF(2) is 0x100..0x1FF; irreducible polys >= deg 2 must be odd.
    for p in range(0x101, 0x200, 2):
        # Must have even number of terms? Actually over GF(2), (x+1) | p iff popcount(p) is even,
        # so irreducible degree-8 polynomials must have odd popcount.
        if bin(p).count("1") % 2 == 0:
            continue
        is_irred = True
        # Check divisibility by all polynomials of degree 1..4 (range 2..31)
        for d in range(2, 32):
            if _poly_mod_gf2(p, d) == 0:
                is_irred = False
                break
        if is_irred:
            if exclude_aes and p == 0x11B:
                continue
            polys.append(p)
    return polys


def build_gf28_inv_table(poly: int) -> np.ndarray:
    """Compute multiplicative inverse table in GF(2^8) mod poly (0 -> 0)."""
    table = np.zeros(256, dtype=np.uint8)
    for x in range(1, 256):
        # x^254 == x^(-1) in GF(2^8)*
        res = 1
        base = x
        exp = 254
        while exp > 0:
            if exp & 1:
                res = _poly_mul_mod_gf2(res, base, poly)
            base = _poly_mul_mod_gf2(base, base, poly)
            exp >>= 1
        table[x] = res
    return table


@njit(cache=True)
def _build_ea_sbox_numba(
    inv_table: np.ndarray,
    mat_a: np.ndarray,
    mat_b: np.ndarray,
    c: int,
    d: int,
    parity_lut: np.ndarray,
) -> np.ndarray:
    """Build S(x) = A * inv(B * x ^ d) ^ c where A, B are 8x8 invertible binary matrices."""
    sbox = np.empty(256, dtype=np.uint8)
    for x in range(256):
        # y = B * x ^ d
        y = d
        for r in range(8):
            if parity_lut[mat_b[r] & x]:
                y ^= 1 << r
        inv_y = int(inv_table[y])
        # z = A * inv_y ^ c
        z = c
        for r in range(8):
            if parity_lut[mat_a[r] & inv_y]:
                z ^= 1 << r
        sbox[x] = z
    return sbox


@njit(cache=True)
def _eval_ea_objective_numba(
    sbox: np.ndarray,
    parity_lut: np.ndarray,
) -> Tuple[float, float, float, int, int]:
    """Evaluate SAC, BIC-SAC, and fixed-point objective for EA-GF(2^8) optimization."""
    _, sac_mean, sac_rms_dev, sac_max_dev = _eval_sac_numba(sbox)
    _, bic_sac, bic_sac_rms, bic_sac_max_dev, _ = _eval_bic_numba(sbox, parity_lut)
    fp, ofp = _eval_fixed_points_numba(sbox)

    cost = (
        120.0 * abs(sac_mean - 0.5)
        + 25.0 * sac_rms_dev
        + 15.0 * sac_max_dev
        + 120.0 * abs(bic_sac - 0.5)
        + 25.0 * bic_sac_rms
        + 10.0 * bic_sac_max_dev
        + 2.0 * float(fp + ofp)
    )
    return cost, sac_mean, bic_sac, fp, ofp


def _random_invertible_matrix(rng: np.random.Generator, n_ops: int = 32) -> np.ndarray:
    """Generate an 8x8 invertible binary matrix via random elementary row operations."""
    mat = np.array([1 << i for i in range(8)], dtype=np.uint8)
    for _ in range(n_ops):
        i, j = rng.choice(8, size=2, replace=False)
        if rng.random() < 0.75:
            mat[i] ^= mat[j]
        else:
            mat[i], mat[j] = mat[j], mat[i]
    return mat


def _mutate_matrix_row_op(mat: np.ndarray, rng: np.random.Generator, steps: int = 1) -> np.ndarray:
    """Apply `steps` elementary row operations on an 8x8 GF(2) matrix (preserves det=1)."""
    out = mat.copy()
    for _ in range(steps):
        i, j = rng.choice(8, size=2, replace=False)
        if rng.random() < 0.8:
            out[i] ^= out[j]
        else:
            out[i], out[j] = out[j], out[i]
    return out


@dataclass
class WolfState:
    poly_idx: int
    mat_a: np.ndarray
    mat_b: np.ndarray
    c: int
    d: int
    cost: float = float("inf")

    def clone(self) -> "WolfState":
        return WolfState(
            poly_idx=self.poly_idx,
            mat_a=self.mat_a.copy(),
            mat_b=self.mat_b.copy(),
            c=self.c,
            d=self.d,
            cost=self.cost,
        )


@dataclass
class HybridAlgebraResult:
    best_sbox: np.ndarray
    best_poly: int
    best_mat_a: np.ndarray
    best_mat_b: np.ndarray
    best_c: int
    best_d: int
    history: Dict[str, List[float]]
    arm_counts: List[int]
    elapsed_seconds: float


def optimize_sbox_hybrid_algebra(
    n_wolves: int = 24,
    n_iters: int = 220,
    sa_polish_steps: int = 450,
    exclude_aes_poly: bool = True,
    seed: int = 42,
) -> HybridAlgebraResult:
    """Optimize an 8x8 S-box over GF(2^8) Extended Affine space using CGWO-SA + UCB1."""
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)

    polys = generate_irreducible_polys_deg8(exclude_aes=exclude_aes_poly)
    inv_tables = np.stack([build_gf28_inv_table(p) for p in polys], axis=0)
    n_polys = len(polys)

    # Warmup JIT
    id_mat = np.array([1 << i for i in range(8)], dtype=np.uint8)
    _warm = _build_ea_sbox_numba(inv_tables[0], id_mat, id_mat, 0x63, 0, PARITY_LUT)
    _eval_ea_objective_numba(_warm, PARITY_LUT)

    def eval_wolf(w: WolfState) -> float:
        sb = _build_ea_sbox_numba(inv_tables[w.poly_idx], w.mat_a, w.mat_b, w.c, w.d, PARITY_LUT)
        cost, _, _, _, _ = _eval_ea_objective_numba(sb, PARITY_LUT)
        return float(cost)

    # Chaotic tent map sequence for GWO decay & wolf seeding
    tent_x = 0.3719
    def next_tent() -> float:
        nonlocal tent_x
        tent_x = 1.999 * tent_x if tent_x < 0.5 else 1.999 * (1.0 - tent_x)
        return tent_x

    pack: List[WolfState] = []
    for i in range(n_wolves):
        t_val = next_tent()
        p_idx = int(t_val * n_polys) % n_polys
        w = WolfState(
            poly_idx=p_idx,
            mat_a=_random_invertible_matrix(rng, n_ops=24 + (i % 16)),
            mat_b=_random_invertible_matrix(rng, n_ops=24 + ((i * 3) % 16)),
            c=int(rng.integers(0, 256)),
            d=int(rng.integers(0, 256)),
        )
        w.cost = eval_wolf(w)
        pack.append(w)

    pack.sort(key=lambda w: w.cost)
    alpha, beta, delta = pack[0].clone(), pack[1].clone(), pack[2].clone()

    # UCB1 Multi-Armed Bandit with 6 algebraic perturbation operators
    n_arms = 6
    arm_counts = [1] * n_arms
    arm_rewards = [0.0] * n_arms

    history: Dict[str, List[float]] = {
        "iter": [],
        "best_cost": [],
        "sac_mean": [],
        "bic_sac": [],
    }

    for it in range(1, n_iters + 1):
        # Chaotic GWO exploration factor a in [2 -> 0]
        a = 2.0 * (1.0 - it / n_iters) * (0.85 + 0.3 * next_tent())
        step_scale = 1 if a < 0.7 else (2 if a < 1.4 else 3)

        for i in range(n_wolves):
            # Choose leader (alpha, beta, or delta)
            r_leader = rng.random()
            leader = alpha if r_leader < 0.55 else (beta if r_leader < 0.85 else delta)

            # Move toward leader using discrete elementary row ops + UCB1-selected operator
            total_pulls = sum(arm_counts)
            ucb_scores = [
                (arm_rewards[k] / arm_counts[k]) + 0.25 * math.sqrt(2.0 * math.log(total_pulls) / arm_counts[k])
                for k in range(n_arms)
            ]
            arm = int(np.argmax(ucb_scores))

            cand = leader.clone() if rng.random() < 0.75 else pack[i].clone()
            if arm == 0:
                cand.mat_a = _mutate_matrix_row_op(cand.mat_a, rng, steps=step_scale)
            elif arm == 1:
                cand.mat_b = _mutate_matrix_row_op(cand.mat_b, rng, steps=step_scale)
            elif arm == 2:
                # Bit flip in affine vectors c or d
                if rng.random() < 0.5:
                    cand.c ^= 1 << int(rng.integers(0, 8))
                else:
                    cand.d ^= 1 << int(rng.integers(0, 8))
            elif arm == 3:
                # Randomize c or d + single row op
                if rng.random() < 0.5:
                    cand.c = int(rng.integers(0, 256))
                else:
                    cand.d = int(rng.integers(0, 256))
                cand.mat_a = _mutate_matrix_row_op(cand.mat_a, rng, steps=1)
            elif arm == 4:
                # Switch irreducible polynomial
                cand.poly_idx = int(rng.integers(0, n_polys))
            else:
                # Joint A + B + vector perturbation
                cand.mat_a = _mutate_matrix_row_op(cand.mat_a, rng, steps=1)
                cand.mat_b = _mutate_matrix_row_op(cand.mat_b, rng, steps=1)
                cand.c ^= 1 << int(rng.integers(0, 8))

            cand.cost = eval_wolf(cand)
            reward = max(0.0, pack[i].cost - cand.cost)
            arm_counts[arm] += 1
            arm_rewards[arm] += reward

            if cand.cost < pack[i].cost:
                pack[i] = cand

        # Simulated Annealing local polish on alpha every 10 iterations
        if it % 10 == 0 or it == n_iters:
            curr = alpha.clone()
            temp = 0.08
            local_steps = sa_polish_steps if it == n_iters else max(30, sa_polish_steps // 10)
            cool = (0.0005 / temp) ** (1.0 / local_steps)
            for _ in range(local_steps):
                cand = curr.clone()
                op = int(rng.integers(0, 4))
                if op == 0:
                    cand.mat_a = _mutate_matrix_row_op(cand.mat_a, rng, steps=1)
                elif op == 1:
                    cand.mat_b = _mutate_matrix_row_op(cand.mat_b, rng, steps=1)
                elif op == 2:
                    cand.c ^= 1 << int(rng.integers(0, 8))
                else:
                    cand.d ^= 1 << int(rng.integers(0, 8))
                cand.cost = eval_wolf(cand)
                diff = cand.cost - curr.cost
                if diff < 0.0 or rng.random() < math.exp(-diff / max(temp, 1e-8)):
                    curr = cand
                    if curr.cost < alpha.cost:
                        alpha = curr.clone()
                temp *= cool

        pack.sort(key=lambda w: w.cost)
        if pack[0].cost < alpha.cost:
            alpha = pack[0].clone()
        if pack[1].cost < beta.cost:
            beta = pack[1].clone()
        if pack[2].cost < delta.cost:
            delta = pack[2].clone()

        if it % max(1, n_iters // 25) == 0 or it == n_iters:
            sb = _build_ea_sbox_numba(
                inv_tables[alpha.poly_idx], alpha.mat_a, alpha.mat_b, alpha.c, alpha.d, PARITY_LUT
            )
            _, sac_m, bic_s, _, _ = _eval_ea_objective_numba(sb, PARITY_LUT)
            history["iter"].append(float(it))
            history["best_cost"].append(alpha.cost)
            history["sac_mean"].append(float(sac_m))
            history["bic_sac"].append(float(bic_s))

    best_sbox = _build_ea_sbox_numba(
        inv_tables[alpha.poly_idx], alpha.mat_a, alpha.mat_b, alpha.c, alpha.d, PARITY_LUT
    )
    # Sanity check invariants
    rep = evaluate_sbox(best_sbox, "Hybrid-EA")
    assert rep.bijective and rep.balanced, "Hybrid EA S-box failed bijective/balance invariant!"

    return HybridAlgebraResult(
        best_sbox=best_sbox,
        best_poly=polys[alpha.poly_idx],
        best_mat_a=alpha.mat_a,
        best_mat_b=alpha.mat_b,
        best_c=alpha.c,
        best_d=alpha.d,
        history=history,
        arm_counts=arm_counts,
        elapsed_seconds=time.perf_counter() - t0,
    )
