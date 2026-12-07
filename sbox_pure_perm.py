"""Track 1: Pure permutation S-box construction via MCGA-SA + UCB1 Bandit."""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np
from numba import njit

from sbox_metrics import (
    PARITY_LUT,
    _eval_max_ddt_numba,
    _eval_sac_numba,
    _eval_walsh_stats_numba,
    evaluate_sbox,
)


@njit(cache=True)
def _pure_perm_cost_numba(
    sbox: np.ndarray,
    parity_lut: np.ndarray,
    whs_ref: int = 20,
) -> Tuple[float, int, int, float]:
    """Evaluate WHS cost, max_walsh, max_ddt, and mean SAC for pure permutation search."""
    max_w, whs = _eval_walsh_stats_numba(sbox, parity_lut, whs_ref)
    _, sac_mean, sac_rms, _ = _eval_sac_numba(sbox)
    max_ddt = _eval_max_ddt_numba(sbox)

    # Normalized WHS + strong penalty on max |W| (directly drives NL up) and DDT peak
    cost = (
        (whs / 5e6)
        + 1.25 * float(max_w)
        + 0.45 * float(max_ddt)
        + 35.0 * abs(sac_mean - 0.5)
        + 10.0 * sac_rms
    )
    return cost, max_w, max_ddt, sac_mean


def chaotic_permutation(seed_val: float, r: float = 3.999) -> np.ndarray:
    """Generate a bijective permutation 0..255 from a Logistic chaotic sequence."""
    x = seed_val
    seq = np.empty(256, dtype=np.float64)
    # Burn-in iterations
    for _ in range(50):
        x = r * x * (1.0 - x)
    for i in range(256):
        x = r * x * (1.0 - x)
        seq[i] = x
    return np.argsort(seq).astype(np.uint8)


def cycle_crossover(p1: np.ndarray, p2: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Permutation-preserving Cycle Crossover (CX)."""
    child = np.full(256, -1, dtype=np.int32)
    pos_in_p1 = np.empty(256, dtype=np.int32)
    pos_in_p1[p1] = np.arange(256, dtype=np.int32)

    idx = int(rng.integers(0, 256))
    while child[idx] == -1:
        child[idx] = int(p1[idx])
        idx = int(pos_in_p1[p2[idx]])

    mask = child == -1
    child[mask] = p2[mask]
    return child.astype(np.uint8)


def _apply_perm_operator(
    perm: np.ndarray,
    elite: np.ndarray,
    arm: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Apply a permutation-preserving perturbation operator selected by UCB1."""
    cand = perm.copy()
    if arm == 0:
        # 2-swap
        i, j = rng.choice(256, size=2, replace=False)
        cand[i], cand[j] = cand[j], cand[i]
    elif arm == 1:
        # 3-cycle swap
        i, j, k = rng.choice(256, size=3, replace=False)
        cand[i], cand[j], cand[k] = cand[j], cand[k], cand[i]
    elif arm == 2:
        # Double 2-swap (two disjoint pairs)
        idx = rng.choice(256, size=4, replace=False)
        cand[idx[0]], cand[idx[1]] = cand[idx[1]], cand[idx[0]]
        cand[idx[2]], cand[idx[3]] = cand[idx[3]], cand[idx[2]]
    else:
        # Short segment reversal (length 3..6)
        length = int(rng.integers(3, 7))
        start = int(rng.integers(0, 256 - length))
        cand[start : start + length] = cand[start : start + length][::-1]
    return cand


@dataclass
class PurePermResult:
    best_sbox: np.ndarray
    history: Dict[str, List[float]]
    arm_counts: List[int]
    elapsed_seconds: float


def optimize_sbox_pure_permutation(
    pop_size: int = 8,
    sa_steps: int = 12000,
    seed: int = 42,
    whs_ref: int = 16,
) -> PurePermResult:
    """Optimize an 8x8 S-box purely in permutation space using MCGA-SA + UCB1."""
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)

    # Warm up JIT
    dummy = np.arange(256, dtype=np.uint8)
    _pure_perm_cost_numba(dummy, PARITY_LUT, whs_ref)

    # Chaotic population initialization
    population = [
        chaotic_permutation(0.11 + 0.063 * i + float(rng.uniform(0.0, 0.01)))
        for i in range(pop_size)
    ]
    costs = np.empty(pop_size, dtype=np.float64)
    nls = np.empty(pop_size, dtype=np.int32)
    ddts = np.empty(pop_size, dtype=np.int32)

    for i, ind in enumerate(population):
        c, mw, md, _ = _pure_perm_cost_numba(ind, PARITY_LUT, whs_ref)
        costs[i] = c
        nls[i] = 128 - (mw >> 1)
        ddts[i] = md

    best_idx = int(np.argmin(costs))
    best_sbox = population[best_idx].copy()
    best_cost = float(costs[best_idx])
    best_nl = int(nls[best_idx])
    best_ddt = int(ddts[best_idx])

    # Track highest NL individual too (in case best NL has slightly higher WHS)
    best_nl_sbox = best_sbox.copy()
    best_nl_val = best_nl
    best_nl_ddt = best_ddt

    # UCB1 Multi-Armed Bandit state (4 operators)
    n_arms = 4
    arm_counts = [1] * n_arms
    arm_rewards = [0.0] * n_arms

    # Simulated annealing schedule over the population + local refinement
    temp = 0.85
    cooling = (0.002 / temp) ** (1.0 / max(1, sa_steps))

    history: Dict[str, List[float]] = {
        "step": [],
        "best_cost": [],
        "best_nl": [],
        "best_ddt": [],
    }

    total_steps_log = max(1, sa_steps // 25)
    for step in range(1, sa_steps + 1):
        # Select individual from population (weighted toward top performers)
        if rng.random() < 0.65:
            idx = int(np.argmin(costs))
        else:
            idx = int(rng.integers(0, pop_size))
        curr = population[idx]
        curr_cost = float(costs[idx])

        # UCB1 arm selection
        total_pulls = sum(arm_counts)
        ucb_scores = [
            (arm_rewards[a] / arm_counts[a]) + 0.35 * math.sqrt(2.0 * math.log(total_pulls) / arm_counts[a])
            for a in range(n_arms)
        ]
        arm = int(np.argmax(ucb_scores))

        cand = _apply_perm_operator(curr, best_sbox, arm, rng)
        cand_cost, cand_mw, cand_md, _ = _pure_perm_cost_numba(cand, PARITY_LUT, whs_ref)
        cand_nl = 128 - (cand_mw >> 1)

        delta = cand_cost - curr_cost
        accepted = delta < 0.0 or rng.random() < math.exp(-delta / max(temp, 1e-8))
        reward = max(0.0, curr_cost - cand_cost)

        arm_counts[arm] += 1
        arm_rewards[arm] += reward

        if accepted:
            population[idx] = cand
            costs[idx] = cand_cost
            nls[idx] = cand_nl
            ddts[idx] = cand_md

            if cand_cost < best_cost:
                best_cost = cand_cost
                best_sbox = cand.copy()
                best_nl = cand_nl
                best_ddt = cand_md

            if (cand_nl > best_nl_val) or (cand_nl == best_nl_val and cand_md < best_nl_ddt):
                best_nl_val = cand_nl
                best_nl_ddt = cand_md
                best_nl_sbox = cand.copy()

        # Reheating if stalled
        if step % (sa_steps // 3) == 0:
            temp = max(temp, 0.15)
            # Replace worst member with mutated best_nl_sbox for diversity
            worst_idx = int(np.argmax(costs))
            mut = best_nl_sbox.copy()
            for _ in range(3):
                a, b = rng.choice(256, size=2, replace=False)
                mut[a], mut[b] = mut[b], mut[a]
            mc, mmw, mmd, _ = _pure_perm_cost_numba(mut, PARITY_LUT, whs_ref)
            population[worst_idx] = mut
            costs[worst_idx] = mc
            nls[worst_idx] = 128 - (mmw >> 1)
            ddts[worst_idx] = mmd
        else:
            temp *= cooling

        if step % total_steps_log == 0 or step == sa_steps:
            history["step"].append(float(step))
            history["best_cost"].append(best_cost)
            history["best_nl"].append(float(best_nl_val))
            history["best_ddt"].append(float(best_nl_ddt))

    # Pick final best prioritizing NL then DDT/cost
    final_report_cost = evaluate_sbox(best_sbox, "cost")
    final_report_nl = evaluate_sbox(best_nl_sbox, "nl")
    chosen = best_nl_sbox if (final_report_nl.nl_min >= final_report_cost.nl_min) else best_sbox

    return PurePermResult(
        best_sbox=chosen,
        history=history,
        arm_counts=arm_counts,
        elapsed_seconds=time.perf_counter() - t0,
    )
