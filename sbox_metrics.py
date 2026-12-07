"""Cryptographic evaluation engine for 8x8 S-boxes using Numba-accelerated FWHT and DDT."""

from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Dict, Tuple

import numpy as np
from numba import njit


# Standard Rijndael / AES S-box (NIST FIPS 197)
AES_SBOX = np.array([
    0x63, 0x7C, 0x77, 0x7B, 0xF2, 0x6B, 0x6F, 0xC5, 0x30, 0x01, 0x67, 0x2B, 0xFE, 0xD7, 0xAB, 0x76,
    0xCA, 0x82, 0xC9, 0x7D, 0xFA, 0x59, 0x47, 0xF0, 0xAD, 0xD4, 0xA2, 0xAF, 0x9C, 0xA4, 0x72, 0xC0,
    0xB7, 0xFD, 0x93, 0x26, 0x36, 0x3F, 0xF7, 0xCC, 0x34, 0xA5, 0xE5, 0xF1, 0x71, 0xD8, 0x31, 0x15,
    0x04, 0xC7, 0x23, 0xC3, 0x18, 0x96, 0x05, 0x9A, 0x07, 0x12, 0x80, 0xE2, 0xEB, 0x27, 0xB2, 0x75,
    0x09, 0x83, 0x2C, 0x1A, 0x1B, 0x6E, 0x5A, 0xA0, 0x52, 0x3B, 0xD6, 0xB3, 0x29, 0xE3, 0x2F, 0x84,
    0x53, 0xD1, 0x00, 0xED, 0x20, 0xFC, 0xB1, 0x5B, 0x6A, 0xCB, 0xBE, 0x39, 0x4A, 0x4C, 0x58, 0xCF,
    0xD0, 0xEF, 0xAA, 0xFB, 0x43, 0x4D, 0x33, 0x85, 0x45, 0xF9, 0x02, 0x7F, 0x50, 0x3C, 0x9F, 0xA8,
    0x51, 0xA3, 0x40, 0x8F, 0x92, 0x9D, 0x38, 0xF5, 0xBC, 0xB6, 0xDA, 0x21, 0x10, 0xFF, 0xF3, 0xD2,
    0xCD, 0x0C, 0x13, 0xEC, 0x5F, 0x97, 0x44, 0x17, 0xC4, 0xA7, 0x7E, 0x3D, 0x64, 0x5D, 0x19, 0x73,
    0x60, 0x81, 0x4F, 0xDC, 0x22, 0x2A, 0x90, 0x88, 0x46, 0xEE, 0xB8, 0x14, 0xDE, 0x5E, 0x0B, 0xDB,
    0xE0, 0x32, 0x3A, 0x0A, 0x49, 0x06, 0x24, 0x5C, 0xC2, 0xD3, 0xAC, 0x62, 0x91, 0x95, 0xE4, 0x79,
    0xE7, 0xC8, 0x37, 0x6D, 0x8D, 0xD5, 0x4E, 0xA9, 0x6C, 0x56, 0xF4, 0xEA, 0x65, 0x7A, 0xAE, 0x08,
    0xBA, 0x78, 0x25, 0x2E, 0x1C, 0xA6, 0xB4, 0xC6, 0xE8, 0xDD, 0x74, 0x1F, 0x4B, 0xBD, 0x8B, 0x8A,
    0x70, 0x3E, 0xB5, 0x66, 0x48, 0x03, 0xF6, 0x0E, 0x61, 0x35, 0x57, 0xB9, 0x86, 0xC1, 0x1D, 0x9E,
    0xE1, 0xF8, 0x98, 0x11, 0x69, 0xD9, 0x8E, 0x94, 0x9B, 0x1E, 0x87, 0xE9, 0xCE, 0x55, 0x28, 0xDF,
    0x8C, 0xA1, 0x89, 0x0D, 0xBF, 0xE6, 0x42, 0x68, 0x41, 0x99, 0x2D, 0x0F, 0xB0, 0x54, 0xBB, 0x16,
], dtype=np.uint8)


def build_parity_table() -> np.ndarray:
    """Return 256-entry lookup table where parity[x] = popcount(x) & 1."""
    table = np.zeros(256, dtype=np.int32)
    for i in range(256):
        table[i] = bin(i).count("1") & 1
    return table


PARITY_LUT = build_parity_table()


@njit(cache=True)
def fwht_256_inplace(arr: np.ndarray) -> None:
    """In-place Fast Walsh-Hadamard Transform for length-256 int32 array."""
    step = 1
    while step < 256:
        stride = step << 1
        for i in range(0, 256, stride):
            for j in range(step):
                a = arr[i + j]
                b = arr[i + j + step]
                arr[i + j] = a + b
                arr[i + j + step] = a - b
        step = stride


@njit(cache=True)
def _eval_walsh_stats_numba(
    sbox: np.ndarray,
    parity_lut: np.ndarray,
    whs_ref: int = 24,
) -> Tuple[int, float]:
    """Compute max |W| across all 255 linear combinations and Clark's WHS cost (R=3)."""
    max_abs_w = 0
    whs_cost = 0.0
    buf = np.empty(256, dtype=np.int32)

    for v in range(1, 256):
        for x in range(256):
            bit = parity_lut[sbox[x] & v]
            buf[x] = 1 - (bit << 1)
        fwht_256_inplace(buf)
        for u in range(256):
            aw = abs(buf[u])
            if aw > max_abs_w:
                max_abs_w = aw
            diff = abs(aw - whs_ref)
            whs_cost += float(diff) * float(diff) * float(diff)

    return max_abs_w, whs_cost


@njit(cache=True)
def _eval_nl_all_components(
    sbox: np.ndarray,
    parity_lut: np.ndarray,
) -> Tuple[int, int, np.ndarray]:
    """Return (min_nl, max_abs_w, component_nls[8])."""
    max_abs_w = 0
    comp_nls = np.empty(8, dtype=np.int32)
    buf = np.empty(256, dtype=np.int32)

    for v in range(1, 256):
        for x in range(256):
            bit = parity_lut[sbox[x] & v]
            buf[x] = 1 - (bit << 1)
        fwht_256_inplace(buf)
        local_max = 0
        for u in range(256):
            aw = abs(buf[u])
            if aw > local_max:
                local_max = aw
        if local_max > max_abs_w:
            max_abs_w = local_max
        # Record single-bit component nonlinearity (powers of two)
        if (v & (v - 1)) == 0:
            bit_idx = 0
            tmp = v
            while tmp > 1:
                tmp >>= 1
                bit_idx += 1
            comp_nls[bit_idx] = 128 - (local_max >> 1)

    min_nl = 128 - (max_abs_w >> 1)
    return min_nl, max_abs_w, comp_nls


@njit(cache=True)
def _eval_sac_numba(sbox: np.ndarray) -> Tuple[np.ndarray, float, float, float]:
    """Compute 8x8 SAC matrix, mean SAC, RMS deviation from 0.5, and max deviation."""
    sac_matrix = np.zeros((8, 8), dtype=np.float64)
    for i in range(8):
        dx = 1 << i
        counts = np.zeros(8, dtype=np.int32)
        for x in range(256):
            diff = sbox[x] ^ sbox[x ^ dx]
            for j in range(8):
                counts[j] += (diff >> j) & 1
        for j in range(8):
            sac_matrix[i, j] = counts[j] / 256.0

    total = 0.0
    sq_err = 0.0
    max_dev = 0.0
    for i in range(8):
        for j in range(8):
            val = sac_matrix[i, j]
            total += val
            dev = abs(val - 0.5)
            sq_err += dev * dev
            if dev > max_dev:
                max_dev = dev

    mean_sac = total / 64.0
    rms_dev = np.sqrt(sq_err / 64.0)
    return sac_matrix, mean_sac, rms_dev, max_dev


@njit(cache=True)
def _eval_bic_numba(
    sbox: np.ndarray,
    parity_lut: np.ndarray,
) -> Tuple[int, float, float, float, float]:
    """Evaluate BIC-NL and BIC-SAC across all 28 output-bit pairs (j < k)."""
    bic_nl_min = 128
    bic_sac_sum = 0.0
    bic_sac_sq_err = 0.0
    bic_sac_max_dev = 0.0
    bic_sac_min = 1.0
    bic_sac_max = 0.0

    buf = np.empty(256, dtype=np.int32)
    pair_count = 0

    for j in range(8):
        for k in range(j + 1, 8):
            mask = (1 << j) | (1 << k)
            # 1) Nonlinearity of f_j ^ f_k
            for x in range(256):
                bit = parity_lut[sbox[x] & mask]
                buf[x] = 1 - (bit << 1)
            fwht_256_inplace(buf)
            local_max = 0
            for u in range(256):
                aw = abs(buf[u])
                if aw > local_max:
                    local_max = aw
            nl_jk = 128 - (local_max >> 1)
            if nl_jk < bic_nl_min:
                bic_nl_min = nl_jk

            # 2) SAC of f_j ^ f_k across all 8 input bit flips
            pair_sac_sum = 0.0
            for i in range(8):
                dx = 1 << i
                flips = 0
                for x in range(256):
                    b1 = parity_lut[sbox[x] & mask]
                    b2 = parity_lut[sbox[x ^ dx] & mask]
                    flips += b1 ^ b2
                pair_sac_sum += flips / 256.0
            pair_sac = pair_sac_sum / 8.0

            bic_sac_sum += pair_sac
            dev = abs(pair_sac - 0.5)
            bic_sac_sq_err += dev * dev
            if dev > bic_sac_max_dev:
                bic_sac_max_dev = dev
            if pair_sac < bic_sac_min:
                bic_sac_min = pair_sac
            if pair_sac > bic_sac_max:
                bic_sac_max = pair_sac
            pair_count += 1

    bic_sac_mean = bic_sac_sum / pair_count
    bic_sac_rms_dev = np.sqrt(bic_sac_sq_err / pair_count)
    return bic_nl_min, bic_sac_mean, bic_sac_rms_dev, bic_sac_max_dev, bic_sac_min


@njit(cache=True)
def _eval_max_ddt_numba(sbox: np.ndarray) -> int:
    """Compute max entry in Difference Distribution Table for dx != 0."""
    max_ddt = 0
    counts = np.zeros(256, dtype=np.int32)
    for dx in range(1, 256):
        counts[:] = 0
        for x in range(256):
            dy = sbox[x] ^ sbox[x ^ dx]
            counts[dy] += 1
        for dy in range(256):
            if counts[dy] > max_ddt:
                max_ddt = counts[dy]
    return max_ddt


@njit(cache=True)
def _eval_fixed_points_numba(sbox: np.ndarray) -> Tuple[int, int]:
    """Count fixed points S(x) == x and opposite fixed points S(x) == ~x."""
    fp = 0
    ofp = 0
    for x in range(256):
        v = sbox[x]
        if v == x:
            fp += 1
        if v == (x ^ 255):
            ofp += 1
    return fp, ofp


@dataclass
class SBoxReport:
    """Full cryptographic evaluation report for an 8x8 S-box."""
    name: str
    bijective: bool
    balanced: bool
    nl_min: int
    nl_avg: float
    sac_mean: float
    sac_rms_dev: float
    sac_max_dev: float
    bic_nl: int
    bic_sac: float
    bic_sac_rms_dev: float
    bic_sac_max_dev: float
    lap: float
    dap: float
    max_walsh: int
    max_ddt: int
    fixed_points: int
    opposite_fixed_points: int

    def to_dict(self) -> Dict[str, object]:
        return asdict(self)


def check_bijective(sbox: np.ndarray) -> bool:
    """Check whether sbox contains each integer 0..255 exactly once."""
    arr = np.asarray(sbox, dtype=np.int32)
    if arr.shape != (256,):
        return False
    return bool(np.array_equal(np.sort(arr), np.arange(256, dtype=np.int32)))


def check_balance(sbox: np.ndarray) -> bool:
    """Check whether every output bit (0..7) has 128 zeros and 128 ones."""
    arr = np.asarray(sbox, dtype=np.uint8)
    if arr.shape != (256,):
        return False
    for bit in range(8):
        ones = int(np.sum((arr >> bit) & 1))
        if ones != 128:
            return False
    return True


def build_inverse_sbox(sbox: np.ndarray) -> np.ndarray:
    """Construct inverse lookup table such that inv_sbox[sbox[x]] == x."""
    arr = np.asarray(sbox, dtype=np.uint8)
    if not check_bijective(arr):
        raise ValueError("Cannot invert a non-bijective S-box.")
    inv = np.empty(256, dtype=np.uint8)
    inv[arr] = np.arange(256, dtype=np.uint8)
    return inv


def evaluate_sbox(sbox: np.ndarray, name: str = "S-Box") -> SBoxReport:
    """Run complete cryptographic evaluation on an 8x8 S-box."""
    arr = np.asarray(sbox, dtype=np.uint8)
    bij = check_bijective(arr)
    bal = check_balance(arr)

    nl_min, max_walsh, comp_nls = _eval_nl_all_components(arr, PARITY_LUT)
    _, sac_mean, sac_rms_dev, sac_max_dev = _eval_sac_numba(arr)
    bic_nl, bic_sac, bic_sac_rms_dev, bic_sac_max_dev, _ = _eval_bic_numba(arr, PARITY_LUT)
    max_ddt = _eval_max_ddt_numba(arr)
    fp, ofp = _eval_fixed_points_numba(arr)

    return SBoxReport(
        name=name,
        bijective=bij,
        balanced=bal,
        nl_min=int(nl_min),
        nl_avg=float(np.mean(comp_nls)),
        sac_mean=float(sac_mean),
        sac_rms_dev=float(sac_rms_dev),
        sac_max_dev=float(sac_max_dev),
        bic_nl=int(bic_nl),
        bic_sac=float(bic_sac),
        bic_sac_rms_dev=float(bic_sac_rms_dev),
        bic_sac_max_dev=float(bic_sac_max_dev),
        lap=float(max_walsh / 512.0),
        dap=float(max_ddt / 256.0),
        max_walsh=int(max_walsh),
        max_ddt=int(max_ddt),
        fixed_points=int(fp),
        opposite_fixed_points=int(ofp),
    )


def warmup_numba() -> None:
    """Pre-compile Numba functions on AES_SBOX so optimizer timings exclude JIT overhead."""
    evaluate_sbox(AES_SBOX, "warmup")
    _eval_walsh_stats_numba(AES_SBOX, PARITY_LUT, 24)
