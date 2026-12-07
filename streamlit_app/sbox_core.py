"""Modul inti: evaluasi S-box, AES-128 dengan S-box custom, dan metrik enkripsi citra.

Mendukung evaluasi terstandar untuk kerangka 1 Referensi + 3 Track
(Referensi AES 0x11B, Track 1 Pure Metaheuristik, Track 2 Pure ML, Track 3 Hibrid Aljabar).
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
from numba import njit

# ===== Bagian 1: S-box & metrik kriptografi =====
"""Cryptographic evaluation engine for 8x8 S-boxes using Numba-accelerated FWHT and DDT."""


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



# ===== Bagian 2: AES-128 (CBC/CTR) =====
"""Numba-accelerated AES-128 implementation parameterized by custom S-box and inverse S-box."""


from typing import Tuple

import numpy as np
from numba import njit



def _gf_mul_0x11b(a: int, b: int) -> int:
    """Multiply two bytes in GF(2^8) modulo AES polynomial 0x11B."""
    res = 0
    for _ in range(8):
        if b & 1:
            res ^= a
        hi = a & 0x80
        a = (a << 1) & 0xFF
        if hi:
            a ^= 0x1B
        b >>= 1
    return res


def _build_mul_tables() -> Tuple[np.ndarray, ...]:
    """Precompute GF(2^8) multiplication tables for MixColumns / InvMixColumns."""
    factors = (2, 3, 9, 11, 13, 14)
    tables = []
    for f in factors:
        t = np.array([_gf_mul_0x11b(x, f) for x in range(256)], dtype=np.uint8)
        tables.append(t)
    return tuple(tables)


MUL2, MUL3, MUL9, MUL11, MUL13, MUL14 = _build_mul_tables()

RCON = np.array([0x00, 0x01, 0x02, 0x04, 0x08, 0x10, 0x20, 0x40, 0x80, 0x1B, 0x36], dtype=np.uint8)


def expand_key_128(key: np.ndarray, sbox: np.ndarray) -> np.ndarray:
    """Expand a 16-byte AES-128 key into 11 round keys (shape (11, 16)) using `sbox`."""
    if key.shape != (16,):
        raise ValueError("AES-128 key must be 16 bytes.")
    w = np.zeros((44, 4), dtype=np.uint8)
    for i in range(4):
        w[i] = key[4 * i : 4 * (i + 1)]
    for i in range(4, 44):
        temp = w[i - 1].copy()
        if i % 4 == 0:
            # RotWord + SubWord + Rcon
            temp = np.array([
                sbox[temp[1]],
                sbox[temp[2]],
                sbox[temp[3]],
                sbox[temp[0]],
            ], dtype=np.uint8)
            temp[0] ^= RCON[i // 4]
        w[i] = w[i - 4] ^ temp
    return w.reshape(11, 16)


@njit(cache=True)
def _aes_encrypt_block_numba(
    block: np.ndarray,
    round_keys: np.ndarray,
    sbox: np.ndarray,
    mul2: np.ndarray,
    mul3: np.ndarray,
) -> np.ndarray:
    """Encrypt one 16-byte block using AES-128."""
    s = np.empty(16, dtype=np.uint8)
    rk0 = round_keys[0]
    for i in range(16):
        s[i] = block[i] ^ rk0[i]

    tmp = np.empty(16, dtype=np.uint8)
    for r in range(1, 10):
        # SubBytes + ShiftRows (column-major state)
        tmp[0] = sbox[s[0]]
        tmp[1] = sbox[s[5]]
        tmp[2] = sbox[s[10]]
        tmp[3] = sbox[s[15]]
        tmp[4] = sbox[s[4]]
        tmp[5] = sbox[s[9]]
        tmp[6] = sbox[s[14]]
        tmp[7] = sbox[s[3]]
        tmp[8] = sbox[s[8]]
        tmp[9] = sbox[s[13]]
        tmp[10] = sbox[s[2]]
        tmp[11] = sbox[s[7]]
        tmp[12] = sbox[s[12]]
        tmp[13] = sbox[s[1]]
        tmp[14] = sbox[s[6]]
        tmp[15] = sbox[s[11]]

        # MixColumns + AddRoundKey
        rk = round_keys[r]
        for c in range(4):
            idx = 4 * c
            a0 = tmp[idx]
            a1 = tmp[idx + 1]
            a2 = tmp[idx + 2]
            a3 = tmp[idx + 3]
            s[idx] = mul2[a0] ^ mul3[a1] ^ a2 ^ a3 ^ rk[idx]
            s[idx + 1] = a0 ^ mul2[a1] ^ mul3[a2] ^ a3 ^ rk[idx + 1]
            s[idx + 2] = a0 ^ a1 ^ mul2[a2] ^ mul3[a3] ^ rk[idx + 2]
            s[idx + 3] = mul3[a0] ^ a1 ^ a2 ^ mul2[a3] ^ rk[idx + 3]

    # Final round (no MixColumns)
    rk10 = round_keys[10]
    tmp[0] = sbox[s[0]] ^ rk10[0]
    tmp[1] = sbox[s[5]] ^ rk10[1]
    tmp[2] = sbox[s[10]] ^ rk10[2]
    tmp[3] = sbox[s[15]] ^ rk10[3]
    tmp[4] = sbox[s[4]] ^ rk10[4]
    tmp[5] = sbox[s[9]] ^ rk10[5]
    tmp[6] = sbox[s[14]] ^ rk10[6]
    tmp[7] = sbox[s[3]] ^ rk10[7]
    tmp[8] = sbox[s[8]] ^ rk10[8]
    tmp[9] = sbox[s[13]] ^ rk10[9]
    tmp[10] = sbox[s[2]] ^ rk10[10]
    tmp[11] = sbox[s[7]] ^ rk10[11]
    tmp[12] = sbox[s[12]] ^ rk10[12]
    tmp[13] = sbox[s[1]] ^ rk10[13]
    tmp[14] = sbox[s[6]] ^ rk10[14]
    tmp[15] = sbox[s[11]] ^ rk10[15]
    return tmp


@njit(cache=True)
def _aes_decrypt_block_numba(
    block: np.ndarray,
    round_keys: np.ndarray,
    inv_sbox: np.ndarray,
    mul9: np.ndarray,
    mul11: np.ndarray,
    mul13: np.ndarray,
    mul14: np.ndarray,
) -> np.ndarray:
    """Decrypt one 16-byte block using AES-128."""
    s = np.empty(16, dtype=np.uint8)
    rk10 = round_keys[10]
    for i in range(16):
        s[i] = block[i] ^ rk10[i]

    tmp = np.empty(16, dtype=np.uint8)
    for r in range(9, 0, -1):
        # InvShiftRows + InvSubBytes
        tmp[0] = inv_sbox[s[0]]
        tmp[1] = inv_sbox[s[13]]
        tmp[2] = inv_sbox[s[10]]
        tmp[3] = inv_sbox[s[7]]
        tmp[4] = inv_sbox[s[4]]
        tmp[5] = inv_sbox[s[1]]
        tmp[6] = inv_sbox[s[14]]
        tmp[7] = inv_sbox[s[11]]
        tmp[8] = inv_sbox[s[8]]
        tmp[9] = inv_sbox[s[5]]
        tmp[10] = inv_sbox[s[2]]
        tmp[11] = inv_sbox[s[15]]
        tmp[12] = inv_sbox[s[12]]
        tmp[13] = inv_sbox[s[9]]
        tmp[14] = inv_sbox[s[6]]
        tmp[15] = inv_sbox[s[3]]

        # AddRoundKey
        rk = round_keys[r]
        for i in range(16):
            tmp[i] ^= rk[i]

        # InvMixColumns
        for c in range(4):
            idx = 4 * c
            a0 = tmp[idx]
            a1 = tmp[idx + 1]
            a2 = tmp[idx + 2]
            a3 = tmp[idx + 3]
            s[idx] = mul14[a0] ^ mul11[a1] ^ mul13[a2] ^ mul9[a3]
            s[idx + 1] = mul9[a0] ^ mul14[a1] ^ mul11[a2] ^ mul13[a3]
            s[idx + 2] = mul13[a0] ^ mul9[a1] ^ mul14[a2] ^ mul11[a3]
            s[idx + 3] = mul11[a0] ^ mul13[a1] ^ mul9[a2] ^ mul14[a3]

    # Final round
    rk0 = round_keys[0]
    tmp[0] = inv_sbox[s[0]] ^ rk0[0]
    tmp[1] = inv_sbox[s[13]] ^ rk0[1]
    tmp[2] = inv_sbox[s[10]] ^ rk0[2]
    tmp[3] = inv_sbox[s[7]] ^ rk0[3]
    tmp[4] = inv_sbox[s[4]] ^ rk0[4]
    tmp[5] = inv_sbox[s[1]] ^ rk0[5]
    tmp[6] = inv_sbox[s[14]] ^ rk0[6]
    tmp[7] = inv_sbox[s[11]] ^ rk0[7]
    tmp[8] = inv_sbox[s[8]] ^ rk0[8]
    tmp[9] = inv_sbox[s[5]] ^ rk0[9]
    tmp[10] = inv_sbox[s[2]] ^ rk0[10]
    tmp[11] = inv_sbox[s[15]] ^ rk0[11]
    tmp[12] = inv_sbox[s[12]] ^ rk0[12]
    tmp[13] = inv_sbox[s[9]] ^ rk0[13]
    tmp[14] = inv_sbox[s[6]] ^ rk0[14]
    tmp[15] = inv_sbox[s[3]] ^ rk0[15]
    return tmp


@njit(cache=True)
def _cbc_encrypt_numba(
    padded: np.ndarray,
    iv: np.ndarray,
    round_keys: np.ndarray,
    sbox: np.ndarray,
    mul2: np.ndarray,
    mul3: np.ndarray,
) -> np.ndarray:
    n = padded.shape[0]
    out = np.empty(n, dtype=np.uint8)
    prev = iv.copy()
    xored = np.empty(16, dtype=np.uint8)
    for offset in range(0, n, 16):
        for i in range(16):
            xored[i] = padded[offset + i] ^ prev[i]
        enc = _aes_encrypt_block_numba(xored, round_keys, sbox, mul2, mul3)
        for i in range(16):
            out[offset + i] = enc[i]
            prev[i] = enc[i]
    return out


@njit(cache=True)
def _cbc_decrypt_numba(
    cipher: np.ndarray,
    iv: np.ndarray,
    round_keys: np.ndarray,
    inv_sbox: np.ndarray,
    mul9: np.ndarray,
    mul11: np.ndarray,
    mul13: np.ndarray,
    mul14: np.ndarray,
) -> np.ndarray:
    n = cipher.shape[0]
    out = np.empty(n, dtype=np.uint8)
    prev = iv.copy()
    blk = np.empty(16, dtype=np.uint8)
    for offset in range(0, n, 16):
        for i in range(16):
            blk[i] = cipher[offset + i]
        dec = _aes_decrypt_block_numba(blk, round_keys, inv_sbox, mul9, mul11, mul13, mul14)
        for i in range(16):
            out[offset + i] = dec[i] ^ prev[i]
            prev[i] = blk[i]
    return out


@njit(cache=True)
def _ctr_crypt_numba(
    data: np.ndarray,
    nonce16: np.ndarray,
    round_keys: np.ndarray,
    sbox: np.ndarray,
    mul2: np.ndarray,
    mul3: np.ndarray,
) -> np.ndarray:
    n = data.shape[0]
    out = np.empty(n, dtype=np.uint8)
    counter = nonce16.copy()
    for offset in range(0, n, 16):
        ks = _aes_encrypt_block_numba(counter, round_keys, sbox, mul2, mul3)
        limit = 16 if (offset + 16 <= n) else (n - offset)
        for i in range(limit):
            out[offset + i] = data[offset + i] ^ ks[i]
        # Increment 128-bit big-endian counter
        for pos in range(15, -1, -1):
            counter[pos] = (counter[pos] + 1) & 0xFF
            if counter[pos] != 0:
                break
    return out


def pkcs7_pad(data: bytes, block_size: int = 16) -> bytes:
    pad_len = block_size - (len(data) % block_size)
    return data + bytes([pad_len] * pad_len)


def pkcs7_unpad(data: bytes, block_size: int = 16) -> bytes:
    if not data or len(data) % block_size != 0:
        raise ValueError("Invalid padded data length.")
    pad_len = data[-1]
    if pad_len < 1 or pad_len > block_size or data[-pad_len:] != bytes([pad_len] * pad_len):
        raise ValueError("Invalid PKCS#7 padding.")
    return data[:-pad_len]


class CustomAES128:
    """AES-128 block cipher parameterized by an arbitrary bijective 8x8 S-box."""

    def __init__(self, sbox: np.ndarray | None = None):
        self.sbox = AES_SBOX.copy() if sbox is None else np.asarray(sbox, dtype=np.uint8)
        self.inv_sbox = build_inverse_sbox(self.sbox)

    def _round_keys(self, key: bytes) -> np.ndarray:
        key_arr = np.frombuffer(key, dtype=np.uint8)
        return expand_key_128(key_arr, self.sbox)

    def encrypt_block(self, block16: bytes, key: bytes) -> bytes:
        rk = self._round_keys(key)
        blk = np.frombuffer(block16, dtype=np.uint8)
        return _aes_encrypt_block_numba(blk, rk, self.sbox, MUL2, MUL3).tobytes()

    def decrypt_block(self, block16: bytes, key: bytes) -> bytes:
        rk = self._round_keys(key)
        blk = np.frombuffer(block16, dtype=np.uint8)
        return _aes_decrypt_block_numba(
            blk, rk, self.inv_sbox, MUL9, MUL11, MUL13, MUL14
        ).tobytes()

    def encrypt_cbc(self, plaintext: bytes, key: bytes, iv: bytes) -> bytes:
        if len(iv) != 16:
            raise ValueError("CBC IV must be 16 bytes.")
        rk = self._round_keys(key)
        padded = np.frombuffer(pkcs7_pad(plaintext), dtype=np.uint8)
        iv_arr = np.frombuffer(iv, dtype=np.uint8)
        return _cbc_encrypt_numba(padded, iv_arr, rk, self.sbox, MUL2, MUL3).tobytes()

    def decrypt_cbc(self, ciphertext: bytes, key: bytes, iv: bytes) -> bytes:
        if len(iv) != 16 or len(ciphertext) % 16 != 0:
            raise ValueError("Invalid CBC ciphertext or IV length.")
        rk = self._round_keys(key)
        c_arr = np.frombuffer(ciphertext, dtype=np.uint8)
        iv_arr = np.frombuffer(iv, dtype=np.uint8)
        dec = _cbc_decrypt_numba(
            c_arr, iv_arr, rk, self.inv_sbox, MUL9, MUL11, MUL13, MUL14
        ).tobytes()
        return pkcs7_unpad(dec)

    def encrypt_ctr(self, plaintext: bytes, key: bytes, nonce16: bytes) -> bytes:
        if len(nonce16) != 16:
            raise ValueError("CTR nonce/initial counter must be 16 bytes.")
        rk = self._round_keys(key)
        p_arr = np.frombuffer(plaintext, dtype=np.uint8)
        n_arr = np.frombuffer(nonce16, dtype=np.uint8)
        return _ctr_crypt_numba(p_arr, n_arr, rk, self.sbox, MUL2, MUL3).tobytes()

    def decrypt_ctr(self, ciphertext: bytes, key: bytes, nonce16: bytes) -> bytes:
        return self.encrypt_ctr(ciphertext, key, nonce16)



# ===== Bagian 3: metrik enkripsi citra =====
def shannon_entropy(img: np.ndarray) -> float:
    """Compute Shannon entropy in bits/pixel (ideal = 8.0 for 8-bit images)."""
    counts = np.bincount(img.ravel(), minlength=256).astype(np.float64)
    probs = counts[counts > 0] / img.size
    return float(-np.sum(probs * np.log2(probs)))


def compute_npcr_uaci(cipher1: np.ndarray, cipher2: np.ndarray) -> Tuple[float, float]:
    """Compute NPCR (%) and UACI (%) between two cipher images."""
    if cipher1.shape != cipher2.shape:
        raise ValueError("Cipher images must have identical shapes.")
    diff_mask = cipher1 != cipher2
    npcr = float(np.mean(diff_mask) * 100.0)
    abs_diff = np.abs(cipher1.astype(np.int32) - cipher2.astype(np.int32))
    uaci = float(np.mean(abs_diff / 255.0) * 100.0)
    return npcr, uaci


def histogram_chi_square(img: np.ndarray) -> float:
    """Compute Chi-square uniformity statistic of 256-bin pixel histogram (df=255)."""
    counts = np.bincount(img.ravel(), minlength=256).astype(np.float64)
    expected = img.size / 256.0
    return float(np.sum(((counts - expected) ** 2) / expected))


@dataclass
class ImageEncryptionReport:
    sbox_name: str
    image_name: str
    entropy_plain: float
    entropy_cipher: float
    entropy_r: float
    entropy_g: float
    entropy_b: float
    npcr_percent: float
    uaci_percent: float
    chi2_plain: float
    chi2_cipher: float
    decrypt_mse: float
    encrypt_seconds: float

    def to_dict(self) -> Dict[str, object]:
        return asdict(self)


def analyze_image_encryption(
    img: np.ndarray,
    sbox: np.ndarray,
    sbox_name: str,
    image_name: str,
    key: bytes | None = None,
    iv: bytes | None = None,
) -> Tuple[ImageEncryptionReport, np.ndarray, np.ndarray]:
    """Encrypt `img` via AES-128 CBC using `sbox`, verify decryption, and compute security metrics."""
    if key is None:
        key = bytes.fromhex("2b7e151628aed2a6abf7158809cf4f3c")
    if iv is None:
        iv = bytes.fromhex("000102030405060708090a0b0c0d0e0f")

    aes = CustomAES128(sbox)
    plain_bytes = img.tobytes()

    t0 = time.perf_counter()
    full_cipher = aes.encrypt_cbc(plain_bytes, key, iv)
    enc_time = time.perf_counter() - t0

    # Trim trailing PKCS#7 padding block (if any) for exact pixel-grid shape
    cipher_img = np.frombuffer(full_cipher[: plain_bytes.__len__()], dtype=np.uint8).reshape(img.shape)

    # Verify lossless round-trip decryption
    dec_bytes = aes.decrypt_cbc(full_cipher, key, iv)
    dec_img = np.frombuffer(dec_bytes, dtype=np.uint8).reshape(img.shape)
    decrypt_mse = float(np.mean((img.astype(np.float64) - dec_img.astype(np.float64)) ** 2))

    # Differential attack test (flip LSB of top-left pixel, channel 0) under same Key & IV
    perturbed = img.copy()
    perturbed[0, 0, 0] ^= 1
    full_cipher2 = aes.encrypt_cbc(perturbed.tobytes(), key, iv)
    cipher_img2 = np.frombuffer(full_cipher2[: len(plain_bytes)], dtype=np.uint8).reshape(img.shape)
    npcr, uaci = compute_npcr_uaci(cipher_img, cipher_img2)

    report = ImageEncryptionReport(
        sbox_name=sbox_name,
        image_name=image_name,
        entropy_plain=shannon_entropy(img),
        entropy_cipher=shannon_entropy(cipher_img),
        entropy_r=shannon_entropy(cipher_img[:, :, 0]),
        entropy_g=shannon_entropy(cipher_img[:, :, 1]),
        entropy_b=shannon_entropy(cipher_img[:, :, 2]),
        npcr_percent=npcr,
        uaci_percent=uaci,
        chi2_plain=histogram_chi_square(img),
        chi2_cipher=histogram_chi_square(cipher_img),
        decrypt_mse=decrypt_mse,
        encrypt_seconds=enc_time,
    )
    return report, cipher_img, dec_img


def load_experiment_tracks(base_dir: Path) -> Dict[str, np.ndarray]:
    """Load optional Track 1, Track 2, and Track 3 S-boxes from experiment_summary.json if available."""
    candidates = [
        base_dir / "experiment_summary.json",
        base_dir.parent / "outputs" / "experiment_summary.json",
    ]
    for path in candidates:
        if path.exists():
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
                tracks: Dict[str, np.ndarray] = {}
                if "track1_sbox" in data:
                    tracks["Track 1: Pure Metaheuristik"] = np.asarray(data["track1_sbox"], dtype=np.uint8)
                if "track2_ml_sbox" in data:
                    tracks["Track 2: Pure ML"] = np.asarray(data["track2_ml_sbox"], dtype=np.uint8)
                if "track3_hybrid_sbox" in data:
                    tracks["Track 3: Hibrid Aljabar"] = np.asarray(data["track3_hybrid_sbox"], dtype=np.uint8)
                if tracks:
                    return tracks
            except Exception:
                continue
    return {}

