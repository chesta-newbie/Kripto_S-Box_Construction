"""Numba-accelerated AES-128 implementation parameterized by custom S-box and inverse S-box."""

from __future__ import annotations

from typing import Tuple

import numpy as np
from numba import njit

from sbox_metrics import AES_SBOX, build_inverse_sbox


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
