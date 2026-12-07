"""Standard research image encryption and security analysis using Custom AES-128 CBC."""

from __future__ import annotations

import os
import time
import urllib.request
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
from PIL import Image
from skimage import data as skdata

from custom_aes import CustomAES128


LENA_URLS = [
    "https://raw.githubusercontent.com/scikit-image/scikit-image/v0.19.3/skimage/data/lena_color_256.tif",
    "https://upload.wikimedia.org/wikipedia/en/7/7d/Lenna_%28test_image%29.png",
]


def load_benchmark_image(
    cache_dir: str | Path = "assets",
    size: Tuple[int, int] = (256, 256),
) -> Tuple[np.ndarray, str]:
    """Load standard research image (Lena 256x256 RGB, or skimage.data.astronaut fallback)."""
    cache_path = Path(cache_dir)
    cache_path.mkdir(parents=True, exist_ok=True)
    lena_file = cache_path / f"lena_{size[0]}x{size[1]}.png"

    if lena_file.exists():
        img = Image.open(lena_file).convert("RGB").resize(size, Image.Resampling.BICUBIC)
        return np.asarray(img, dtype=np.uint8), f"Lena ({size[0]}x{size[1]} RGB)"

    for url in LENA_URLS:
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=5) as resp:
                raw = resp.read()
            tmp_path = cache_path / "lena_raw.tmp"
            tmp_path.write_bytes(raw)
            img = Image.open(tmp_path).convert("RGB").resize(size, Image.Resampling.BICUBIC)
            img.save(lena_file)
            tmp_path.unlink(missing_ok=True)
            return np.asarray(img, dtype=np.uint8), f"Lena ({size[0]}x{size[1]} RGB)"
        except Exception:
            continue

    # Offline fallback: built-in scikit-image research image (Astronaut)
    astro = Image.fromarray(skdata.astronaut()).convert("RGB").resize(size, Image.Resampling.BICUBIC)
    fallback_file = cache_path / f"astronaut_{size[0]}x{size[1]}.png"
    astro.save(fallback_file)
    return np.asarray(astro, dtype=np.uint8), f"Astronaut ({size[0]}x{size[1]} RGB, offline fallback)"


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
