# S-box 8-bit: Referensi Aljabar vs. Metaheuristik Murni, ML Murni, dan Hibrid + Enkripsi Citra AES-128 (CBC)

Aplikasi Streamlit untuk UAS Kriptografi dalam kerangka **1 Referensi + 3 Track**:

1. **Referensi Aljabar (Baseline):** AES Standard S-Box (`0x11B`, NIST FIPS 197, `NL = 112`)
2. **Track 1 — Pure Metaheuristik (Tanpa Aljabar):** `MCGA-SA + UCB1`
3. **Track 2 — Pure Machine Learning (Tanpa Aljabar):** Neural Policy (Gumbel-Sinkhorn + Differentiable Walsh/SAC + REINFORCE)
4. **Track 3 — Hibrid Aljabar + Metaheuristik (S-box Final):** `GF(2^8)` Extended Affine + `CGWO-SA + UCB1` (`NL = 112`)

Berkas utama:

- `app.py` - antarmuka Streamlit (tab S-box & Uji Kriteria, Enkripsi Citra, dan Tentang)
- `sbox_core.py` - evaluasi S-box (`NL`, `SAC`, `BIC`, `LAP`, `DAP`), AES-128 dengan S-box custom, metrik citra, serta pemuat opsional hasil `outputs/experiment_summary.json`
- `sbox_final_16x16.csv` - S-box final Track 3 hasil konstruksi
- `sample_astronaut.png` - citra contoh

Jalankan lokal:

    pip install -r requirements.txt
    streamlit run app.py
