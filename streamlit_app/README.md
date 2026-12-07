# S-box 8-bit hasil optimasi + enkripsi citra AES-128 (CBC)

Aplikasi Streamlit untuk UAS Kriptografi.

- `app.py` - antarmuka Streamlit
- `sbox_core.py` - evaluasi S-box (NL, SAC, BIC, LAP, DAP), AES-128 dengan S-box custom, metrik citra
- `sbox_final_16x16.csv` - S-box final hasil konstruksi
- `sample_astronaut.png` - citra contoh

Jalankan lokal:

    pip install -r requirements.txt
    streamlit run app.py
