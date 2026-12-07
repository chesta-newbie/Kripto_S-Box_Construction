# Konstruksi S-box 8-bit dengan Pendekatan Optimasi + Enkripsi Citra AES-128

Proyek UAS Kriptografi. Repositori ini berisi kode, hasil uji, dan aplikasi Streamlit.

**Aplikasi online:** `https://<ISI-SUBDOMAIN-KAMU>.streamlit.app`

**Anggota kelompok:**

| Nama | NIM |
|---|---|
| ... | ... |

---

## 1. Kita sedang membuat apa?

Kita membangun sebuah **S-box 8-bit** (tabel 16×16 berisi angka 0–255 tanpa pengulangan) menggunakan **algoritma optimasi**, bukan tabel bawaan AES. Tujuannya supaya susunan angkanya sulit diprediksi dan kuat terhadap serangan kriptanalisis.

S-box hasil konstruksi kemudian dipasang ke **AES-128** (mode **CBC**, bukan ECB), dipakai untuk **mengenkripsi citra**, lalu hasil enkripsinya dianalisis. Semuanya dibungkus dalam aplikasi **Streamlit**.

Alur singkatnya:

```
Optimasi S-box  ->  Uji kekuatan S-box  ->  AES dengan S-box custom  ->  Enkripsi citra  ->  Analisis citra  ->  Aplikasi Streamlit
```

## 2. Objektif proyek

**Syarat wajib S-box**

| No | Kriteria | Ketentuan |
|---|---|---|
| 1 | Balance | Setiap bit output punya 128 nol dan 128 satu |
| 2 | Bijektif | Setiap angka 0–255 muncul tepat sekali |

**Target kekuatan S-box**

| No | Kriteria | Target |
|---|---|---|
| 3 | Nonlinearity (NL) | 112 |
| 4 | SAC | 0,5 |
| 5 | BIC-NL | 112 |
| 6 | BIC-SAC | 0,5 |
| 7 | LAP | sekecil mungkin (ideal 0,0625) |
| 8 | DAP | sekecil mungkin (ideal 0,015625) |

**Target analisis citra terenkripsi**

| Metrik | Target |
|---|---|
| Entropi | mendekati 8 |
| NPCR | mendekati 100% (ideal sekitar 99,6%) |
| UACI | mendekati 33,5% (ideal sekitar 33,46%) |
| Histogram | rata/seragam |

## 3. Apakah objektif sudah tercapai?

Kita membuat dua jalur S-box lalu membandingkannya dengan S-box AES asli. Angka di bawah berasal dari eksperimen dengan `seed = 42`.

### 3.1 Uji kriteria S-box

| Kriteria | Target | AES asli | Track 1 (Permutasi murni) | Track 2 (Hibrid EA) |
|---|---|---|---|---|
| Balance | 128:128 | PASS | PASS | PASS |
| Bijektif | 256 unik | PASS | PASS | PASS |
| NL | ≥ 112 | 112 PASS | 100 **FAIL** | 112 PASS |
| SAC | 0,5 ± 0,01 | 0,50488 PASS | 0,49902 PASS | 0,50000 PASS |
| BIC-NL | ≥ 112 | 112 PASS | 100 **FAIL** | 112 PASS |
| BIC-SAC | 0,5 ± 0,01 | 0,50460 PASS | 0,50509 PASS | 0,49986 PASS |
| LAP | ≤ 0,0625 | 0,0625 PASS | 0,10938 **FAIL** | 0,0625 PASS |
| DAP | ≤ 0,015625 | 0,015625 PASS | 0,03125 **FAIL** | 0,015625 PASS |
| **Total lolos** | | **8/8** | **4/8** | **8/8** |

### 3.2 Analisis enkripsi citra (AES-128 CBC, citra 256×256 RGB)

| Metrik | Target | AES asli | Track 1 | Track 2 |
|---|---|---|---|---|
| Entropi (cipher) | ≥ 7,99 | 7,9991 | 7,9991 | 7,9990 |
| NPCR (%) | ≥ 99,5 | 99,589 | 99,604 | 99,606 |
| UACI (%) | 33,46 ± 0,5 | 33,502 | 33,412 | 33,421 |
| Chi-square histogram | < 293,25 | 236,1 | 253,0 | 281,9 |
| Dekripsi lossless (MSE) | = 0 | 0 | 0 | 0 |
| **Lolos** | | **6/6** | **6/6** | **6/6** |

### 3.3 Kesimpulan

- **S-box final yang dipakai: Track 2 (Hibrid EA).** Semua syarat wajib dan semua target kekuatan terpenuhi (8/8), dan uji citra lolos 6/6.
- **Track 1 belum mencapai target.** Pencarian permutasi murni baru sampai NL 100, sehingga NL, BIC-NL, LAP, dan DAP belum lolos. Syarat wajib dan SAC tetap terpenuhi.
- **Catatan jujur tentang Track 2.** Track 2 dibangun dari fungsi invers di GF(2⁸) yang diubah dengan transformasi affine. Jenis S-box ini memang ekuivalen dengan S-box AES secara sifat kriptografis, sehingga NL, LAP, dan DAP-nya sama dengan AES (setara, bukan lebih baik). Hal ini perlu dijelaskan apa adanya di laporan.
- Batas kelulusan di atas (toleransi SAC ±0,01, NPCR ≥ 99,5%, UACI ±0,5, dan seterusnya) adalah kesepakatan kita karena soal hanya menyebut "mendekati". Nilainya bisa diubah di bagian atas sel ringkasan notebook dan di `streamlit_app/app.py`.
- Citra uji memakai **Astronaut** (fallback bawaan) karena Lena tidak selalu bisa diunduh. Jika dijalankan ulang dengan citra lain, nilai entropi, NPCR, UACI, dan chi-square bisa sedikit berbeda.

### 3.4 Status deliverable

- [x] Kode konstruksi S-box (algoritma + fungsi penilai)
- [x] S-box hasil akhir (tabel 16×16) beserta hasil uji lengkap
- [x] Implementasi AES dengan S-box custom (termasuk inverse S-box, mode CBC dan CTR)
- [x] Hasil uji citra (asli, terenkripsi, terdekripsi, histogram, entropi, NPCR, UACI)
- [x] Aplikasi Streamlit
- [ ] Laporan

## 4. Struktur repositori

| Path | Isi |
|---|---|
| `KRIPTOD_SBox_Experiment.ipynb` | Notebook utama: semua kode, eksperimen, dan ringkasan hasil uji |
| `sbox_metrics.py` | Fungsi penilai S-box: NL, SAC, BIC-NL, BIC-SAC, LAP, DAP, balance, bijektif |
| `sbox_pure_perm.py` | Track 1: optimasi permutasi murni |
| `sbox_hybrid_algebra.py` | Track 2: optimasi hibrid berbasis algebra GF(2⁸) dan evolusi |
| `custom_aes.py` | AES-128 dengan S-box custom (CBC, CTR) dan inverse S-box |
| `image_analysis.py` | Enkripsi citra dan metrik entropi, NPCR, UACI, chi-square |
| `run_experiment.py` | Skrip untuk menjalankan eksperimen tanpa notebook |
| `streamlit_app/` | Aplikasi Streamlit (`app.py`, `sbox_core.py`, S-box final, citra contoh) |
| `outputs/`, `assets/` | Hasil keluaran eksperimen (gambar, tabel, dan sejenisnya) |
| `tests/` | Pengujian otomatis |

## 5. Cara menjalankan

### Opsi A: Pakai aplikasi online (paling mudah)

Buka link aplikasi di bagian atas README ini. Tidak perlu install apa pun. Jika aplikasi sempat "tertidur", klik tombol untuk membangunkannya dan tunggu beberapa detik.

### Opsi B: Jalankan aplikasi Streamlit di laptop

Butuh Python 3.11 atau 3.12.

```bash
git clone https://github.com/chesta-newbie/Kripto_S-Box_Construction.git
cd Kripto_S-Box_Construction/streamlit_app
pip install -r requirements.txt
streamlit run app.py
```

Browser akan terbuka otomatis di `http://localhost:8501`. Saat pertama dibuka, aplikasi butuh sekitar 10–30 detik untuk kompilasi Numba.

### Opsi C: Jalankan notebook eksperimen

```bash
pip install numpy numba pillow scikit-image matplotlib jupyter
jupyter notebook KRIPTOD_SBox_Experiment.ipynb
```

Pilih **Run All**. Notebook juga bisa dibuka di Kaggle atau Google Colab. Urutan sel harus dijalankan dari atas ke bawah. Sel paling bawah menampilkan **ringkasan hasil uji** (tabel PASS/FAIL) dan menyimpan `hasil/sbox_final_16x16.csv` serta `hasil/ringkasan_hasil_uji.json`.

### Opsi D: Jalankan skrip eksperimen

```bash
pip install numpy numba pillow scikit-image matplotlib
python run_experiment.py
```

<!-- Anggota yang menulis run_experiment.py: tolong cek apakah perintah di atas sudah benar dan tambahkan argumen jika ada. -->

## 6. Cara memakai aplikasi Streamlit

**Tab "S-box & Uji Kriteria"**
1. Lihat tabel S-box final 16×16. Ganti format antara hex dan desimal lewat pilihan di atas tabel.
2. Klik **Unduh S-box (CSV)** bila perlu.
3. Baca tabel hasil uji: setiap kriteria diberi status PASS/FAIL dan dibandingkan dengan AES asli.

**Tab "Enkripsi Citra"**
1. Pilih sumber citra: **Citra contoh** atau **Unggah sendiri** (PNG/JPG/BMP).
2. Atur ukuran citra. Ukuran 256 sudah cukup dan paling cepat.
3. Isi **Kunci AES-128** dan **IV** (masing-masing 32 karakter hex), atau biarkan nilai bawaan.
4. Pilih S-box: **S-box Final** (hasil konstruksi) atau **AES Standar** (pembanding).
5. Klik **Enkripsi & Analisis**.
6. Lihat citra asli, terenkripsi, dan terdekripsi, tiga histogram, serta metrik entropi, NPCR, UACI, dan chi-square beserta status PASS/FAIL. Hasil bisa diunduh sebagai PNG.

NPCR dan UACI diuji dengan mengubah 1 bit pada piksel pertama, dengan kunci dan IV yang sama. Aplikasi hanya memakai mode CBC, karena pada mode CTR perubahan 1 bit plaintext hanya mengubah 1 bit ciphertext sehingga NPCR/UACI tidak bermakna.

## 7. Deploy ke Streamlit Community Cloud

1. Buka [share.streamlit.io](https://share.streamlit.io) dan masuk dengan akun GitHub.
2. Klik **Create app** lalu pilih opsi untuk aplikasi yang sudah ada.
3. Isi: repository `chesta-newbie/Kripto_S-Box_Construction`, branch `main`, **Main file path `streamlit_app/app.py`**.
4. Di **Advanced settings**, pilih Python 3.11 atau 3.12.
5. Klik **Deploy**. Setiap kali ada `git push` ke `main`, aplikasi akan memperbarui dirinya sendiri.

## 8. Catatan untuk anggota kelompok

- Eksperimen memakai `seed = 42`, jadi hasilnya bisa diulang dan konsisten dengan angka di README ini.
- Jangan mengubah S-box di `streamlit_app/sbox_final_16x16.csv` sembarangan. File itu harus sama dengan S-box yang ditulis di laporan.
- Jika mengubah parameter optimasi atau ambang batas, perbarui juga tabel di bagian 3 supaya README tetap sesuai dengan hasil terbaru.
