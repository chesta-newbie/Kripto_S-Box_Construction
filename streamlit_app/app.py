"""Aplikasi Streamlit - UAS Kriptografi: S-box 8-bit hasil optimasi + enkripsi citra AES-128 CBC."""
from __future__ import annotations

import io
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image

import sbox_core as sc

BASE = Path(__file__).parent

# ----------------------- Ambang batas kelulusan -----------------------
NL_TARGET = 112
BIC_NL_TARGET = 112
SAC_TOL = 0.01
BIC_SAC_TOL = 0.01
LAP_IDEAL = 0.0625
DAP_IDEAL = 0.015625
ENTROPY_MIN = 7.99
NPCR_MIN = 99.5
UACI_IDEAL, UACI_TOL = 33.46, 0.5
CHI2_CRIT = 293.25
EPS = 1e-9

st.set_page_config(page_title="S-box ML + AES Image Encryption", layout="wide")

st.markdown(
    """
<style>
    @import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Sans:wght@400;500;600&family=JetBrains+Mono:wght@400;500;600&display=swap');

    :root {
        --primary-color: #38BDF8;
        --background-color: #0F1115;
        --secondary-background-color: #161A22;
        --text-color: #E6EDF3;
        --border-color: #262C3A;
        --muted-color: #9BA3B4;
        --mono-font: 'JetBrains Mono', 'Cascadia Code', monospace;
        --sans-font: 'IBM Plex Sans', 'Segoe UI', sans-serif;
    }

    .stApp {
        color: #E6EDF3;
        background: #0F1115;
        font-family: var(--sans-font);
        font-variant-numeric: tabular-nums;
    }

    [data-testid="stAppViewContainer"],
    [data-testid="stHeader"] {
        background: #0F1115;
    }

    [data-testid="stHeader"] {
        background: transparent;
    }

    .block-container {
        max-width: 1080px;
        padding: 2.5rem 2rem 3rem;
    }

    p, label, li, input, textarea, button, [data-testid="stCaptionContainer"] {
        font-family: var(--sans-font);
        line-height: 1.6;
    }

    h1, h2, h3, h4 {
        color: #E6EDF3;
        font-family: var(--sans-font);
        letter-spacing: -0.02em;
        line-height: 1.3;
    }

    h1 { font-size: 2.15rem; }
    h2 { font-size: 1.55rem; }
    h3 { font-size: 1.2rem; }

    .app-header {
        margin: 0 0 1.75rem;
        padding: 1.6rem 1.8rem;
        border: 1px solid #262C3A;
        border-left: 3px solid #38BDF8;
        border-radius: 12px;
        background: #161A22;
    }

    .app-header .eyebrow {
        margin: 0 0 0.55rem;
        color: #60A5FA;
        font-size: 0.75rem;
        font-weight: 600;
        letter-spacing: 0.1em;
        text-transform: uppercase;
    }

    .app-header h1 {
        margin: 0;
        color: #E6EDF3;
        font-size: clamp(1.65rem, 3vw, 2.1rem);
        font-weight: 600;
        letter-spacing: -0.02em;
        line-height: 1.3;
    }

    .app-header .description {
        margin: 0.7rem 0 0;
        color: #9BA3B4;
        font-size: 0.96rem;
        line-height: 1.6;
    }

    [data-testid="stTabs"] [data-baseweb="tab-list"] {
        gap: 0.35rem;
        border-bottom: 1px solid #262C3A;
    }

    [data-testid="stTabs"] [data-baseweb="tab"] {
        min-height: 3rem;
        padding: 0 1rem;
        color: #9BA3B4;
        font-family: var(--sans-font);
        font-weight: 600;
        transition: color 140ms ease;
    }

    [data-testid="stTabs"] [data-baseweb="tab"]:hover {
        color: #E6EDF3;
    }

    [data-testid="stTabs"] [data-baseweb="tab"][aria-selected="true"] {
        color: #38BDF8;
    }

    [data-testid="stTabs"] [data-baseweb="tab-highlight"] {
        background-color: #38BDF8;
    }

    [data-testid="stMetric"] {
        height: 100%;
        padding: 0.9rem 1rem;
        border: 1px solid #262C3A;
        border-radius: 10px;
        background: #161A22;
        font-variant-numeric: tabular-nums;
    }

    [data-testid="stMetricLabel"] {
        color: #9BA3B4;
        font-family: var(--sans-font);
    }

    [data-testid="stMetricValue"],
    [data-testid="stMetricDelta"] {
        color: #E6EDF3;
        font-family: var(--mono-font);
        font-variant-numeric: tabular-nums;
    }

    [data-testid="stDataFrame"] {
        overflow: hidden;
        border: 1px solid #262C3A;
        border-radius: 9px;
        --gdg-font-family: var(--mono-font);
        --gdg-font-size: 13px;
        --gdg-bg-cell: #0F1115;
        --gdg-bg-cell-medium: #161A22;
        --gdg-bg-header: #1C212B;
        --gdg-bg-header-has-focus: #1C212B;
        --gdg-bg-header-hovered: #202633;
        --gdg-border-color: #262C3A;
        --gdg-horizontal-border-color: #262C3A;
        --gdg-text-dark: #E6EDF3;
        --gdg-text-medium: #9BA3B4;
        --gdg-accent-color: #38BDF8;
        --gdg-accent-fg: #0F1115;
        --gdg-cell-horizontal-padding: 12px;
        --gdg-cell-vertical-padding: 7px;
    }

    [data-testid="stDataFrame"] [role="grid"] {
        font-family: var(--mono-font);
        font-variant-numeric: tabular-nums;
    }

    [data-testid="stMarkdownContainer"] table {
        width: 100%;
        border: 1px solid #262C3A;
        border-collapse: separate;
        border-spacing: 0;
        border-radius: 9px;
        overflow: hidden;
        font-variant-numeric: tabular-nums;
    }

    [data-testid="stMarkdownContainer"] th,
    [data-testid="stMarkdownContainer"] td {
        padding: 0.65rem 0.8rem;
        border-bottom: 1px solid #262C3A;
        text-align: left;
    }

    [data-testid="stMarkdownContainer"] th {
        background: #1C212B;
        color: #E6EDF3;
        font-weight: 600;
    }

    [data-testid="stMarkdownContainer"] td:not(:first-child) {
        font-family: var(--mono-font);
        color: #C8D1DE;
    }

    [data-testid="stExpander"] {
        border: 1px solid #262C3A;
        border-radius: 9px;
        background: #161A22;
    }

    [data-testid="stBaseButton-secondary"],
    [data-testid="stBaseButton-primary"] {
        min-height: 2.65rem;
        border-radius: 8px;
        font-family: var(--sans-font);
        font-weight: 600;
        transition: border-color 140ms ease, background 140ms ease;
    }

    [data-testid="stBaseButton-primary"] {
        border-color: #38BDF8;
        background: #38BDF8;
        color: #0F1115;
    }

    [data-testid="stBaseButton-primary"]:hover {
        border-color: #60A5FA;
        background: #60A5FA;
        color: #0F1115;
    }

    [data-testid="stBaseButton-secondary"] {
        border-color: #262C3A;
        background: #161A22;
        color: #E6EDF3;
    }

    [data-testid="stBaseButton-secondary"]:hover {
        border-color: #38BDF8;
        color: #38BDF8;
    }

    [data-testid="stRadio"] input,
    [data-testid="stCheckbox"] input {
        accent-color: #38BDF8;
    }

    [data-testid="stRadio"] [data-baseweb="radio"] div:first-child {
        border-color: #566174;
    }

    [data-testid="stRadio"] [data-baseweb="radio"] input:checked + div {
        border-color: #38BDF8;
        background: #38BDF8;
    }

    [data-testid="stSlider"] [role="slider"] {
        border-color: #38BDF8;
        background: #38BDF8;
        box-shadow: 0 0 0 2px #0F1115;
    }

    [data-testid="stTextInput"] input,
    [data-testid="stFileUploader"] section {
        border-color: #262C3A;
        border-radius: 8px;
        background: #161A22;
        color: #E6EDF3;
        font-family: var(--mono-font);
    }

    [data-testid="stFileUploader"] button {
        border-color: #262C3A;
        background: #1C212B;
        color: #E6EDF3;
    }

    [data-testid="stCaptionContainer"],
    [data-testid="stMarkdownContainer"] blockquote {
        color: #9BA3B4;
    }

    #MainMenu,
    footer {
        visibility: hidden;
    }

    @media (max-width: 700px) {
        .block-container {
            padding: 1.25rem 1rem 2.5rem;
        }

        .app-header {
            padding: 1.25rem;
        }
    }
</style>
    """,
    unsafe_allow_html=True,
)


# ----------------------------- data -----------------------------
@st.cache_data(show_spinner="Memuat S-box dan menghitung metrik (pertama kali agak lama)...")
def load_everything():
    sbox = np.loadtxt(BASE / "sbox_final_16x16.csv", delimiter=",", dtype=int).ravel().astype(np.uint8)
    rep_final = sc.evaluate_sbox(sbox, "S-box Final")
    rep_aes = sc.evaluate_sbox(sc.AES_SBOX, "AES Standard")
    return sbox, rep_final, rep_aes


def mark(ok: bool) -> str:
    return "PASS" if ok else "FAIL"


def sbox_rows(sbox, rep):
    n_bal = sum(int(np.sum((sbox >> b) & 1)) == 128 for b in range(8))
    n_uni = len(set(sbox.tolist()))
    return [
        ("Balance (wajib)", f"{n_bal}/8 bit 128:128", "8/8 bit 128:128", rep.balanced),
        ("Bijektif (wajib)", f"{n_uni}/256 unik", "256/256 unik", rep.bijective),
        ("Nonlinearity (NL)", f"{rep.nl_min}", f">= {NL_TARGET}", rep.nl_min >= NL_TARGET),
        ("SAC", f"{rep.sac_mean:.5f}", f"0.5 ± {SAC_TOL}", abs(rep.sac_mean - 0.5) <= SAC_TOL + EPS),
        ("BIC-NL", f"{rep.bic_nl}", f">= {BIC_NL_TARGET}", rep.bic_nl >= BIC_NL_TARGET),
        ("BIC-SAC", f"{rep.bic_sac:.5f}", f"0.5 ± {BIC_SAC_TOL}", abs(rep.bic_sac - 0.5) <= BIC_SAC_TOL + EPS),
        ("LAP", f"{rep.lap:.6f}", f"<= {LAP_IDEAL}", rep.lap <= LAP_IDEAL + EPS),
        ("DAP", f"{rep.dap:.6f}", f"<= {DAP_IDEAL}", rep.dap <= DAP_IDEAL + EPS),
    ]


def image_rows(m):
    ch_min = min(m.entropy_r, m.entropy_g, m.entropy_b)
    return [
        ("Entropi citra terenkripsi", f"{m.entropy_cipher:.5f}", f">= {ENTROPY_MIN} (→ 8)", m.entropy_cipher >= ENTROPY_MIN),
        ("Entropi kanal R/G/B (terendah)", f"{ch_min:.5f}", f">= {ENTROPY_MIN}", ch_min >= ENTROPY_MIN),
        ("NPCR (%)", f"{m.npcr_percent:.4f}", f">= {NPCR_MIN} (ideal 99.61)", m.npcr_percent >= NPCR_MIN),
        ("UACI (%)", f"{m.uaci_percent:.4f}", f"{UACI_IDEAL} ± {UACI_TOL}", abs(m.uaci_percent - UACI_IDEAL) <= UACI_TOL),
        ("Histogram seragam (Chi-square)", f"{m.chi2_cipher:.2f}", f"< {CHI2_CRIT}", m.chi2_cipher < CHI2_CRIT),
        ("Dekripsi lossless (MSE)", f"{m.decrypt_mse:.6f}", "= 0", m.decrypt_mse == 0.0),
    ]


def to_df(rows):
    return pd.DataFrame(
        [{"Kriteria": r[0], "Nilai": r[1], "Target": r[2], "Status": mark(r[3])} for r in rows]
    )


def png_bytes(arr: np.ndarray) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="PNG")
    return buf.getvalue()


def hist_figure(img: np.ndarray, title: str):
    fig, ax = plt.subplots(figsize=(5, 2.6))
    for ch, col in enumerate(["#d62728", "#2ca02c", "#1f77b4"]):
        ax.hist(img[:, :, ch].ravel(), bins=256, range=(0, 255), color=col, alpha=0.55, histtype="stepfilled")
    ax.set_title(title, fontsize=10)
    ax.set_xlim(0, 255)
    ax.set_xlabel("Nilai piksel")
    ax.set_ylabel("Frekuensi")
    fig.tight_layout()
    return fig


def parse_hex(label: str, text: str, n_bytes: int = 16) -> bytes:
    text = text.strip().replace(" ", "")
    try:
        b = bytes.fromhex(text)
    except ValueError:
        raise ValueError(f"{label} harus berupa hex valid.")
    if len(b) != n_bytes:
        raise ValueError(f"{label} harus {n_bytes} byte ({n_bytes * 2} karakter hex), sekarang {len(b)} byte.")
    return b


sbox, rep_final, rep_aes = load_everything()

# ----------------------------- UI -----------------------------
st.markdown(
    """
<header class="app-header">
    <p class="eyebrow">UAS Kriptografi · AES-128 CBC</p>
    <h1>Konstruksi S-box 8-bit dan Enkripsi Citra</h1>
    <p class="description">
        S-box dibangun dengan optimasi hibrida algebra dan evolusi, lalu digunakan pada AES.
    </p>
</header>
    """,
    unsafe_allow_html=True,
)

tab1, tab2, tab3 = st.tabs(["S-box & Uji Kriteria", "Enkripsi Citra", "Tentang"])

# ============================ TAB 1 ============================
with tab1:
    st.subheader("S-box final (16×16)")
    fmt = st.radio("Format angka", ["Hex", "Desimal"], horizontal=True)
    grid = sbox.reshape(16, 16)
    if fmt == "Hex":
        df_grid = pd.DataFrame([[f"{v:02X}" for v in row] for row in grid])
        df_grid.index = [f"{r:X}0" for r in range(16)]
        df_grid.columns = [f"{c:X}" for c in range(16)]
    else:
        df_grid = pd.DataFrame(grid)
        df_grid.index = [16 * r for r in range(16)]
        df_grid.columns = list(range(16))
    st.dataframe(df_grid, width="stretch", height=600)
    st.download_button("Unduh S-box (CSV)", data=Path(BASE / "sbox_final_16x16.csv").read_bytes(),
                       file_name="sbox_final_16x16.csv", mime="text/csv")

    st.subheader("Hasil uji kriteria")
    rows_f, rows_a = sbox_rows(sbox, rep_final), sbox_rows(sc.AES_SBOX, rep_aes)
    n_ok = sum(r[3] for r in rows_f)
    wajib_ok = all(r[3] for r in rows_f[:2])
    c1, c2, c3 = st.columns(3)
    c1.metric("Kriteria wajib", "PASS" if wajib_ok else "FAIL")
    c2.metric("Target kekuatan lolos", f"{sum(r[3] for r in rows_f[2:])}/6")
    c3.metric("Total lolos", f"{n_ok}/8")

    comp = pd.DataFrame({
        "Kriteria": [r[0] for r in rows_f],
        "Target": [r[2] for r in rows_f],
        "S-box Final": [f"{r[1]}  {mark(r[3])}" for r in rows_f],
        "AES Asli": [f"{r[1]}  {mark(r[3])}" for r in rows_a],
    })
    st.dataframe(comp, width="stretch", hide_index=True)

    with st.expander("Metrik tambahan"):
        extra = pd.DataFrame({
            "Metrik": ["Max |Walsh|", "Max DDT", "SAC max deviasi", "Fixed point", "Opposite fixed point"],
            "S-box Final": [str(rep_final.max_walsh), str(rep_final.max_ddt), f"{rep_final.sac_max_dev:.5f}",
                            str(rep_final.fixed_points), str(rep_final.opposite_fixed_points)],
            "AES Asli": [str(rep_aes.max_walsh), str(rep_aes.max_ddt), f"{rep_aes.sac_max_dev:.5f}",
                         str(rep_aes.fixed_points), str(rep_aes.opposite_fixed_points)],
        })
        st.dataframe(extra, width="stretch", hide_index=True)

# ============================ TAB 2 ============================
with tab2:
    st.subheader("Enkripsi citra dengan AES-128 mode CBC")
    left, right = st.columns([1, 1])
    with left:
        src = st.radio("Sumber citra", ["Citra contoh", "Unggah sendiri"], horizontal=True)
        uploaded = None
        if src == "Unggah sendiri":
            uploaded = st.file_uploader("Pilih citra (PNG/JPG/BMP)", type=["png", "jpg", "jpeg", "bmp"])
        size = st.select_slider("Ukuran citra (piksel, persegi)", options=[128, 256, 384, 512], value=256,
                                help="Citra di-resize agar proses cepat.")
    with right:
        key_hex = st.text_input("Kunci AES-128 (32 hex)", "2b7e151628aed2a6abf7158809cf4f3c")
        iv_hex = st.text_input("IV CBC (32 hex)", "000102030405060708090a0b0c0d0e0f")
        use_sbox = st.selectbox("S-box yang dipakai", ["S-box Final (hasil konstruksi)", "AES Standar (pembanding)"])

    go = st.button("Enkripsi & Analisis", type="primary")

    if go:
        try:
            key = parse_hex("Kunci", key_hex)
            iv = parse_hex("IV", iv_hex)
            if src == "Unggah sendiri":
                if uploaded is None:
                    raise ValueError("Silakan unggah citra dulu.")
                pil = Image.open(uploaded).convert("RGB")
                name = uploaded.name
            else:
                pil = Image.open(BASE / "sample_astronaut.png").convert("RGB")
                name = "sample_astronaut.png"
            pil = pil.resize((size, size), Image.LANCZOS)
            img = np.array(pil, dtype=np.uint8)
            chosen = sbox if use_sbox.startswith("S-box Final") else sc.AES_SBOX
            with st.spinner("Mengenkripsi..."):
                m, cipher_img, dec_img = sc.analyze_image_encryption(img, chosen, use_sbox, name, key=key, iv=iv)
            st.session_state["result"] = (img, cipher_img, dec_img, m)
        except ValueError as e:
            st.error(str(e))

    if "result" in st.session_state:
        img, cipher_img, dec_img, m = st.session_state["result"]

        st.markdown("#### Citra")
        c1, c2, c3 = st.columns(3)
        c1.image(img, caption="Asli", width="stretch")
        c2.image(cipher_img, caption="Terenkripsi", width="stretch")
        c3.image(dec_img, caption="Terdekripsi", width="stretch")

        st.markdown("#### Histogram")
        h1, h2, h3 = st.columns(3)
        h1.pyplot(hist_figure(img, "Histogram citra asli"))
        h2.pyplot(hist_figure(cipher_img, "Histogram citra terenkripsi"))
        h3.pyplot(hist_figure(dec_img, "Histogram citra terdekripsi"))

        st.markdown("#### Metrik keamanan")
        rows = image_rows(m)
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Entropi", f"{m.entropy_cipher:.4f}", help="Ideal mendekati 8")
        k2.metric("NPCR", f"{m.npcr_percent:.3f}%", help="Ideal sekitar 99,6%")
        k3.metric("UACI", f"{m.uaci_percent:.3f}%", help="Ideal sekitar 33,46%")
        k4.metric("Lolos", f"{sum(r[3] for r in rows)}/{len(rows)}")
        st.dataframe(to_df(rows), width="stretch", hide_index=True)
        st.caption(f"Entropi citra asli: {m.entropy_plain:.4f} · Chi-square asli: {m.chi2_plain:.1f} · "
                   f"Waktu enkripsi: {m.encrypt_seconds:.3f} detik. "
                   "NPCR/UACI diuji dengan mengubah 1 bit pada piksel pertama (kunci & IV sama).")

        d1, d2 = st.columns(2)
        d1.download_button("Unduh citra terenkripsi (PNG)", png_bytes(cipher_img), "terenkripsi.png", "image/png")
        d2.download_button("Unduh citra terdekripsi (PNG)", png_bytes(dec_img), "terdekripsi.png", "image/png")

# ============================ TAB 3 ============================
with tab3:
    st.markdown(
        """
**Alur proyek**
1. S-box 8-bit dikonstruksi dengan algoritma optimasi (representasi permutasi → bijektif & balance terjamin).
2. S-box diuji: NL, SAC, BIC-NL, BIC-SAC, LAP, DAP, lalu dibandingkan dengan S-box AES asli.
3. AES-128 diimplementasikan dengan S-box custom (termasuk inverse S-box), mode **CBC** (bukan ECB).
4. Citra dienkripsi dan dianalisis: entropi, NPCR, UACI, histogram.

**Target**
| Kriteria | Target |
|---|---|
| Balance, Bijektif | Wajib |
| NL, BIC-NL | 112 |
| SAC, BIC-SAC | 0,5 |
| LAP | ideal 0,0625 |
| DAP | ideal 0,015625 |
| Entropi | mendekati 8 |
| NPCR | mendekati 100% (ideal ≈ 99,6%) |
| UACI | ≈ 33,46% |
| Histogram | rata/seragam |

Toleransi kelulusan yang dipakai aplikasi: SAC dan BIC-SAC ±0,01 · entropi ≥ 7,99 · NPCR ≥ 99,5% · UACI 33,46 ± 0,5 · chi-square < 293,25 (df=255, α=0,05).
        """
    )
