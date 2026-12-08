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

st.set_page_config(page_title="S-box ML + AES Image Encryption", page_icon=None, layout="wide")

st.markdown(
    """
<style>
    @import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Sans:wght@400;500;600&family=JetBrains+Mono:wght@400;500;600&display=swap');

    :root {
        --primary-color: #1E40AF;
        --background-color: #FFFFFF;
        --secondary-background-color: #F8FAFC;
        --text-color: #0F172A;
        --border-color: #E2E8F0;
        --muted-color: #475569;
        --sans-font: 'IBM Plex Sans', 'Segoe UI', sans-serif;
        --mono-font: 'JetBrains Mono', 'Cascadia Code', monospace;
    }

    html, body {
        background: #FFFFFF !important;
        color: #0F172A;
    }

    .stApp {
        color: #0F172A;
        background: #FFFFFF;
        font-family: var(--sans-font);
        font-variant-numeric: tabular-nums;
    }

    [data-testid="stAppViewContainer"],
    [data-testid="stMain"],
    [data-testid="stHeader"] {
        background: #FFFFFF;
    }

    [data-testid="stHeader"] {
        background: transparent;
    }

    .block-container {
        max-width: 1080px;
        padding: 2.25rem 2rem 3rem;
    }

    p, label, li, input, textarea, button, select {
        font-family: var(--sans-font);
        line-height: 1.6;
    }

    p, li, [data-testid="stCaptionContainer"] {
        color: #475569;
        line-height: 1.6;
    }

    h1, h2, h3, h4 {
        color: #0F172A;
        font-family: var(--sans-font);
        letter-spacing: -0.02em;
        line-height: 1.3;
    }

    h1 { font-size: 2.1rem; }
    h2 { font-size: 1.55rem; }
    h3 { font-size: 1.2rem; }

    [data-testid="stMarkdownContainer"] h3 {
        margin-top: 1.5rem;
        padding-bottom: 0.45rem;
        border-bottom: 1px solid #E2E8F0;
    }

    [data-testid="stTabs"] [data-baseweb="tab-list"] {
        gap: 0.4rem;
        border-bottom: 1px solid #E2E8F0;
    }

    [data-testid="stTabs"] [data-baseweb="tab"] {
        min-height: 3rem;
        padding: 0 1rem;
        color: #475569;
        font-family: var(--sans-font);
        font-weight: 500;
        transition: color 140ms ease;
    }

    [data-testid="stTabs"] [data-baseweb="tab"]:hover {
        color: #0F172A;
    }

    [data-testid="stTabs"] [data-baseweb="tab"][aria-selected="true"] {
        color: #1E40AF !important;
    }

    [data-testid="stTabs"] [data-baseweb="tab-highlight"] {
        background-color: #1E40AF !important;
    }

    [data-testid="stMetric"] {
        height: 100%;
        padding: 0.9rem 1rem;
        border: 1px solid #E2E8F0;
        border-radius: 10px;
        background: #F8FAFC;
        font-variant-numeric: tabular-nums;
    }

    [data-testid="stMetricLabel"] {
        color: #475569;
        font-family: var(--sans-font);
    }

    [data-testid="stMetricValue"],
    [data-testid="stMetricDelta"] {
        color: #0F172A;
        font-family: var(--mono-font);
        font-variant-numeric: tabular-nums;
    }

    [data-testid="stMarkdownContainer"] table {
        width: 100%;
        border: 1px solid #E2E8F0;
        border-collapse: separate;
        border-spacing: 0;
        border-radius: 9px;
        overflow: hidden;
        font-variant-numeric: tabular-nums;
    }

    [data-testid="stMarkdownContainer"] th,
    [data-testid="stMarkdownContainer"] td {
        padding: 0.65rem 0.8rem;
        border: 1px solid #E2E8F0;
        text-align: left;
    }

    [data-testid="stMarkdownContainer"] th {
        background: #F8FAFC;
        color: #0F172A;
        font-weight: 600;
    }

    [data-testid="stMarkdownContainer"] td {
        background: #FFFFFF;
        color: #0F172A;
    }

    [data-testid="stMarkdownContainer"] tbody tr:hover td {
        background: #F8FAFC;
    }

    .sbox-html-table th,
    .sbox-html-table td {
        text-align: center !important;
        font-family: var(--mono-font);
        font-variant-numeric: tabular-nums;
    }

    .sbox-html-table {
        min-width: 720px;
        table-layout: fixed;
    }

    .html-table-wrap:has(.sbox-html-table) {
        max-height: 600px;
        overflow: auto;
    }

    .sbox-html-table thead th {
        position: sticky;
        top: 0;
        z-index: 2;
    }

    .sbox-html-table tbody th:first-child {
        position: sticky;
        left: 0;
        z-index: 1;
        background: #F8FAFC !important;
    }

    .criteria-html-table td:not(:first-child),
    .metrics-html-table td:not(:first-child) {
        font-family: var(--mono-font);
        font-variant-numeric: tabular-nums;
    }

    .html-table-wrap {
        width: 100%;
        overflow-x: auto;
        border: 1px solid #E2E8F0;
        border-radius: 9px;
        background: #FFFFFF;
    }

    .html-table-wrap table {
        margin: 0;
    }

    .status-badge {
        display: inline-block;
        padding: 2px 8px;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 600;
        white-space: nowrap;
    }

    .status-pass {
        background: #DCFCE7;
        color: #166534;
    }

    .status-fail {
        background: #FEE2E2;
        color: #991B1B;
    }

    [data-testid="stExpander"] {
        border: 1px solid #E2E8F0;
        border-radius: 8px;
        background: #FFFFFF !important;
        color: #0F172A;
    }

    [data-testid="stExpander"] details {
        border-radius: 8px;
        background: #FFFFFF !important;
    }

    [data-testid="stExpander"] summary {
        border-radius: 8px;
        background: #F8FAFC !important;
        color: #0F172A !important;
        font-weight: 600;
    }

    [data-testid="stExpander"] summary:hover {
        background: #F1F5F9 !important;
        color: #1E40AF !important;
    }

    [data-testid="stExpander"] summary:focus {
        outline: 2px solid #1E40AF;
        outline-offset: -2px;
    }

    [data-testid="stExpander"] details[open] > summary {
        border-bottom: 1px solid #E2E8F0;
        border-radius: 8px 8px 0 0;
        background: #EFF6FF !important;
        color: #1E3A8A !important;
    }

    [data-testid="stExpander"] summary svg {
        fill: currentColor !important;
        color: inherit !important;
    }

    [data-testid="stExpander"] details > div {
        padding: 1rem 1.25rem;
        border-radius: 0 0 8px 8px;
        background: #FFFFFF !important;
    }

    .stMarkdown code:not(pre code),
    [data-testid="stMarkdownContainer"] code:not(pre code),
    li code:not(pre code),
    p code:not(pre code) {
        background-color: #F1F5F9 !important;
        color: #1E3A8A !important;
        border: 1px solid #E2E8F0 !important;
        border-radius: 4px !important;
        padding: 0.1rem 0.38rem !important;
        font-family: 'JetBrains Mono', monospace !important;
        font-size: 0.875em !important;
        font-weight: 500 !important;
    }

    [data-testid="stButton"] button,
    [data-testid="baseButton-primary"],
    [data-testid="stBaseButton-primary"] {
        min-height: 2.65rem;
        border-radius: 8px;
        font-family: var(--sans-font);
        font-weight: 600;
        border: none !important;
        background-color: #1E40AF !important;
        color: #FFFFFF !important;
        transition: background-color 140ms ease;
    }

    [data-testid="stButton"] button p,
    [data-testid="stButton"] button span,
    [data-testid="stButton"] button div,
    [data-testid="baseButton-primary"] p,
    [data-testid="baseButton-primary"] span,
    [data-testid="baseButton-primary"] div,
    [data-testid="stBaseButton-primary"] * {
        color: #FFFFFF !important;
        font-weight: 600;
    }

    [data-testid="stButton"] button:hover,
    [data-testid="baseButton-primary"]:hover,
    [data-testid="stBaseButton-primary"]:hover {
        background-color: #1D4ED8 !important;
    }

    [data-testid="stDownloadButton"] button,
    [data-testid="baseButton-secondary"],
    [data-testid="stBaseButton-secondary"] {
        background-color: #FFFFFF !important;
        color: #0F172A !important;
        border: 1px solid #CBD5E1 !important;
        border-radius: 8px;
        font-weight: 600;
    }

    [data-testid="stDownloadButton"] button *,
    [data-testid="baseButton-secondary"] *,
    [data-testid="stBaseButton-secondary"] * {
        color: #0F172A !important;
    }

    [data-testid="stDownloadButton"] button:hover,
    [data-testid="baseButton-secondary"]:hover,
    [data-testid="stBaseButton-secondary"]:hover {
        background-color: #F8FAFC !important;
    }

    [data-testid="stRadio"] input,
    [data-testid="stCheckbox"] input {
        accent-color: #1E40AF;
    }

    [data-testid="stRadio"] [data-baseweb="radio"] > div:first-child {
        background: #FFFFFF !important;
        border: 1.5px solid #94A3B8 !important;
    }

    [data-testid="stRadio"] [data-baseweb="radio"][aria-checked="true"] > div:first-child {
        border-color: #1E40AF !important;
    }

    [data-testid="stRadio"] [data-baseweb="radio"][aria-checked="true"] > div:first-child > div {
        background: #1E40AF !important;
    }

    [data-testid="stSlider"] [data-baseweb="slider"] > div > div {
        background-color: #1E40AF !important;
    }

    [data-testid="stSlider"] [role="slider"] {
        border-color: #1E40AF !important;
        background: #1E40AF !important;
        box-shadow: 0 0 0 2px #FFFFFF !important;
    }

    [data-testid="stSlider"] output,
    [data-testid="stSlider"] [data-testid="stMarkdownContainer"] {
        color: #1E40AF !important;
    }

    [data-baseweb="select"] > div {
        border: 1px solid #CBD5E1 !important;
        border-radius: 8px;
        background: #FFFFFF !important;
        color: #0F172A !important;
    }

    [data-baseweb="select"] > div * {
        color: #0F172A !important;
    }

    [data-baseweb="popover"] {
        border: 1px solid #CBD5E1 !important;
        background: #FFFFFF !important;
        color: #0F172A !important;
    }

    [role="listbox"] {
        border: 1px solid #CBD5E1 !important;
        background: #FFFFFF !important;
        color: #0F172A !important;
    }

    [role="option"] {
        background: #FFFFFF !important;
        color: #0F172A !important;
    }

    [role="option"]:hover,
    [role="option"][aria-selected="true"] {
        background: #F1F5F9 !important;
        color: #0F172A !important;
    }

    [data-baseweb="input"] > div,
    [data-baseweb="base-input"] {
        border: 1px solid #CBD5E1 !important;
        border-radius: 8px;
        background: #FFFFFF !important;
        color: #0F172A !important;
    }

    [data-baseweb="input"]:focus-within > div,
    [data-baseweb="base-input"]:focus-within {
        border-color: #1E40AF !important;
        box-shadow: 0 0 0 1px #1E40AF !important;
    }

    [data-testid="stTextInput"] input,
    [data-testid="stFileUploader"] section {
        border-color: #CBD5E1;
        border-radius: 8px;
        background: #FFFFFF;
        color: #0F172A;
        font-family: var(--mono-font);
    }

    [data-testid="stFileUploader"] button {
        border-color: #E2E8F0;
        background: #F8FAFC;
        color: #0F172A;
    }

    [data-testid="stColumn"]:has([data-testid="stRadio"]),
    [data-testid="stColumn"]:has([data-testid="stTextInput"]) {
        padding: 1rem;
        border: 1px solid #E2E8F0;
        border-radius: 10px;
        background: #F8FAFC;
    }

    [data-testid="stImage"] img {
        border: 1px solid #E2E8F0;
        border-radius: 8px;
    }

    .stMarkdown ol,
    .stMarkdown ul,
    [data-testid="stMarkdownContainer"] ol,
    [data-testid="stMarkdownContainer"] ul {
        margin: 0.4rem 0 0.75rem 0;
        padding-left: 1.5rem;
    }

    .stMarkdown ol,
    [data-testid="stMarkdownContainer"] ol {
        list-style-type: decimal;
    }

    .stMarkdown ol ol,
    [data-testid="stMarkdownContainer"] ol ol {
        margin-top: 0.3rem;
        padding-left: 1.35rem;
        list-style-type: lower-alpha;
    }

    .stMarkdown li,
    .stMarkdown ul li,
    [data-testid="stMarkdownContainer"] li {
        margin-bottom: 0.4rem;
        line-height: 1.6;
    }

    [data-testid="stHeaderActionElements"] {
        display: none !important;
    }

    #MainMenu,
    footer {
        visibility: hidden;
    }

    @media (max-width: 700px) {
        .block-container {
            padding: 1.25rem 1rem 2.5rem;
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
    rep_final = sc.evaluate_sbox(sbox, "Track 3: S-box Final")
    rep_aes = sc.evaluate_sbox(sc.AES_SBOX, "Referensi: AES Asli")
    extra_sboxes = sc.load_experiment_tracks(BASE)
    extra_reports = {}
    for label, sb in extra_sboxes.items():
        if label != "Track 3: Hibrid Aljabar":
            extra_reports[label] = (sb, sc.evaluate_sbox(sb, label))
    return sbox, rep_final, rep_aes, extra_reports


def mark(ok: bool) -> str:
    return "PASS" if ok else "FAIL"


def sbox_grid_df(sbox: np.ndarray, fmt: str) -> pd.DataFrame:
    grid = sbox.reshape(16, 16)
    if fmt == "Hex":
        df_grid = pd.DataFrame([[f"{v:02X}" for v in row] for row in grid])
        df_grid.index = [f"{r:X}0" for r in range(16)]
        df_grid.columns = [f"{c:X}" for c in range(16)]
    else:
        df_grid = pd.DataFrame(grid)
        df_grid.index = [16 * r for r in range(16)]
        df_grid.columns = list(range(16))
    return df_grid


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


def render_html_table(df, table_class: str, include_index: bool = False, status_badges: bool = False) -> None:
    html_table = df.to_html(index=include_index, border=0, classes=table_class, escape=True)
    if status_badges:
        html_table = html_table.replace("PASS", '<span class="status-badge status-pass">PASS</span>')
        html_table = html_table.replace("FAIL", '<span class="status-badge status-fail">FAIL</span>')
    st.markdown(f'<div class="html-table-wrap">{html_table}</div>', unsafe_allow_html=True)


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


sbox, rep_final, rep_aes, extra_reports = load_everything()

# ----------------------------- UI -----------------------------
st.title("Konstruksi S-box 8-bit: Aljabar vs. Non-Aljabar + Enkripsi Citra AES-128 (CBC)")
st.caption(
    "UAS Kriptografi · Kerangka 1 Referensi + 3 Track: membandingkan batas atas aljabar GF(2^8) (NL = 112) "
    "terhadap optimasi non-aljabar murni (Metaheuristik & Machine Learning) serta konstruksi Hibrid non-AES."
)

tab1, tab2, tab3 = st.tabs(["S-box & Uji Kriteria", "Enkripsi Citra", "Tentang"])

# ============================ TAB 1 ============================
with tab1:
    track_options = {
        label: (sb_extra, rep_extra)
        for label, (sb_extra, rep_extra) in extra_reports.items()
    }
    track3_label = "Track 3: Hibrid Aljabar (S-box Final)"
    track_options[track3_label] = (sbox, rep_final)

    st.subheader("S-box 16×16")
    selected_track = st.selectbox(
        "Pilih track S-box",
        list(track_options),
        index=list(track_options).index(track3_label),
    )
    selected_sbox, selected_report = track_options[selected_track]
    fmt = st.radio("Format angka", ["Hex", "Desimal"], horizontal=True)
    st.caption(
        f"NL: {selected_report.nl_min} · SAC: {selected_report.sac_mean:.5f} · "
        f"BIC-NL: {selected_report.bic_nl} · DAP: {selected_report.dap:.6f}"
    )
    render_html_table(sbox_grid_df(selected_sbox, fmt), "sbox-html-table", include_index=True)
    csv_data = pd.DataFrame(selected_sbox.reshape(16, 16)).to_csv(index=False, header=False).encode("utf-8")
    csv_filenames = {
        "Track 1: Pure Metaheuristik": "track1_pure_metaheuristik_sbox_16x16.csv",
        "Track 2: Pure ML": "track2_pure_ml_sbox_16x16.csv",
        track3_label: "sbox_final_16x16.csv",
    }
    st.download_button(
        "Unduh S-box (CSV)",
        data=csv_data,
        file_name=csv_filenames[selected_track],
        mime="text/csv",
    )

    st.subheader("Hasil uji kriteria")
    rows_f, rows_a = sbox_rows(sbox, rep_final), sbox_rows(sc.AES_SBOX, rep_aes)
    n_ok = sum(r[3] for r in rows_f)
    wajib_ok = all(r[3] for r in rows_f[:2])
    c1, c2, c3 = st.columns(3)
    c1.metric("Kriteria wajib (Track 3)", "PASS" if wajib_ok else "FAIL")
    c2.metric("Target kekuatan lolos (Track 3)", f"{sum(r[3] for r in rows_f[2:])}/6")
    c3.metric("Total lolos (Track 3)", f"{n_ok}/8")

    comp_cols = {
        "Kriteria": [r[0] for r in rows_f],
        "Target": [r[2] for r in rows_f],
        "Referensi: AES Asli": [f"{r[1]}  {mark(r[3])}" for r in rows_a],
    }
    for label, (sb_extra, rep_extra) in extra_reports.items():
        rows_ex = sbox_rows(sb_extra, rep_extra)
        comp_cols[label] = [f"{r[1]}  {mark(r[3])}" for r in rows_ex]
    comp_cols["Track 3: S-box Final"] = [f"{r[1]}  {mark(r[3])}" for r in rows_f]

    comp = pd.DataFrame(comp_cols)
    render_html_table(comp, "criteria-html-table", status_badges=True)

    with st.expander("Metrik tambahan"):
        extra_cols = {
            "Metrik": ["Max |Walsh|", "Max DDT", "SAC max deviasi", "Fixed point", "Opposite fixed point"],
            "Referensi: AES Asli": [
                str(rep_aes.max_walsh), str(rep_aes.max_ddt), f"{rep_aes.sac_max_dev:.5f}",
                str(rep_aes.fixed_points), str(rep_aes.opposite_fixed_points),
            ],
        }
        for label, (_, rep_extra) in extra_reports.items():
            extra_cols[label] = [
                str(rep_extra.max_walsh), str(rep_extra.max_ddt), f"{rep_extra.sac_max_dev:.5f}",
                str(rep_extra.fixed_points), str(rep_extra.opposite_fixed_points),
            ]
        extra_cols["Track 3: S-box Final"] = [
            str(rep_final.max_walsh), str(rep_final.max_ddt), f"{rep_final.sac_max_dev:.5f}",
            str(rep_final.fixed_points), str(rep_final.opposite_fixed_points),
        ]
        extra = pd.DataFrame(extra_cols)
        render_html_table(extra, "metrics-html-table")

# ============================ TAB 2 ============================
with tab2:
    st.subheader("Enkripsi citra dengan AES-128 mode CBC")
    sbox_options = {
        "Track 3: S-box Final (Hibrid GF(2^8) EA)": sbox,
        "Referensi: AES Standar (0x11B)": sc.AES_SBOX,
    }
    for label, (sb_extra, _) in extra_reports.items():
        sbox_options[label] = sb_extra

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
        use_sbox = st.selectbox("S-box yang dipakai", list(sbox_options.keys()))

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
            chosen = sbox_options[use_sbox]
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
        render_html_table(to_df(rows), "metrics-html-table", status_badges=True)
        st.caption(f"Entropi citra asli: {m.entropy_plain:.4f} · Chi-square asli: {m.chi2_plain:.1f} · "
                   f"Waktu enkripsi: {m.encrypt_seconds:.3f} detik. "
                   "NPCR/UACI diuji dengan mengubah 1 bit pada piksel pertama (kunci & IV sama).")

        d1, d2 = st.columns(2)
        d1.download_button("Unduh citra terenkripsi (PNG)", png_bytes(cipher_img), "terenkripsi.png", "image/png")
        d2.download_button("Unduh citra terdekripsi (PNG)", png_bytes(dec_img), "terdekripsi.png", "image/png")

# ============================ TAB 3 ============================
with tab3:
    st.header("Penjelasan Metode")
    st.write(
        "Halaman ini menjelaskan tesis eksperimen (1 Referensi + 3 Track), algoritma konstruksi S-box pada "
        "masing-masing jalur, metrik uji kriptografi, integrasi ke AES-128, serta analisis enkripsi citra."
    )

    # ---------------------------------------------------------------- 1
    with st.expander("1. Gambaran umum dan kerangka 1 Referensi + 3 Track", expanded=True):
        st.markdown(
            """
Tujuan eksperimen adalah **membuktikan mengapa konstruksi aljabar GF(2⁸)** (invers perkalian + transformasi affine,
yang mencapai batas atas teori `NL = 112`) masih menjadi standar acuan yang belum tertandingi, sekaligus menguji secara
empiris metode **non-aljabar murni** (metaheuristik murni dan Machine Learning murni) maupun **hibrid aljabar + optimasi**.

Alur kerja eksperimen terdiri dari lima tahap:
            """
        )
        st.code(
            "1. Konstruksi S-box   : hasilkan permutasi 0-255 pada 3 track (Metaheuristik, ML, Hibrid)\n"
            "2. Pengujian S-box    : ukur Balance, Bijektif, NL, SAC, BIC-NL, BIC-SAC, LAP, DAP\n"
            "3. Perbandingan tesis : bandingkan gap NL non-aljabar (NL < 112) vs aljabar/hibrid (NL = 112)\n"
            "4. AES-128 custom     : pasang S-box (dan inverse-nya) pada AES-128 mode CBC\n"
            "5. Analisis citra     : enkripsi citra, lalu ukur entropi, NPCR, UACI, chi-square",
            language="text",
        )
        st.markdown(
            """
Empat konfigurasi yang dibandingkan:

| Konfigurasi | Sifat Aljabar | Metode / Algoritma | Target NL |
|---|---|---|---|
| **Referensi Aljabar (Baseline)** | Invers `GF(2⁸)` (`0x11B`) + affine AES | Konstruksi standar NIST FIPS 197 | `112` (gold standard) |
| **Track 1 — Pure Metaheuristik** | Tanpa aljabar (`256!` permutasi) | `MCGA-SA + UCB1` (*Memetic Chaotic GA + SA + Bandit*) | Eksplorasi murni (`< 112`) |
| **Track 2 — Pure Machine Learning** | Tanpa aljabar (`256!` permutasi) | `PermutationPolicyNet` (Gumbel-Sinkhorn + Walsh/SAC + REINFORCE) | Eksplorasi neural (`< 112`) |
| **Track 3 — Hibrid Aljabar + Metaheuristik** | `GF(2⁸)` Extended Affine (`!= 0x11B`) | `CGWO-SA + UCB1` (*Chaotic Grey Wolf + SA + Bandit*) | `112` (dijamin aljabar) |
            """
        )

    # ---------------------------------------------------------------- 2
    with st.expander("2. Apa itu S-box dan kenapa penting?"):
        st.markdown(
            """
**S-box (substitution box)** adalah tabel pengganti byte. Di AES, setiap byte data diganti dengan isi tabel
pada posisi yang ditunjuk oleh nilai byte itu. Contoh: byte `0xAB` dibaca sebagai **baris A, kolom B** pada
tabel 16×16, dan nilai yang ada di sana menjadi penggantinya.

S-box adalah **satu-satunya komponen non-linear** dalam AES. Komponen lain (ShiftRows, MixColumns,
AddRoundKey) bersifat linear, sehingga kalau S-box lemah, seluruh cipher ikut lemah terhadap
**kriptanalisis linear** dan **diferensial**. Karena itu S-box harus:

1. tidak mudah didekati dengan fungsi linear (nonlinearity tinggi),
2. mengacak hubungan input-output (avalanche baik),
3. tidak membocorkan pola selisih input-output (DAP kecil).

Aplikasi ini memakai S-box berukuran 8×8: 8 bit masuk (0-255) dan 8 bit keluar (0-255).
            """
        )

    # ---------------------------------------------------------------- 3
    with st.expander("3. Kriteria S-box dan cara mengujinya"):
        st.markdown("#### Syarat wajib")
        st.markdown(
            """
**Bijektif.** Setiap angka 0-255 muncul tepat satu kali. Cara uji: urutkan seluruh isi S-box, hasilnya harus sama
dengan barisan 0, 1, 2, ..., 255. Bijektif diperlukan agar S-box punya inverse untuk dekripsi.

**Balance.** Untuk setiap bit output (ada 8), jumlah nilai 1 harus 128 dan jumlah nilai 0 harus 128.
Cara uji: hitung jumlah bit 1 pada tiap posisi bit di seluruh 256 entri. Catatan: jika S-box adalah permutasi
lengkap 0-255, balance terpenuhi otomatis, sebab setengah dari angka 0-255 pasti punya bit tertentu bernilai 1.
Itulah alasan ketiga track memakai representasi yang menjamin permutasi.
            """
        )
        st.markdown("#### Target kekuatan")
        st.markdown(
            """
**Nonlinearity (NL), target 112.** Mengukur seberapa jauh S-box dari fungsi linear. Setiap kombinasi bit output
(ada 255 kombinasi tak-nol) diperlakukan sebagai fungsi Boolean 8 variabel, lalu dihitung
**transformasi Walsh-Hadamard** (dengan algoritma FWHT cepat). Nilai NL diambil dari kombinasi yang terburuk:
            """
        )
        st.latex(r"NL = 128 - \frac{\max |W|}{2}")
        st.markdown(
            """
Semakin kecil puncak spektrum Walsh, semakin besar NL. Untuk S-box 8-bit yang bijektif, NL terbaik
yang dikenal adalah **112**, yaitu saat puncaknya 32. AES sendiri berada di nilai ini.

**SAC (Strict Avalanche Criterion), target 0,5.** Jika satu bit input dibalik, setiap bit output harus
berubah dengan peluang 50%. Cara uji: untuk tiap bit input (8) dan tiap bit output (8), hitung berapa kali
bit output berubah dari 256 kemungkinan input. Hasilnya matriks 8×8; SAC adalah rata-rata 64 nilainya.

**BIC-NL, target 112.** *Bit Independence Criterion*: bit-bit output harus saling bebas. Uji dengan mengambil
setiap pasangan bit output (28 pasangan), meng-XOR-kan keduanya menjadi satu fungsi Boolean, lalu menghitung
NL fungsi itu. BIC-NL adalah nilai terkecil dari semua pasangan.

**BIC-SAC, target 0,5.** Sama seperti di atas, tetapi yang dihitung adalah SAC dari hasil XOR tiap pasangan
bit output.

**LAP (Linear Approximation Probability), ideal 0,0625.** Peluang terbaik bagi penyerang untuk mendekati
S-box dengan hubungan linear. Dihitung dari puncak spektrum Walsh:
            """
        )
        st.latex(r"LAP = \frac{\max |W|}{512}")
        st.markdown("Untuk puncak 32 diperoleh 32/512 = 0,0625. Semakin kecil semakin baik.")
        st.markdown(
            """
**DAP (Differential Approximation Probability), ideal 0,015625.** Peluang terbaik bagi penyerang
menebak selisih output dari selisih input. Pertama dibuat tabel selisih (*Difference Distribution Table*):
            """
        )
        st.latex(r"DDT(\Delta x, \Delta y) = \#\{x : S(x) \oplus S(x \oplus \Delta x) = \Delta y\}")
        st.latex(r"DAP = \frac{\max_{\Delta x \neq 0,\, \Delta y} DDT(\Delta x, \Delta y)}{256}")
        st.markdown("Nilai terbaik untuk S-box 8-bit bijektif adalah entri terbesar 4, sehingga DAP = 4/256 = 0,015625.")

    # ---------------------------------------------------------------- 4
    with st.expander("4. Track 1: Pure Metaheuristik (Tanpa Aljabar — MCGA-SA + UCB1)"):
        st.markdown(
            """
Pada track ini S-box langsung dicari di ruang semua permutasi 0-255. Bijektif dan balance terjamin karena
setiap kandidat selalu berupa permutasi: operator perubahan hanya menukar atau membalik posisi, tidak pernah
mengubah nilainya.

**Langkah algoritma**

1. **Inisialisasi populasi kacau.** Dibuat 8 permutasi awal. Tiap permutasi dihasilkan dari barisan
   *peta logistik* (r = 3,999) dengan 50 iterasi pemanasan, lalu 256 nilainya diurutkan (`argsort`) sehingga
   menjadi permutasi 0-255. Benih awal yang berbeda membuat populasi awal beragam.
2. **Hitung biaya (cost) tiap permutasi.** Semakin kecil semakin baik:
            """
        )
        st.latex(
            r"cost = \frac{WHS}{5\times10^{6}} + 1{,}25\,\max|W| + 0{,}45\,\max DDT "
            r"+ 35\,|SAC - 0{,}5| + 10\,SAC_{rms}"
        )
        st.markdown(
            """
   *WHS* adalah ukuran sebaran spektrum Walsh (jumlah pangkat tiga selisih puncak terhadap nilai acuan).
   Suku `max|W|` langsung mendorong NL naik, `max DDT` menekan DAP, dan suku SAC menjaga avalanche.
3. **Ulangi 12.000 langkah:**
   1. **Pilih individu.** Dengan peluang 65% diambil individu terbaik, selebihnya individu acak.
   2. **Pilih operator dengan UCB1.** *Multi-armed bandit* UCB1 memilih satu dari empat operator
      (tukar 2 posisi, putar 3 posisi, dua tukar sekaligus, atau balik segmen pendek 3-6 elemen). Operator yang
      sering menurunkan biaya akan lebih sering dipilih, tetapi operator lain tetap dicoba (eksplorasi).
   3. **Buat kandidat** dengan operator itu, lalu hitung biayanya.
   4. **Aturan penerimaan Simulated Annealing.** Kandidat yang lebih baik selalu diterima. Kandidat yang lebih
      buruk diterima dengan peluang e^(-Δ/T), supaya pencarian bisa keluar dari jebakan optimum lokal.
   5. **Jadwal suhu.** Suhu T turun bertahap dari 0,85 ke 0,002. Setiap sepertiga proses, suhu dinaikkan lagi
      (reheating) dan anggota populasi terburuk diganti dengan hasil mutasi dari S-box ber-NL terbaik.
4. **Pilih hasil akhir.** Selama proses disimpan dua calon: S-box dengan biaya terkecil dan S-box dengan NL
   tertinggi. Yang dipakai adalah calon dengan NL lebih tinggi.

**Hasil dan keterbatasannya.** Track 1 menghasilkan S-box yang valid (bijektif, balance, SAC baik), tetapi NL-nya
berhenti di sekitar 100, belum mencapai 112. Ruang permutasi sangat besar (256!) dan tidak punya struktur yang
bisa dimanfaatkan, sehingga mencari S-box ber-NL setinggi AES hanya dengan pencarian acak terarah sangat sulit.
            """
        )

    # ---------------------------------------------------------------- 5
    with st.expander("5. Track 2: Pure Machine Learning (Tanpa Aljabar — Gumbel-Sinkhorn Policy)"):
        st.markdown(
            """
Track 2 menguji apakah model **Deep Learning / Reinforcement Learning** yang dilatih dengan gradien kontinu
mampu menemukan S-box dengan `NL = 112` tanpa menggunakan struktur aljabar sama sekali (tanpa polinomial `GF(2⁸)`,
tanpa invers perkalian, dan tanpa matriks affine).

**Arsitektur dan mekanisme pelatihan**

1. **Jaringan kebijakan (`PermutationPolicyNet`).** Menggabungkan fitur biner 8-bit input `x` dengan *embedding*
   terpelajari melalui MLP berlapis (*LayerNorm + GELU*) dan *residual logits* untuk memprediksi matriks skor
   penugasan `Z` berukuran `256 x 256`.
2. **Relaksasi Gumbel-Sinkhorn.** Setiap epoch mengambil sampel *Gumbel noise* pada `Z / tau` dan melakukan
   normalisasi Sinkhorn domain-log agar diperoleh matriks *doubly-stochastic* `P` yang terdiferensiasi.
3. **Spektrum Walsh & SAC terdiferensiasi.** Menggunakan matriks Hadamard `H` (`256 x 256`) dan matriks paritas
   komponen linear `B`, spektrum Walsh ekspektasi dihitung langsung di GPU melalui perkalian matriks:
            """
        )
        st.latex(r"W = H \cdot (P \cdot B)")
        st.markdown(
            """
   Model meminimalkan gabungan *smooth max* `|W|` (LogSumExp), penalti puncak spektral orde ke-4, dan deviasi SAC
   terdiferensiasi di seluruh pasangan bit input-output.
4. **Proyeksi bijektif Hungarian & umpan balik REINFORCE.** Sekali per epoch, matriks logit diproyeksikan ke
   permutasi diskret eksak menggunakan `scipy.optimize.linear_sum_assignment` sehingga **bijektif dan balance 100%
   terjamin**. Sinyal keuntungan diskret (*advantage*) dari biaya kriptografi eksak turut disuntikkan melalui gradien
   kebijakan REINFORCE.

**Hasil dan keterbatasannya.** Meski meminimalkan spektrum Walsh secara terdiferensiasi, jaringan saraf tetap
terjebak pada optimum lokal di lanskap diskret `256!` (`NL < 112`, tipikal `94-102`). Hal ini memperkuat temuan bahwa
performa `NL = 112` sulit dicapai oleh optimasi berbasis gradien maupun metaheuristik tanpa struktur aljabar.
            """
        )

    # ---------------------------------------------------------------- 6
    with st.expander("6. Track 3: Hibrid Aljabar + Metaheuristik (S-box Final)"):
        st.markdown(
            """
Track 3 tidak mencari secara acak di ruang `256!`, melainkan di dalam **keluarga S-box yang dibangun dari
fungsi invers pada medan GF(2⁸)** lalu dioptimasi parameternya menggunakan metaheuristik. Keluarga ini dikenal
memiliki nonlinearity dan sifat diferensial optimal. Bentuk S-box-nya:
            """
        )
        st.latex(r"S(x) = A \cdot \mathrm{inv}(B \cdot x \oplus d) \oplus c")
        st.markdown(
            """
Parameter yang dioptimasi:

1. **Polinomial irreducible** derajat 8 yang mendefinisikan medan GF(2⁸). Ada 30 polinomial seperti itu;
   polinomial AES (0x11B) dikecualikan sehingga tersisa 29 pilihan, agar hasilnya tidak sekadar menyalin AES.
2. **Matriks A dan B**, masing-masing matriks biner 8×8 yang dapat dibalik (invertible).
3. **Vektor konstanta c dan d**, masing-masing 8 bit.

`inv(y)` adalah invers perkalian di GF(2⁸) (dihitung sebagai y^254, dan 0 dipetakan ke 0).

**Kenapa pasti bijektif.** Fungsi invers adalah permutasi, matriks A dan B dapat dibalik, dan XOR dengan konstanta
juga permutasi. Komposisi dari semuanya tetap permutasi, sehingga bijektif dan balance terjamin tanpa perlu dicek
ulang pada tiap kandidat.

**Fungsi tujuan.** Karena NL, LAP, dan DAP sudah sangat baik dari struktur invers, optimasi difokuskan menyetel
sifat avalanche dan menghindari titik tetap:
            """
        )
        st.latex(
            r"cost = 120|SAC-0{,}5| + 25\,SAC_{rms} + 15\,SAC_{max} + 120|BICSAC-0{,}5| "
            r"+ 25\,BICSAC_{rms} + 10\,BICSAC_{max} + 2\,(FP + OFP)"
        )
        st.markdown(
            """
*FP* dan *OFP* adalah jumlah *fixed point* (S(x) = x) dan *opposite fixed point* (S(x) = x dengan semua bit dibalik).

**Algoritma pencarian: Chaotic Grey Wolf Optimizer (CGWO) + SA + UCB1**

1. **Inisialisasi 24 "serigala".** Tiap serigala adalah satu set parameter (polinomial, A, B, c, d).
   Pemilihan polinomial memakai peta kacau *tent map*; matriks A dan B dibuat dari operasi baris elementer acak
   (tukar baris atau tambah baris ke baris lain), yang menjaga matriks tetap dapat dibalik.
2. **Tentukan pemimpin.** Tiga serigala berbiaya terkecil menjadi **alpha, beta, delta**.
3. **Ulangi 220 iterasi:**
   1. Faktor eksplorasi `a` turun dari 2 ke 0 dan dimodulasi tent map. Semakin kecil `a`, semakin halus
      perubahannya (jumlah operasi baris per langkah turun dari 3 ke 1).
   2. Setiap serigala bergerak mendekati pemimpin (alpha 55%, beta 30%, delta 15%) atau mengubah dirinya sendiri.
   3. **UCB1 memilih satu dari enam operator:** ubah A, ubah B, balik satu bit pada c atau d, acak c atau d
      disertai ubah A, ganti polinomial, atau ubah A dan B dan c sekaligus.
   4. Kandidat menggantikan serigala itu hanya jika biayanya lebih kecil.
   5. Setiap 10 iterasi, alpha diperhalus dengan **Simulated Annealing** lokal (suhu 0,08 turun ke 0,0005);
      pada iterasi terakhir diperhalus 500 langkah.
4. **Hasil akhir** adalah S-box dari parameter alpha terbaik.

**Catatan penting.** S-box Track 3 ekuivalen secara affine dengan fungsi invers yang menjadi dasar S-box AES,
tetapi menggunakan polinomial irreducible non-AES (`!= 0x11B`) dan matriks affine hasil optimasi. Karena itu NL, LAP,
dan DAP tetap optimal seperti AES (`112`, `0,0625`, `0,015625`), sedangkan SAC, BIC-SAC, dan penghapusan titik tetap
dioptimalkan secara aktif.
            """
        )

    # ---------------------------------------------------------------- 7
    with st.expander("7. Sintesis empiris dan cara memilih S-box final"):
        st.markdown(
            """
Setiap S-box diuji dengan delapan kriteria kriptografi. Pemilihan S-box final mengikuti urutan prioritas:

1. kedua syarat wajib (Balance dan Bijektif) terpenuhi,
2. jumlah kriteria yang lolos paling banyak,
3. NL tertinggi, lalu BIC-NL tertinggi,
4. DAP terkecil,
5. SAC dan BIC-SAC paling dekat ke 0,5.

**Kesimpulan tesis empiris:**

1. **Aljabar `GF(2⁸)` tetap menjadi standar acuan emas (`NL = 112`).**
2. **Kedua track non-aljabar (Track 1 Metaheuristik Murni dan Track 2 ML Murni) belum mencapai `NL = 112`** akibat
   lanskap pencarian `256!` yang sangat kasar dan banyaknya optimum lokal spektral.
3. **Track 3 (Hibrid Aljabar + Metaheuristik) terpilih sebagai S-box final** karena mempertahankan `NL = 112`,
   `LAP = 0,0625`, dan `DAP = 0,015625` sambil menghasilkan S-box baru non-AES dengan sifat avalanche baik.
4. **Metrik citra CBC saja tidak cukup menilai S-box.** Karena difusi mode CBC dan 10 putaran AES, S-box dengan NL
   lebih rendah tetap menghasilkan entropi ~7,999, NPCR ~99,6%, dan UACI ~33,46%. Oleh karena itu, evaluasi aljabar
   dan spektral (`NL`, `LAP`, `DAP`, `BIC-NL`) wajib digunakan untuk membedakan kekuatan kriptografi inti S-box.
            """
        )

    # ---------------------------------------------------------------- 8
    with st.expander("8. AES-128 dengan S-box custom"):
        st.markdown(
            """
AES-128 memproses data per blok 16 byte dalam **10 putaran**. S-box custom dipasang di dua tempat:

1. **SubBytes** pada enkripsi memakai S-box hasil konstruksi.
2. **Key expansion** (pembentukan kunci tiap putaran) juga memakai S-box yang sama pada langkah SubWord.
3. **InvSubBytes** pada dekripsi memakai **inverse S-box**, yaitu tabel yang memenuhi `inv[S[x]] = x`.
   Inverse hanya bisa dibuat jika S-box bijektif.

Komponen lain tidak diubah: ShiftRows, MixColumns (perkalian di GF(2⁸) dengan polinomial 0x11B), dan AddRoundKey.

**Validasi implementasi.** Dengan S-box AES asli, implementasi ini menghasilkan ciphertext yang sama dengan
vektor uji resmi NIST FIPS 197 Appendix B. Itu membuktikan struktur putaran AES-nya benar, sehingga perbedaan hasil
hanya berasal dari S-box.

**Mode operasi CBC (bukan ECB).** Pada ECB, blok plaintext yang sama menghasilkan ciphertext yang sama, sehingga
pola gambar tetap terlihat. Pada CBC, setiap blok di-XOR dengan ciphertext blok sebelumnya sebelum dienkripsi:
            """
        )
        st.latex(r"C_i = E_K(P_i \oplus C_{i-1}), \qquad C_0 = IV")
        st.markdown(
            """
Data diberi *padding* PKCS#7 agar panjangnya kelipatan 16 byte. Mode CTR juga tersedia pada implementasi,
tetapi aplikasi memakai CBC karena uji NPCR/UACI membutuhkan sifat difusi CBC.
            """
        )

    # ---------------------------------------------------------------- 9
    with st.expander("9. Enkripsi citra dan metrik analisisnya"):
        st.markdown(
            """
**Proses enkripsi.** Citra diubah menjadi RGB 8-bit, lalu seluruh pikselnya dibaca sebagai deretan byte dan
dienkripsi dengan AES-128 CBC. Ciphertext (tanpa blok padding) disusun kembali menjadi citra berukuran sama.
Dekripsi dilakukan untuk memastikan citra kembali **persis** seperti aslinya.

**Entropi Shannon (target mendekati 8).** Mengukur keacakan sebaran nilai piksel.
            """
        )
        st.latex(r"H = -\sum_{i=0}^{255} p_i \log_2 p_i")
        st.markdown(
            """
Citra yang benar-benar acak 8-bit memiliki entropi 8. Citra asli biasanya jauh di bawahnya (sekitar 7,5 pada citra contoh).

**NPCR dan UACI (uji serangan diferensial).** Satu bit pada piksel pertama citra asli diubah, kedua citra
dienkripsi dengan kunci dan IV yang sama, lalu dua ciphertext dibandingkan:
            """
        )
        st.latex(r"NPCR = \frac{1}{N}\sum D(i) \times 100\%, \quad D(i) = 1 \text{ jika } C_1(i) \neq C_2(i)")
        st.latex(r"UACI = \frac{1}{N}\sum \frac{|C_1(i) - C_2(i)|}{255} \times 100\%")
        st.markdown(
            """
1. **NPCR** menghitung persentase byte yang berbeda. Untuk cipher acak yang ideal nilainya 255/256 = **99,609%**.
2. **UACI** menghitung rata-rata besar selisih. Untuk cipher acak yang ideal nilainya **33,4635%**.

Pada CBC, perubahan satu bit pada blok pertama merambat ke seluruh blok sesudahnya, sehingga nilai NPCR dan UACI
dapat mendekati ideal.

**Uji histogram (Chi-square).** Histogram 256 bin dari citra terenkripsi harus rata. Dihitung statistik
            """
        )
        st.latex(r"\chi^2 = \sum_{i=0}^{255} \frac{(O_i - E)^2}{E}, \qquad E = \frac{N}{256}")
        st.markdown(
            """
Dengan derajat bebas 255 dan taraf signifikansi 0,05, batas kritisnya 293,25. Nilai di bawah batas itu
berarti histogram dianggap seragam.

**Dekripsi lossless.** Selisih kuadrat rata-rata (MSE) antara citra asli dan hasil dekripsi harus tepat 0.
            """
        )

    # ---------------------------------------------------------------- 10
    with st.expander("10. Toleransi kelulusan dan batasan"):
        st.markdown(
            """
**Ambang yang dipakai aplikasi** (soal hanya menyebut "mendekati", jadi toleransi ditetapkan oleh tim):

| Kriteria | Dinyatakan PASS jika |
|---|---|
| Balance, Bijektif | terpenuhi penuh |
| NL, BIC-NL | ≥ 112 |
| SAC, BIC-SAC | 0,5 ± 0,01 |
| LAP | ≤ 0,0625 |
| DAP | ≤ 0,015625 |
| Entropi | ≥ 7,99 |
| NPCR | ≥ 99,5% |
| UACI | 33,46 ± 0,5% |
| Histogram | chi-square < 293,25 |
| Dekripsi | MSE = 0 |

**Batasan yang perlu diketahui**

1. Track 1 (Pure Metaheuristik) dan Track 2 (Pure ML) belum mencapai `NL = 112` karena pencarian tanpa struktur aljabar.
2. S-box Track 3 setara dengan AES pada NL, LAP, dan DAP karena berbasis fungsi invers `GF(2⁸)` (dengan polinomial non-AES).
3. Hasil metrik citra bergantung pada citra yang diuji, sehingga angka akan sedikit berbeda untuk citra lain.
4. Eksperimen memakai `seed = 42` sehingga hasilnya dapat diulang.
5. Ini implementasi akademik untuk pembelajaran. Implementasi berbasis tabel seperti ini belum dirancang tahan
   terhadap serangan *side-channel* (misalnya timing), jadi tidak untuk dipakai mengamankan data sungguhan.
            """
        )

    with st.expander("11. Analisis Empiris & Kesimpulan Tesis", expanded=False):
        st.markdown(
            r"""
Bagian ini merangkum temuan utama dari perbandingan empiris tiga jalur konstruksi S-Box dan evaluasi enkripsi citra AES-128 CBC.

1. **Mengapa Track Non-Aljabar Murni (Track 1 & Track 2) Gagal Mencapai NL = 112**
   1. **Ruang pencarian $256! \approx 8.58 \times 10^{506}$ yang ekstrem dan kasar:** Fungsi objektif berbasis spektrum Walsh-Hadamard ($NL = 128 - \frac{1}{2}\max|W|$) dan tabel selisih ($DDT$) bersifat sangat tidak mulus (*rugged*) terhadap pertukaran entri permutasi: menukar hanya dua elemen $S(i) \leftrightarrow S(j)$ dapat mengubah seluruh koefisien Walsh di 255 komponen secara global.
   2. **Keterbatasan Pure Metaheuristik (Track 1, `MCGA-SA + UCB1`):** Pencarian lokal berbasis permutasi dan *simulated annealing* cepat konvergen menuju $NL \approx 100$ namun terjebak pada dataran optimum lokal spektral karena tidak adanya operator yang menjaga invarian aljabar.
   3. **Keterbatasan Pure Machine Learning (Track 2, `Gumbel-Sinkhorn + REINFORCE`):** Meskipun jaringan saraf memanfaatkan GPU untuk mengevaluasi spektrum Walsh terdiferensiasi ($W = H(PB)$) dan gradien kebijakan kontinu secara paralel, proyeksi diskret ke permutasi eksak (*Hungarian algorithm*) memperlihatkan kesenjangan diskret-kontinu: kebijakan neural umumnya berhenti pada $NL \approx 94\text{--}100$ tanpa mampu menemukan struktur invers medan hingga secara *zero-shot*.

2. **Mengapa Konstruksi Aljabar GF(2^8) Tetap Menjadi Gold Standard & Keunggulan Track 3 (Hibrid)**
   1. **Jaminan Teoretis Invers $GF(2^8)$:** Pemetaan $y \mapsto y^{-1}$ di $GF(2^8)$ secara matematis menjamin derajat aljabar maksimal ($7$), uniformitas diferensial $\Delta = 4$ ($DAP = 4/256 = 0.015625$), dan nonlinearitas maksimal yang diketahui untuk S-Box bijektif 8-bit ($NL = 112$, $LAP = 0.0625$).
   2. **Sinergi Track 3 (`GF(2^8)` Extended Affine + `CGWO-SA + UCB1`):** Dengan mengecualikan polinomial AES (`0x11B`) dan mengoptimasi matriks biner invertibel $(A, B)$ serta vektor $(c, d)$ pada 29 polinomial *irreducible* lainnya, Track 3 **mempertahankan invarian $NL = 112$, $BIC\text{-}NL = 112$, $LAP = 0.0625$, $DAP = 0.015625$**, sekaligus menemukan S-Box baru non-AES dengan **0 fixed point** dan deviasi **SAC/BIC-SAC** yang lebih dekat ke ideal `0.5000`.

3. **Implikasi Evaluasi Enkripsi Citra AES-128 CBC**
   1. Keempat S-Box menghasilkan metrik citra yang tampak setara pada AES-128 CBC (**Entropi $\approx 7.999$, NPCR $\approx 99.60\%$, UACI $\approx 33.46\%$, Chi-Square $< 293.25$, MSE $= 0$**), karena difusi 10 putaran AES (*MixColumns + ShiftRows*) dan *chaining* CBC menutupi kelemahan komponen tunggal pada level statistik piksel.
   2. **Kesimpulan penting:** Kekuatan kriptografi S-Box terhadap kriptanalisis linear dan diferensial **tidak dapat dinilai dari statistik citra semata**, melainkan wajib diverifikasi melalui metrik aljabar dan spektral (`NL`, `LAP`, `DAP`, `BIC-NL`), yang membuktikan keunggulan tak tergantikan dari pendekatan berbasis aljabar (`Referensi AES` & `Track 3 Hibrid`).
            """
        )