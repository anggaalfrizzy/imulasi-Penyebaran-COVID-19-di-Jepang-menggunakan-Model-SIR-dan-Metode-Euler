"""
Simulasi Penyebaran COVID-19 di Jepang — Model SIR dengan Metode Euler
TA-09 Praktikum Pemodelan dan Simulasi

Angga Al Frizzy H · NIM 301240053
Metode Euler diimplementasikan manual (tanpa solver PDB seperti odeint).
"""
import base64
import io
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from matplotlib.ticker import FuncFormatter

st.set_page_config(page_title="SIR · Euler · COVID-19 Jepang", layout="wide")

# ───────────────────────────── Palet (monokrom + satu aksen) ─────────────────────────────
INK, MUTED, FAINT = "#1D1D1F", "#6E6E73", "#86868B"
LINE, SOFT, PAGE, ACCENT = "#E8E8ED", "#F5F5F7", "#FBFBFD", "#0071E3"
BULAN = ["Jan", "Feb", "Mar", "Apr", "Mei", "Jun", "Jul", "Agu", "Sep", "Okt", "Nov", "Des"]

# ───────────────────────────── Gaya (CSS) ─────────────────────────────
st.markdown(
    f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');
html, body, [class*="css"], .stApp {{
    font-family: -apple-system, BlinkMacSystemFont, "SF Pro Display", "SF Pro Text", Inter, "Helvetica Neue", Arial, sans-serif;
    color: {INK}; -webkit-font-smoothing: antialiased;
}}
.stApp {{ background: {PAGE}; }}
#MainMenu, footer, [data-testid="stDecoration"] {{ visibility: hidden; }}
header[data-testid="stHeader"] {{ background: transparent; }}
.block-container {{ max-width: 1160px; padding-top: 3.4rem; padding-bottom: 3rem; }}

/* Hero */
.eyebrow {{ font-size: .82rem; font-weight: 600; letter-spacing: .09em; text-transform: uppercase; color: {ACCENT}; margin-bottom: .7rem; }}
.hero-title {{ font-size: clamp(2.4rem, 5.4vw, 4.1rem); line-height: 1.05; font-weight: 700; letter-spacing: -0.035em; margin: 0 0 1rem 0; }}
.hero-title span {{ color: {FAINT}; }}
.hero-sub {{ font-size: 1.22rem; line-height: 1.5; color: {MUTED}; max-width: 44rem; margin-bottom: 2.4rem; }}

/* Kartu metrik */
.cards {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 16px; margin-bottom: 18px; }}
.card {{ background: #fff; border: 1px solid {LINE}; border-radius: 22px; padding: 22px 24px 20px;
         box-shadow: 0 1px 2px rgba(0,0,0,.03), 0 10px 30px rgba(0,0,0,.035); }}
.card .lbl {{ font-size: .78rem; font-weight: 500; color: {FAINT}; margin-bottom: 12px; }}
.card .val {{ font-size: 2.15rem; font-weight: 600; letter-spacing: -0.03em; line-height: 1.05; }}
.card .sub {{ font-size: .8rem; color: {FAINT}; margin-top: 8px; }}

/* Panel */
.panel {{ background: #fff; border: 1px solid {LINE}; border-radius: 26px; padding: 26px 28px 22px; margin-bottom: 18px;
          box-shadow: 0 1px 2px rgba(0,0,0,.03), 0 10px 30px rgba(0,0,0,.035); }}
.ph {{ display: flex; justify-content: space-between; align-items: flex-start; gap: 16px; }}
.pt {{ font-size: 1.25rem; font-weight: 600; letter-spacing: -0.02em; }}
.ps {{ font-size: .86rem; color: {FAINT}; margin-top: 3px; }}
.pill {{ display: inline-flex; align-items: center; gap: 8px; background: {SOFT}; color: {INK}; font-size: .8rem; font-weight: 500;
         padding: 7px 14px; border-radius: 980px; white-space: nowrap; }}
.pill i {{ width: 8px; height: 8px; border-radius: 50%; display: inline-block; }}
.legend {{ display: flex; gap: 20px; margin: 16px 0 6px; font-size: .84rem; color: {MUTED}; }}
.legend .d {{ display: inline-block; width: 18px; height: 3px; border-radius: 2px; margin-right: 8px; vertical-align: middle; }}
.chart {{ width: 100%; display: block; }}
.insight {{ margin-top: 10px; padding-top: 16px; border-top: 1px solid {LINE}; font-size: .92rem; line-height: 1.55; color: {MUTED}; }}
.insight b {{ color: {INK}; font-weight: 600; }}
.h3 {{ font-size: 1.6rem; font-weight: 600; letter-spacing: -0.025em; margin: 6px 0 4px; }}
.lead {{ color: {MUTED}; font-size: 1rem; line-height: 1.55; margin-bottom: 16px; }}

/* Tabel */
.tscroll {{ overflow-y: auto; border-radius: 14px; }}
table.tbl {{ width: 100%; border-collapse: collapse; font-size: .9rem; font-variant-numeric: tabular-nums; }}
table.tbl th, table.tbl td {{ border-left: none !important; border-right: none !important; border-top: none !important; }}
table.tbl th {{ position: sticky; top: 0; background: #fff; text-align: right; font-weight: 500; font-size: .74rem; letter-spacing: .05em;
                text-transform: uppercase; color: {FAINT}; padding: 10px 14px; border-bottom: 1px solid {LINE}; }}
table.tbl td {{ text-align: right; padding: 11px 14px; border-bottom: 1px solid {SOFT}; }}
table.tbl th:first-child, table.tbl td:first-child {{ text-align: left; }}
table.tbl tr:hover td {{ background: {PAGE}; }}

/* Sidebar */
section[data-testid="stSidebar"] {{ background: #fff; border-right: 1px solid {LINE}; }}
section[data-testid="stSidebar"] .block-container {{ padding-top: 2rem; }}
.side-title {{ font-size: 1.35rem; font-weight: 700; letter-spacing: -0.02em; }}
.side-h {{ font-size: .72rem; font-weight: 600; letter-spacing: .09em; text-transform: uppercase; color: {FAINT}; margin: 1.6rem 0 .3rem 0; }}

/* Tombol */
.stButton > button {{ border-radius: 980px; border: none; background: {ACCENT}; color: #fff; font-weight: 500; padding: .5rem 1.2rem; width: 100%; }}
.stButton > button:hover {{ background: #0077ED; color: #fff; }}

/* Tab gaya segmented (react-aria + baseweb) */
.stTabs [role="tablist"], .stTabs [data-baseweb="tab-list"] {{ gap: 4px; background: {SOFT}; padding: 4px; border-radius: 14px; width: fit-content; border: none !important; box-shadow: none !important; }}
.stTabs [data-baseweb="tab-highlight"], .stTabs [data-baseweb="tab-border"], .stTabs .react-aria-SelectionIndicator {{ display: none !important; }}
.stTabs [role="tab"] {{ height: 38px; padding: 0 18px; border-radius: 10px; font-weight: 500; color: {MUTED}; background: transparent; border: none !important; }}
.stTabs [role="tab"] p {{ color: inherit; margin: 0; }}
.stTabs [role="tab"][aria-selected="true"] {{ background: #fff; color: {INK}; box-shadow: 0 1px 3px rgba(0,0,0,.12); }}
.stTabs [role="tabpanel"], .stTabs [data-baseweb="tab-panel"] {{ padding-top: 1.4rem; }}

.eq {{ font-family: 'STIX Two Text','Times New Roman',serif; font-style: italic; font-size: 1.3rem; padding: 12px 0; border-bottom: 1px solid {SOFT}; }}
.eq:last-of-type {{ border-bottom: none; }}
.note {{ background: {SOFT}; border-radius: 16px; padding: 18px 22px; font-size: .95rem; line-height: 1.6; }}
.foot {{ text-align: center; color: {FAINT}; font-size: .8rem; margin-top: 3rem; }}

@media (max-width: 900px) {{ .cards {{ grid-template-columns: repeat(2, 1fr); }} .panel {{ padding: 20px; }} }}
</style>
""",
    unsafe_allow_html=True,
)


# ───────────────────────────── Util ─────────────────────────────
def fmt(x, dec=0):
    """Format angka gaya Indonesia: 1.234,5"""
    s = f"{x:,.{dec}f}"
    return s.replace(",", "X").replace(".", ",").replace("X", ".")


def tgl(d, tahun=False):
    d = pd.Timestamp(d)
    return f"{d.day} {BULAN[d.month - 1]}" + (f" {d.year}" if tahun else "")


def fig_ke_html(fig):
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=200, facecolor="white", bbox_inches="tight")
    plt.close(fig)
    b64 = base64.b64encode(buf.getvalue()).decode()
    return f'<img class="chart" src="data:image/png;base64,{b64}"/>'


def tabel_html(df, tinggi=None):
    kepala = "".join(f"<th>{c}</th>" for c in df.columns)
    baris = "".join("<tr>" + "".join(f"<td>{v}</td>" for v in r) + "</tr>" for r in df.itertuples(index=False))
    gaya = f' style="max-height:{tinggi}px"' if tinggi else ""
    return f'<div class="tscroll"{gaya}><table class="tbl"><thead><tr>{kepala}</tr></thead><tbody>{baris}</tbody></table></div>'


@st.cache_data
def load_data():
    df = pd.read_csv(Path(__file__).parent / "dataset.csv", parse_dates=["Date"])
    df["R_total"] = df["Recovered"] + df["Deaths"]  # R = Removed (sembuh + meninggal)
    return df  # I = kolom Active


# ───────────────────────────── Inti: Metode Euler (manual) ─────────────────────────────
def sir_turunan(S, I, R, beta, gamma, N):
    """Ruas kanan sistem PDB SIR: (dS/dt, dI/dt, dR/dt)."""
    dS = -beta * S * I / N
    dI = beta * S * I / N - gamma * I
    dR = gamma * I
    return dS, dI, dR


def euler_sir(S0, I0, R0, beta, gamma, N, h, durasi):
    """Metode Euler: y_{n+1} = y_n + h * f(t_n, y_n). Tanpa library solver."""
    n = int(round(durasi / h))
    t, S, I, R = [0.0], [S0], [I0], [R0]
    for k in range(n):
        dS, dI, dR = sir_turunan(S[k], I[k], R[k], beta, gamma, N)
        S.append(S[k] + h * dS)
        I.append(I[k] + h * dI)
        R.append(R[k] + h * dR)
        t.append(t[k] + h)
    return np.array(t), np.array(S), np.array(I), np.array(R)


def infeksi_pada_hari(I0, R0, beta, gamma, N, h, hari):
    """Jalankan Euler lalu ambil I pada hari bulat (sejajar dengan data harian)."""
    t, _, I, _ = euler_sir(N - I0 - R0, I0, R0, beta, gamma, N, h, hari[-1])
    return np.interp(hari, t, I)


@st.cache_data(show_spinner=False)
def analisis_step_size(I0, R0, beta, gamma, N, n_hari):
    """Error Euler berbagai h terhadap solusi referensi (Euler h=0,001)."""
    hari = np.arange(n_hari)
    ref = infeksi_pada_hari(I0, R0, beta, gamma, N, 0.001, hari)
    baris = []
    for h in [2.0, 1.0, 0.5, 0.1, 0.01]:
        sim = infeksi_pada_hari(I0, R0, beta, gamma, N, h, hari)
        baris.append((h, float(np.mean(np.abs(sim - ref))), float(np.max(np.abs(sim - ref)))))
    return pd.DataFrame(baris, columns=["h", "MAE", "Error maks"])


# ───────────────────────────── Data & pengaturan ─────────────────────────────
df = load_data()
JENDELA = {
    "Gel. 1": ("2020-03-22", "2020-05-25", "Gelombang 1 · 22 Mar – 25 Mei 2020"),
    "s.d. Juni": ("2020-03-22", "2020-06-29", "22 Mar – 29 Jun 2020"),
    "Semua": ("2020-01-22", "2020-07-27", "Seluruh periode · 22 Jan – 27 Jul 2020"),
}
DEFAULT = {"beta": 0.58, "gamma": 0.47, "N": 550_000, "h": 1.0}  # hasil kalibrasi di notebook
H_OPSI = [0.01, 0.05, 0.1, 0.25, 0.5, 1.0, 2.0, 5.0]

for k, v in DEFAULT.items():
    st.session_state.setdefault(k, v)


def reset_parameter():
    for k, v in DEFAULT.items():
        st.session_state[k] = v


# ───────────────────────────── Sidebar ─────────────────────────────
with st.sidebar:
    st.markdown('<div class="side-title">Parameter</div>', unsafe_allow_html=True)
    st.markdown('<div class="side-h">Model</div>', unsafe_allow_html=True)
    beta = st.slider("β · laju penularan (per hari)", 0.05, 1.50, step=0.005, format="%.3f", key="beta")
    gamma = st.slider("γ · laju removal (per hari)", 0.01, 1.00, step=0.005, format="%.3f", key="gamma")
    N = st.slider("N · populasi efektif", 10_000, 2_000_000, step=10_000, format="%d", key="N")

    st.markdown('<div class="side-h">Numerik</div>', unsafe_allow_html=True)
    h = st.select_slider("h · step size (hari)", options=H_OPSI, key="h")

    st.markdown('<div class="side-h">Jendela kalibrasi</div>', unsafe_allow_html=True)
    pilih = st.segmented_control("Jendela", list(JENDELA.keys()), default="Gel. 1",
                                 label_visibility="collapsed", key="jendela") or "Gel. 1"
    proyeksi = st.slider("Proyeksi setelah data (hari)", 0, 90, 0, step=5, key="proy")

    st.markdown('<div style="height:14px"></div>', unsafe_allow_html=True)
    st.button("Kembalikan ke parameter terbaik", on_click=reset_parameter)

# ───────────────────────────── Hitung ─────────────────────────────
s_mulai, s_akhir, label_jendela = JENDELA[pilih]
mulai, akhir = pd.Timestamp(s_mulai), pd.Timestamp(s_akhir)
w = df[(df["Date"] >= mulai) & (df["Date"] <= akhir)].reset_index(drop=True)
I_data = w["Active"].values.astype(float)
I0, R0 = float(w["Active"].iloc[0]), float(w["R_total"].iloc[0])
hari_w = np.arange(len(w))

I_sim_w = infeksi_pada_hari(I0, R0, beta, gamma, N, h, hari_w)
mse = float(np.mean((I_sim_w - I_data) ** 2))
rmse = mse**0.5
persen = rmse / I_data.max() * 100

n_data = (df["Date"].max() - mulai).days + 1
n_total = n_data + proyeksi
hari_all = np.arange(n_total)
I_sim_all = infeksi_pada_hari(I0, R0, beta, gamma, N, h, hari_all)
tgl_all = mulai + pd.to_timedelta(hari_all, unit="D")
R0_dasar = beta / gamma

i_pd, i_ps = int(np.argmax(I_data)), int(np.argmax(I_sim_w))
puncak_data, puncak_sim = I_data[i_pd], I_sim_w[i_ps]
selisih = (puncak_sim - puncak_data) / puncak_data * 100

# ───────────────────────────── Hero ─────────────────────────────
st.markdown(
    """
<div class="eyebrow">Pemodelan dan Simulasi · TA-09</div>
<div class="hero-title">COVID-19 di Jepang.<br><span>Disimulasikan.</span></div>
<div class="hero-sub">Model SIR yang diselesaikan dengan Metode Euler. Geser parameter di panel kiri
dan lihat kurva simulasi mengikuti data harian 2020 secara langsung.</div>
""",
    unsafe_allow_html=True,
)


def card(label, value, sub):
    return f'<div class="card"><div class="lbl">{label}</div><div class="val">{value}</div><div class="sub">{sub}</div></div>'


status = "Epidemi menyebar" if R0_dasar > 1 else "Epidemi mereda"
st.markdown(
    '<div class="cards">'
    + card("Mean Squared Error", fmt(mse), "pada jendela kalibrasi")
    + card("RMSE", fmt(rmse), f"{fmt(persen, 1)}% dari puncak data")
    + card("R₀ = β / γ", fmt(R0_dasar, 2), status)
    + card("Puncak simulasi", fmt(puncak_sim), f"puncak data: {fmt(puncak_data)}")
    + "</div>",
    unsafe_allow_html=True,
)


# ───────────────────────────── Grafik ─────────────────────────────
def gaya_sumbu(ax):
    ax.set_facecolor("white")
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(LINE)
    ax.tick_params(colors=FAINT, labelsize=9, length=0, pad=6)
    ax.grid(axis="y", color="#EFEFF3", linewidth=0.9)
    ax.set_axisbelow(True)


def grafik_utama():
    fig, ax = plt.subplots(figsize=(11.5, 4.4))
    gaya_sumbu(ax)
    ax.axvspan(mulai, akhir, color=SOFT, zorder=0)
    ax.fill_between(df["Date"], df["Active"], color=INK, alpha=0.045, zorder=1)
    ax.plot(df["Date"], df["Active"], color=INK, linewidth=1.9, solid_capstyle="round", zorder=3)
    ax.plot(tgl_all[:n_data], I_sim_all[:n_data], color=ACCENT, linewidth=2.5, solid_capstyle="round", zorder=4)
    if proyeksi:
        ax.plot(tgl_all[n_data - 1:], I_sim_all[n_data - 1:], color=ACCENT, linewidth=2.5,
                linestyle=(0, (1, 2.2)), zorder=4)
    # batas sumbu y (sim yang meledak tidak merusak skala)
    tinggi = max(df["Active"].max() * 1.18, min(I_sim_all.max(), df["Active"].max() * 2.2) * 1.08)
    ax.set_ylim(0, tinggi)
    # anotasi puncak data
    ax.scatter([w["Date"].iloc[i_pd]], [puncak_data], s=34, color="white", edgecolor=INK, linewidth=1.8, zorder=6)
    ax.annotate(f"puncak data  {fmt(puncak_data)}", (w["Date"].iloc[i_pd], puncak_data), xytext=(0, 12),
                textcoords="offset points", ha="center", fontsize=9, color=MUTED)
    ax.text(mulai + (akhir - mulai) / 2, tinggi * 0.025, "jendela kalibrasi", ha="center", va="bottom",
            fontsize=8.5, color=FAINT)
    # sumbu
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: fmt(v)))
    awal_bulan = pd.date_range(df["Date"].min().replace(day=1) + pd.offsets.MonthBegin(0), tgl_all[-1], freq="MS")
    ax.set_xticks(awal_bulan)
    ax.set_xticklabels([BULAN[d.month - 1] for d in awal_bulan])
    ax.set_xlim(df["Date"].min(), tgl_all[-1])
    fig.tight_layout()
    return fig


def grafik_step(tabel):
    fig, ax = plt.subplots(figsize=(6.4, 3.9))
    gaya_sumbu(ax)
    ax.loglog(tabel["h"], tabel["MAE"], color=ACCENT, marker="o", markersize=7, markerfacecolor="white",
              markeredgewidth=2, linewidth=2.4, label="MAE vs referensi")
    hh = np.array([tabel["h"].min(), tabel["h"].max()])
    ax.loglog(hh, tabel["MAE"].iloc[1] * hh, color="#C7C7CC", linestyle=(0, (4, 3)), linewidth=1.5, label="kemiringan orde-1")
    ax.set_xlabel("step size h (hari)", color=FAINT, fontsize=9.5, labelpad=8)
    ax.set_ylabel("MAE (kasus)", color=FAINT, fontsize=9.5, labelpad=8)
    ax.legend(frameon=False, fontsize=9, loc="upper left", labelcolor=MUTED)
    fig.tight_layout()
    return fig


kualitas = (
    ("Fit sangat baik", ACCENT) if persen < 5 else ("Fit cukup baik", ACCENT) if persen < 15
    else ("Fit kurang", FAINT) if persen < 40 else ("Tidak fit", FAINT)
)
tanda = "+" if selisih >= 0 else "−"
proj_legend = f'<span><i class="d" style="background:{ACCENT};opacity:.5"></i>Proyeksi</span>' if proyeksi else ""

st.markdown(
    f'<div class="panel">'
    f'<div class="ph"><div><div class="pt">Kasus aktif harian</div>'
    f'<div class="ps">{label_jendela} · h = {fmt(h, 2)} hari</div></div>'
    f'<span class="pill"><i style="background:{kualitas[1]}"></i>{kualitas[0]}</span></div>'
    f'<div class="legend"><span><i class="d" style="background:{INK}"></i>Data asli</span>'
    f'<span><i class="d" style="background:{ACCENT}"></i>Simulasi Euler</span>{proj_legend}</div>'
    f"{fig_ke_html(grafik_utama())}"
    f'<div class="insight">Simulasi memuncak di <b>{fmt(puncak_sim)}</b> kasus pada <b>{tgl(w["Date"].iloc[i_ps])}</b>, '
    f'sedangkan data memuncak di <b>{fmt(puncak_data)}</b> pada <b>{tgl(w["Date"].iloc[i_pd])}</b> '
    f'(selisih puncak {tanda}{fmt(abs(selisih), 1)}%).</div>'
    f"</div>",
    unsafe_allow_html=True,
)

# ───────────────────────────── Tab ─────────────────────────────
tab1, tab2, tab3 = st.tabs(["Analisis step size", "Model dan metode", "Data"])

with tab1:
    tabel = analisis_step_size(I0, R0, beta, gamma, N, len(w))
    c1, c2 = st.columns([1.2, 1], gap="medium")
    with c1:
        st.markdown(
            f'<div class="panel"><div class="pt">Error terhadap step size</div>'
            f'<div class="ps" style="margin-bottom:10px">Skala logaritmik</div>{fig_ke_html(grafik_step(tabel))}</div>',
            unsafe_allow_html=True,
        )
    with c2:
        tampil = pd.DataFrame({
            "h (hari)": tabel["h"].map(lambda x: fmt(x, 2)),
            "MAE": tabel["MAE"].map(lambda x: fmt(x, 1)),
            "Error maks": tabel["Error maks"].map(lambda x: fmt(x, 1)),
        })
        st.markdown(
            '<div class="panel"><div class="pt">Seberapa kecil langkahnya, seberapa akurat</div>'
            '<div class="lead" style="margin-top:8px">SIR tidak punya solusi analitik sederhana, jadi referensi dibuat '
            "dengan Euler berstep sangat kecil (h = 0,001) memakai parameter yang sedang dipilih.</div>"
            f"{tabel_html(tampil)}"
            '<div class="insight" style="border:none;padding-top:12px">Error turun kira-kira sebanding dengan h, '
            "sesuai sifat Euler orde-1.</div></div>",
            unsafe_allow_html=True,
        )

with tab2:
    c1, c2 = st.columns(2, gap="medium")
    with c1:
        st.markdown(
            '<div class="panel"><div class="pt">Model SIR</div><div class="ps" style="margin-bottom:14px">Tiga persamaan diferensial</div>'
            '<div class="eq">dS/dt = −β · S · I / N</div>'
            '<div class="eq">dI/dt = β · S · I / N − γ · I</div>'
            '<div class="eq">dR/dt = γ · I</div></div>',
            unsafe_allow_html=True,
        )
    with c2:
        st.markdown(
            '<div class="panel"><div class="pt">Metode Euler</div><div class="ps" style="margin-bottom:14px">Satu langkah, satu kemiringan</div>'
            '<div class="eq">y<sub>n+1</sub> = y<sub>n</sub> + h · f(t<sub>n</sub>, y<sub>n</sub>)</div>'
            '<div class="ps" style="margin-top:12px">Dihitung manual dengan loop, tanpa solver seperti odeint.</div></div>',
            unsafe_allow_html=True,
        )
    st.markdown(
        '<div class="note"><b>Pemetaan data.</b> I = kolom <i>Active</i>, R = <i>Recovered + Deaths</i>, '
        "S = N − I − R. Kondisi awal diambil dari baris pertama jendela kalibrasi.<br><br>"
        "<b>Keterbatasan.</b> Jepang mengalami dua gelombang pada 2020, sedangkan SIR dasar hanya menghasilkan satu "
        "puncak. Karena itu kalibrasi difokuskan pada gelombang pertama dan lonjakan Juli tidak tertangkap model. "
        "Nilai γ dan N adalah parameter efektif, bukan nilai klinis.</div>",
        unsafe_allow_html=True,
    )

with tab3:
    data_tampil = pd.DataFrame({
        "Tanggal": w["Date"].map(lambda d: tgl(d, True)),
        "Terkonfirmasi": w["Confirmed"].map(fmt),
        "Sembuh": w["Recovered"].map(fmt),
        "Meninggal": w["Deaths"].map(fmt),
        "Aktif": w["Active"].map(fmt),
    })
    st.markdown(
        f'<div class="panel"><div class="pt">Data jendela kalibrasi</div>'
        f'<div class="ps" style="margin-bottom:14px">{len(w)} hari · Sumber: Kaggle, imdevskp/corona-virus-report (Jepang)</div>'
        f"{tabel_html(data_tampil, 380)}</div>",
        unsafe_allow_html=True,
    )

st.markdown('<div class="foot">Angga Al Frizzy H · 301240053 · Praktikum Pemodelan dan Simulasi</div>', unsafe_allow_html=True)
