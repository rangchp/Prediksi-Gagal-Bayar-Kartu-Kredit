from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.metrics import accuracy_score, average_precision_score, confusion_matrix, f1_score, precision_recall_curve, precision_score, recall_score, roc_auc_score, roc_curve
from sklearn.model_selection import train_test_split
from streamlit_option_menu import option_menu

BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_DIR = BASE_DIR / "models"
DATA_PATH = BASE_DIR / "data" / "credit_clean.csv"

COLORS = {
    "bg": "#F3F4EE",
    "card": "#FFFFFF",
    "border": "#E1E5D8",
    "grid": "#ECEFE5",
    "text": "#141B12",
    "muted": "#6B7468",
    "blue": "#1F7A7A",
    "cyan": "#2A9D8F",
    "green": "#6DB81F",
    "amber": "#E2A10B",
    "red": "#E0533D",
    "violet": "#4E8A3E",
    "gold": "#B8E62E",
    "gold_dark": "#8CC21A",
    "accent": "#5FA81C",
}
MODEL_COLORS = {"Logistic Regression": COLORS["blue"], "Random Forest": COLORS["green"]}

PAY_COLS = ["PAY_0", "PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6"]
BILL_COLS = [f"BILL_AMT{i}" for i in range(1, 7)]
PAYAMT_COLS = [f"PAY_AMT{i}" for i in range(1, 7)]
MONEY_COLS = ["LIMIT_BAL"] + BILL_COLS + PAYAMT_COLS
CAT_COLS = ["SEX", "EDUCATION", "MARRIAGE"]
FEATURES = ["LIMIT_BAL", "SEX", "EDUCATION", "MARRIAGE", "AGE"] + PAY_COLS + BILL_COLS + PAYAMT_COLS
KURS = 500
MONTHS = ["September", "Agustus", "Juli", "Juni", "Mei", "April"]
PAY_STATUS = {
    -2: "Tidak ada tagihan",
    -1: "Lunas penuh",
    0: "Bayar minimum",
    1: "Telat 1 bulan",
    2: "Telat 2 bulan",
    3: "Telat 3 bulan",
    4: "Telat 4 bulan",
    5: "Telat 5 bulan",
    6: "Telat 6 bulan",
    7: "Telat 7 bulan",
    8: "Telat 8+ bulan",
}
SEX_LABELS = {1: "Laki-laki", 2: "Perempuan"}
EDU_LABELS = {1: "Pascasarjana", 2: "Universitas", 3: "SMA", 4: "Lainnya"}
MAR_LABELS = {1: "Menikah", 2: "Lajang", 3: "Lainnya"}
FEATURE_LABELS = {
    "LIMIT_BAL": "Limit kredit",
    "AGE": "Usia",
    "SEX": "Jenis kelamin",
    "EDUCATION": "Pendidikan",
    "MARRIAGE": "Status nikah",
    **{col: f"Status bayar {m}" for col, m in zip(PAY_COLS, MONTHS)},
    **{col: f"Tagihan {m}" for col, m in zip(BILL_COLS, MONTHS)},
    **{col: f"Pembayaran {m}" for col, m in zip(PAYAMT_COLS, MONTHS)},
}

PRESETS = {
    "Risiko Rendah": {
        "LIMIT_BAL": 360000, "SEX": 2, "EDUCATION": 1, "MARRIAGE": 1, "AGE": 41,
        **{c: -1 for c in PAY_COLS},
        **dict(zip(BILL_COLS, [18500, 21300, 17800, 19900, 16400, 20100])),
        **dict(zip(PAYAMT_COLS, [21300, 17800, 19900, 16400, 20100, 18000])),
    },
    "Risiko Sedang": {
        "LIMIT_BAL": 120000, "SEX": 1, "EDUCATION": 2, "MARRIAGE": 2, "AGE": 30,
        **dict(zip(PAY_COLS, [1, 0, 0, 0, 0, 0])),
        **dict(zip(BILL_COLS, [95000, 92000, 88000, 84000, 80000, 76000])),
        **dict(zip(PAYAMT_COLS, [3500, 3400, 3200, 3000, 3000, 2800])),
    },
    "Risiko Tinggi": {
        "LIMIT_BAL": 50000, "SEX": 1, "EDUCATION": 3, "MARRIAGE": 2, "AGE": 26,
        **{c: 2 for c in PAY_COLS},
        **dict(zip(BILL_COLS, [49800, 48600, 47200, 46100, 44800, 43500])),
        **dict(zip(PAYAMT_COLS, [0, 1500, 0, 1000, 0, 1200])),
    },
}

st.set_page_config(
    page_title="Prediksi Gagal Bayar Kartu Kredit",
    page_icon="💳",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"], .stMarkdown, .stText, button, input, select, textarea {{
    font-family: 'Inter', sans-serif !important;
}}
[data-testid="stAppViewContainer"] {{
    background: radial-gradient(1100px 560px at 95% -10%, #EAF7C8 0%, {COLORS["bg"]} 55%);
}}
header[data-testid="stHeader"] {{ background: transparent; }}
[data-testid="stDecoration"], [data-testid="stToolbarActions"], #MainMenu, footer {{ display: none !important; }}
.block-container {{ padding-top: 1.6rem; padding-bottom: 3rem; max-width: 1400px; }}

[data-testid="stSidebar"] {{
    background: #FFFFFF;
    border-right: 1px solid {COLORS["border"]};
}}
[data-testid="stSidebar"] .block-container {{ padding-top: 1rem; }}

.brand {{ display: flex; align-items: center; gap: .7rem; padding: .4rem .2rem 1.2rem; }}
.brand-logo {{
    width: 42px; height: 42px; border-radius: 12px; display: grid; place-items: center;
    background: linear-gradient(135deg, {COLORS["gold"]}, {COLORS["gold_dark"]}); font-size: 1.3rem;
    box-shadow: 0 6px 18px rgba(140, 194, 26, .30);
}}
.brand-title {{ font-weight: 800; font-size: 1.02rem; color: {COLORS["text"]}; line-height: 1.1; }}
.brand-sub {{ font-size: .72rem; color: {COLORS["muted"]}; letter-spacing: .08em; text-transform: uppercase; }}

.page-title {{ font-size: 1.75rem; font-weight: 800; color: {COLORS["text"]}; margin: 0; }}
.page-sub {{ color: {COLORS["muted"]}; margin: .2rem 0 1.4rem; font-size: .95rem; }}

.kpi {{
    background: {COLORS["card"]}; box-shadow: 0 1px 2px rgba(20, 27, 18, .04);
    border: 1px solid {COLORS["border"]}; border-radius: 16px; padding: 1.05rem 1.2rem;
    position: relative; overflow: hidden; height: 100%;
}}
.kpi::before {{
    content: ""; position: absolute; left: 0; top: 0; bottom: 0; width: 4px; background: var(--c);
}}
.kpi-label {{ color: {COLORS["muted"]}; font-size: .78rem; text-transform: uppercase; letter-spacing: .06em; font-weight: 600; }}
.kpi-value {{ color: {COLORS["text"]}; font-size: 1.75rem; font-weight: 800; margin-top: .25rem; }}
.kpi-sub {{ color: var(--c); font-size: .8rem; font-weight: 600; margin-top: .1rem; }}

.section {{
    display: flex; align-items: center; gap: .55rem; margin: 1.6rem 0 .7rem;
    color: {COLORS["text"]}; font-weight: 700; font-size: 1.05rem;
}}
.section::before {{ content: ""; width: 8px; height: 8px; border-radius: 50%; background: {COLORS["gold"]}; box-shadow: 0 0 12px {COLORS["gold"]}; }}

.hero {{
    display: grid; grid-template-columns: 1.55fr 1fr; gap: 2rem; align-items: center;
    background: linear-gradient(135deg, #F1F9DC 0%, #FFFFFF 65%);
    border: 1px solid {COLORS["border"]}; border-radius: 22px; padding: 1.8rem 2rem; margin-bottom: 1.4rem;
}}
@media (max-width: 900px) {{ .hero {{ grid-template-columns: 1fr; }} }}
.hero-eyebrow {{ color: {COLORS["accent"]}; font-size: .74rem; letter-spacing: .16em; text-transform: uppercase; font-weight: 700; }}
.hero-title {{ color: {COLORS["text"]}; font-size: 2.3rem; font-weight: 600; letter-spacing: -.02em; line-height: 1.1; margin: .45rem 0 .7rem; }}
.hero-title span {{ color: {COLORS["accent"]}; }}
.hero-sub {{ color: {COLORS["muted"]}; font-size: .95rem; line-height: 1.6; max-width: 640px; }}
.hero-chips {{ display: flex; flex-wrap: wrap; gap: .5rem; margin-top: 1.1rem; }}
.hero-chips span {{
    border: 1px solid {COLORS["border"]}; background: #FFFFFF; color: {COLORS["text"]};
    border-radius: 999px; padding: .3rem .8rem; font-size: .78rem; font-weight: 600;
}}

.cc {{
    aspect-ratio: 1.586; width: 100%; max-width: 420px; justify-self: center; border-radius: 20px;
    padding: 1.3rem 1.5rem; position: relative; overflow: hidden; color: #fff;
    background: linear-gradient(135deg, color-mix(in srgb, var(--c1) 75%, #000) 0%, var(--c2) 100%);
    border: 1px solid rgba(255,255,255,.18); box-shadow: 0 18px 36px rgba(20, 27, 18, .18);
    display: flex; flex-direction: column; justify-content: space-between;
}}
.cc::before {{
    content: ""; position: absolute; width: 260px; height: 260px; border-radius: 50%;
    background: rgba(255,255,255,.07); right: -90px; top: -110px;
}}
.cc::after {{
    content: ""; position: absolute; width: 200px; height: 200px; border-radius: 50%;
    background: rgba(255,255,255,.05); right: 40px; bottom: -130px;
}}
.cc > * {{ position: relative; z-index: 1; }}
.cc-stack {{
    margin-top: 26px; overflow: visible;
    box-shadow: 0 -13px 0 -6px {COLORS["gold"]}, 0 -26px 0 -12px {COLORS["gold_dark"]}, 0 18px 36px rgba(20, 27, 18, .18);
}}
.cc-stack::before, .cc-stack::after {{ display: none; }}
.cc-top {{ display: flex; justify-content: space-between; align-items: center; }}
.cc-chip {{
    width: 46px; height: 34px; border-radius: 7px;
    background: linear-gradient(135deg, #EEF2F0, #9AA7A1);
    box-shadow: inset 0 0 0 1px rgba(0,0,0,.15);
}}
.cc-brand {{ font-weight: 800; letter-spacing: .1em; font-size: .8rem; text-transform: uppercase; opacity: .95; }}
.cc-number {{ font-family: 'Courier New', monospace; font-size: 1.15rem; letter-spacing: .12em; white-space: nowrap; opacity: .9; }}
.cc-label {{ font-size: .72rem; text-transform: uppercase; letter-spacing: .12em; opacity: .8; }}
.cc-big {{ font-size: 2.6rem; font-weight: 800; line-height: 1.05; }}
.cc-bottom {{ display: flex; justify-content: space-between; gap: .8rem; font-size: .66rem; text-transform: uppercase; letter-spacing: .1em; opacity: .9; }}
.cc-bottom b {{ display: block; font-size: .92rem; letter-spacing: .02em; text-transform: none; margin-top: .1rem; }}

[data-testid="stVerticalBlockBorderWrapper"]:has(> div > [data-testid="stVerticalBlock"] .chart-anchor),
div[data-testid="stForm"] {{
    background: {COLORS["card"]}; border: 1px solid {COLORS["border"]} !important; border-radius: 16px;
}}
[data-testid="stPlotlyChart"] {{
    background: {COLORS["card"]}; border: 1px solid {COLORS["border"]}; border-radius: 16px; padding: .4rem .5rem;
    box-shadow: 0 1px 2px rgba(20, 27, 18, .04);
}}

.risk-card {{
    border-radius: 18px; padding: 1.4rem 1.5rem; border: 1px solid var(--c);
    background: linear-gradient(135deg, color-mix(in srgb, var(--c) 22%, transparent), {COLORS["card"]} 70%);
}}
.risk-label {{ color: {COLORS["muted"]}; font-size: .8rem; text-transform: uppercase; letter-spacing: .08em; font-weight: 600; }}
.risk-value {{ color: var(--c); font-size: 2.3rem; font-weight: 800; line-height: 1.15; }}
.risk-desc {{ color: {COLORS["text"]}; font-size: .9rem; margin-top: .4rem; }}

.badge {{
    display: inline-block; padding: .2rem .65rem; border-radius: 999px; font-size: .75rem; font-weight: 700;
    background: color-mix(in srgb, var(--c) 18%, transparent); color: var(--c); border: 1px solid var(--c);
}}
.info-box {{
    background: {COLORS["card"]}; border: 1px solid {COLORS["border"]}; border-radius: 14px;
    padding: .9rem 1.1rem; color: {COLORS["muted"]}; font-size: .88rem;
}}
.info-box b {{ color: {COLORS["text"]}; }}

.stButton > button, .stDownloadButton > button, [data-testid="stFormSubmitButton"] > button {{
    border-radius: 10px; font-weight: 600; border: 1px solid {COLORS["border"]};
}}
.stButton > button[kind^="primary"], [data-testid="stFormSubmitButton"] button,
.stDownloadButton > button[kind^="primary"] {{
    background: linear-gradient(135deg, {COLORS["gold"]}, {COLORS["gold_dark"]}); border: none; color: #141B12; font-weight: 700;
}}
.stTabs [data-baseweb="tab-list"] {{ gap: .4rem; }}
.stTabs [data-baseweb="tab"] {{
    background: {COLORS["card"]}; border: 1px solid {COLORS["border"]}; border-radius: 10px; padding: .4rem 1rem;
}}
.stTabs [aria-selected="true"] {{ border-color: {COLORS["blue"]}; color: {COLORS["text"]}; }}
.stTabs [data-baseweb="tab-highlight"], .stTabs [data-baseweb="tab-border"] {{ display: none; }}
[data-testid="stFileUploaderDropzone"] {{ background: {COLORS["card"]}; border: 1.5px dashed {COLORS["border"]}; border-radius: 14px; }}
[data-testid="stDataFrame"] {{ border: 1px solid {COLORS["border"]}; border-radius: 12px; overflow: hidden; }}
</style>
""",
    unsafe_allow_html=True,
)


@st.cache_data
def load_data():
    return pd.read_csv(DATA_PATH)


@st.cache_data
def test_data():
    df = load_data()
    _, test = train_test_split(df, test_size=0.2, stratify=df["DEFAULT"], random_state=42)
    return test


class SiapPakai:
    def __init__(self, model, kolom, scaler=None):
        self.model = model
        self.kolom = kolom
        self.scaler = scaler

    def siapkan(self, X):
        data = pd.get_dummies(X[FEATURES], columns=CAT_COLS, dtype=int).reindex(columns=self.kolom, fill_value=0)
        return self.scaler.transform(data) if self.scaler is not None else data

    def predict_proba(self, X):
        return self.model.predict_proba(self.siapkan(X))


def curve(x, y, n=200):
    idx = np.linspace(0, len(x) - 1, min(n, len(x))).astype(int)
    return {"x": np.asarray(x)[idx].tolist(), "y": np.asarray(y)[idx].tolist()}


@st.cache_resource
def load_models():
    kolom = joblib.load(MODEL_DIR / "kolom_fitur.joblib")
    scaler = joblib.load(MODEL_DIR / "scaler.joblib")
    models = {
        "Logistic Regression": SiapPakai(joblib.load(MODEL_DIR / "logistic_regression.joblib"), kolom, scaler),
        "Random Forest": SiapPakai(joblib.load(MODEL_DIR / "random_forest.joblib"), kolom),
    }
    tuned = {"Logistic Regression": ["C", "class_weight"], "Random Forest": ["n_estimators", "max_depth", "min_samples_leaf", "class_weight"]}
    test = test_data()
    y = test["DEFAULT"].values
    info = {}
    for name, m in models.items():
        proba = m.predict_proba(test)[:, 1]
        pred = (proba >= 0.5).astype(int)
        fpr, tpr, _ = roc_curve(y, proba)
        prec, rec, _ = precision_recall_curve(y, proba)
        info[name] = {
            "threshold": 0.5,
            "metrics": {
                "Accuracy": accuracy_score(y, pred),
                "Precision": precision_score(y, pred),
                "Recall": recall_score(y, pred),
                "F1-Score": f1_score(y, pred),
                "ROC-AUC": roc_auc_score(y, proba),
                "PR-AUC": average_precision_score(y, proba),
            },
            "confusion_matrix": confusion_matrix(y, pred).tolist(),
            "roc_curve": curve(fpr, tpr),
            "pr_curve": curve(rec, prec),
            "best_params": {k: m.model.get_params()[k] for k in tuned[name]},
        }
    info["Logistic Regression"]["coefficients"] = dict(zip(kolom, models["Logistic Regression"].model.coef_[0]))
    info["Random Forest"]["feature_importance"] = dict(zip(kolom, models["Random Forest"].model.feature_importances_))
    metadata = {"features": FEATURES, "models": info, "best_model": max(info, key=lambda n: info[n]["metrics"]["ROC-AUC"])}
    return models, metadata


def style(fig, height=340, title=None):
    fig.update_layout(
        template="plotly_white",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Inter, sans-serif", color=COLORS["text"], size=12),
        height=height,
        margin=dict(l=10, r=10, t=55 if title else 20, b=10),
        title=dict(text=f"<b>{title}</b>", font=dict(size=15), x=0.02) if title else None,
        legend=dict(orientation="h", yanchor="top", y=-0.18, xanchor="left", x=0, bgcolor="rgba(0,0,0,0)", title_text=""),
        hoverlabel=dict(bgcolor=COLORS["card"], bordercolor=COLORS["border"], font_family="Inter"),
    )
    fig.update_xaxes(gridcolor=COLORS["grid"], zerolinecolor=COLORS["grid"], linecolor=COLORS["border"])
    fig.update_yaxes(gridcolor=COLORS["grid"], zerolinecolor=COLORS["grid"], linecolor=COLORS["border"])
    return fig


def show(fig):
    st.plotly_chart(fig, width="stretch", theme=None, config={"displayModeBar": False})


def kpi(col, label, value, sub="", color=COLORS["blue"]):
    col.markdown(
        f'<div class="kpi" style="--c:{color}"><div class="kpi-label">{label}</div>'
        f'<div class="kpi-value">{value}</div><div class="kpi-sub">{sub}</div></div>',
        unsafe_allow_html=True,
    )


def section(text):
    st.markdown(f'<div class="section">{text}</div>', unsafe_allow_html=True)


def page_header(title, subtitle):
    st.markdown(f'<p class="page-title">{title}</p><p class="page-sub">{subtitle}</p>', unsafe_allow_html=True)


def risk_level(probability, threshold):
    if probability >= threshold:
        return "Tinggi", COLORS["red"]
    if probability >= 0.6 * threshold:
        return "Sedang", COLORS["amber"]
    return "Rendah", COLORS["green"]


def add_labels(df):
    out = df.copy()
    out["Jenis Kelamin"] = out["SEX"].map(SEX_LABELS)
    out["Pendidikan"] = out["EDUCATION"].map(EDU_LABELS)
    out["Status Nikah"] = out["MARRIAGE"].map(MAR_LABELS)
    out["Kelompok Usia"] = pd.cut(out["AGE"], bins=[20, 30, 40, 50, 60, 80], labels=["21-30", "31-40", "41-50", "51-60", "61+"])
    out["Bulan Telat"] = (out[PAY_COLS] > 0).sum(axis=1)
    out["Status"] = out["DEFAULT"].map({0: "Lancar", 1: "Gagal Bayar"})
    out["Utilisasi"] = (out["BILL_AMT1"] / out["LIMIT_BAL"]).clip(-0.5, 1.5)
    return out


def rate_bar(df, column, title, order=None, height=320):
    rate = df.groupby(column, observed=True)["DEFAULT"].agg(["mean", "size"]).reset_index()
    if order is not None:
        rate[column] = pd.Categorical(rate[column], categories=order, ordered=True)
        rate = rate.sort_values(column)
    rate["mean"] *= 100
    fig = go.Figure(
        go.Bar(
            x=rate[column].astype(str),
            y=rate["mean"],
            marker=dict(color=rate["mean"], colorscale=[[0, COLORS["blue"]], [0.5, COLORS["amber"]], [1, COLORS["red"]]], cmin=0, cmax=max(60, rate["mean"].max())),
            text=[f"{v:.1f}%" for v in rate["mean"]],
            textposition="outside",
            cliponaxis=False,
            customdata=rate["size"],
            hovertemplate="%{x}<br>Gagal bayar: %{y:.1f}%<br>Nasabah: %{customdata:,}<extra></extra>",
        )
    )
    fig.add_hline(y=100 * df["DEFAULT"].mean(), line_dash="dot", line_color=COLORS["muted"])
    fig.update_yaxes(title="Tingkat gagal bayar (%)", range=[0, max(rate["mean"].max() * 1.25, 10)])
    return style(fig, height, f"{title} <span style='font-size:11px;color:{COLORS['muted']}'>· garis putus = rata-rata</span>" if title else None)


def rupiah(value, short=True):
    if short and abs(value) >= 1e9:
        return f"Rp {value / 1e9:.1f} M".replace(".", ",")
    if short and abs(value) >= 1e6:
        return f"Rp {value / 1e6:.1f} jt".replace(".", ",")
    return f"Rp {value:,.0f}".replace(",", ".")


def to_rupiah(df):
    out = df.copy()
    out[MONEY_COLS] = out[MONEY_COLS] * KURS
    return out


def to_ntd(df):
    out = df.copy()
    out[MONEY_COLS] = out[MONEY_COLS] / KURS
    return out


data = add_labels(to_rupiah(load_data()))
models, metadata = load_models()
best_name = metadata["best_model"]

with st.sidebar:
    st.markdown(
        '<div class="brand"><div class="brand-logo">💳</div><div>'
        '<div class="brand-title">Prediksi Gagal Bayar</div><div class="brand-sub">Nasabah Kartu Kredit</div></div></div>',
        unsafe_allow_html=True,
    )
    page = option_menu(
        None,
        ["Ringkasan", "Analisis Data", "Prediksi Nasabah", "Prediksi Massal", "Performa Model"],
        icons=["grid-1x2-fill", "bar-chart-line-fill", "person-badge-fill", "people-fill", "cpu-fill"],
        default_index=0,
        styles={
            "container": {"padding": "0", "background-color": "transparent"},
            "icon": {"color": COLORS["muted"], "font-size": "15px"},
            "nav-link": {
                "font-size": "14px", "font-weight": "500", "color": COLORS["text"], "margin": "3px 0",
                "border-radius": "10px", "padding": "10px 14px", "--hover-color": "#F1F6E4",
            },
            "nav-link-selected": {"background": COLORS["gold"], "color": COLORS["text"], "font-weight": "700"},
        },
    )
    st.markdown("<br>", unsafe_allow_html=True)
    model_name = st.selectbox("Model aktif", list(models), index=list(models).index(best_name))
    st.markdown(
        f'<div class="info-box">Model terbaik: <b>{best_name}</b><br>'
        f'ROC-AUC uji: <b>{metadata["models"][best_name]["metrics"]["ROC-AUC"]:.3f}</b><br><br>'
        'Data: UCI Default of Credit Card Clients (Taiwan, 2005)<br>'
        f'Nilai uang ditampilkan dalam Rupiah (kurs <b>Rp {KURS}/NT$</b>)<br><br>'
        '<b>Kelompok:</b><br>Tarangga Chardaputera (32250091)<br>Jovan Arnold W. S. (32250082)</div>',
        unsafe_allow_html=True,
    )

model = models[model_name]
model_info = metadata["models"][model_name]
threshold = model_info["threshold"]


def hero():
    total = f"{len(data):,}".replace(",", ".")
    rate = f"{100 * data['DEFAULT'].mean():.1f}"
    auc = f"{metadata['models'][best_name]['metrics']['ROC-AUC']:.3f}"
    st.markdown(
        '<div class="hero"><div>'
        '<div class="hero-eyebrow">UAS Kecerdasan Buatan · Klasifikasi Biner</div>'
        '<div class="hero-title">Prediksi <span>Gagal Bayar</span><br>Nasabah Kartu Kredit</div>'
        '<div class="hero-sub">Memperkirakan peluang seorang nasabah gagal membayar tagihan kartu kredit bulan depan, '
        'berdasarkan profil, limit, dan riwayat pembayaran enam bulan terakhir. '
        'Logistic Regression sebagai baseline dibandingkan dengan Random Forest.</div>'
        f'<div class="hero-chips"><span>UCI · Taiwan 2005</span><span>{total} nasabah</span><span>23 fitur</span><span>ROC-AUC {auc}</span></div>'
        '</div>'
        f'<div class="cc cc-stack" style="--c1:#2FA39A;--c2:#0F5450">'
        '<div class="cc-top"><div class="cc-chip"></div><div class="cc-brand">Kartu Kredit</div></div>'
        '<div class="cc-number">•••• •••• •••• 2005</div>'
        f'<div class="cc-bottom"><div>Nasabah<b>{total}</b></div><div>Gagal bayar<b>{rate}%</b></div><div>Model terbaik<b>{best_name}</b></div></div>'
        '</div></div>',
        unsafe_allow_html=True,
    )


def credit_card(prob, level, color, decision):
    limit = rupiah(st.session_state["in_LIMIT_BAL"])
    peluang = f"{100 * prob:.1f}"
    return (
        f'<div class="cc" style="--c1:{color};--c2:#111C16;max-width:none">'
        f'<div class="cc-top"><div class="cc-chip"></div><div class="cc-brand">{decision}</div></div>'
        f'<div><div class="cc-label">Peluang gagal bayar</div><div class="cc-big">{peluang}%</div></div>'
        f'<div class="cc-bottom"><div>Limit<b>{limit}</b></div><div>Risiko<b>{level}</b></div><div>Model<b>{model_name}</b></div></div>'
        '</div>'
    )


def page_overview():
    hero()
    c1, c2, c3, c4 = st.columns(4)
    kpi(c1, "Total Nasabah", f"{len(data):,}".replace(",", "."), "data bersih", COLORS["blue"])
    kpi(c2, "Tingkat Gagal Bayar", f"{100 * data['DEFAULT'].mean():.1f}%", f"{int(data['DEFAULT'].sum()):,} nasabah".replace(",", "."), COLORS["red"])
    kpi(c3, "Rata-rata Limit", rupiah(data["LIMIT_BAL"].mean()), f"median {rupiah(data['LIMIT_BAL'].median())}", COLORS["cyan"])
    kpi(c4, "ROC-AUC Model Terbaik", f"{metadata['models'][best_name]['metrics']['ROC-AUC']:.3f}", best_name, COLORS["green"])

    section("Distribusi Risiko")
    left, right = st.columns([1, 2])
    with left:
        counts = data["Status"].value_counts().reindex(["Lancar", "Gagal Bayar"])
        fig = go.Figure(go.Pie(labels=counts.index, values=counts.values, hole=0.68, marker=dict(colors=[COLORS["blue"], COLORS["red"]]), textinfo="percent", sort=False))
        fig.add_annotation(text=f"<b>{len(data):,}</b><br><span style='font-size:11px;color:{COLORS['muted']}'>nasabah</span>".replace(",", "."), showarrow=False, font=dict(size=20))
        show(style(fig, 340, "Komposisi Kelas"))
    with right:
        pay0 = data.assign(PAY0=data["PAY_0"].clip(upper=4).map(lambda v: PAY_STATUS[v] if v < 4 else "Telat 4+ bulan"))
        order = [PAY_STATUS[k] for k in range(-2, 4)] + ["Telat 4+ bulan"]
        show(rate_bar(pay0, "PAY0", "Tingkat Gagal Bayar per Status Bayar Terakhir (September)", order, 340))

    left, right = st.columns(2)
    with left:
        late = data.groupby("Bulan Telat")["DEFAULT"].agg(["mean", "size"]).reset_index()
        fig = go.Figure(go.Scatter(x=late["Bulan Telat"], y=100 * late["mean"], mode="lines+markers+text", line=dict(color=COLORS["red"], width=3), marker=dict(size=9), text=[f"{v:.0f}%" for v in 100 * late["mean"]], textposition="top center", customdata=late["size"], hovertemplate="%{x} bulan telat<br>Gagal bayar: %{y:.1f}%<br>Nasabah: %{customdata:,}<extra></extra>", fill="tozeroy", fillcolor="rgba(224,83,61,0.10)"))
        fig.update_traces(cliponaxis=False)
        fig.update_xaxes(title="Jumlah bulan telat (6 bulan terakhir)", dtick=1, range=[-0.4, 6.4])
        fig.update_yaxes(title="Tingkat gagal bayar (%)", range=[0, 100])
        show(style(fig, 330, "Semakin Sering Telat, Semakin Berisiko"))
    with right:
        fig = px.histogram(data, x="LIMIT_BAL", color="Status", nbins=50, barmode="overlay", histnorm="percent", opacity=0.65, color_discrete_map={"Lancar": COLORS["blue"], "Gagal Bayar": COLORS["red"]})
        fig.update_xaxes(title="Limit kredit (Rp)")
        fig.update_yaxes(title="% nasabah")
        show(style(fig, 330, "Sebaran Limit Kredit per Status"))


def page_analysis():
    page_header("Analisis Data Interaktif", "Saring nasabah berdasarkan profil untuk melihat bagaimana tingkat gagal bayar berubah.")
    with st.container(border=True):
        f1, f2 = st.columns(2)
        f3, f4 = st.columns(2)
        sexes = f1.pills("Jenis kelamin", list(SEX_LABELS.values()), selection_mode="multi", default=list(SEX_LABELS.values()))
        edus = f3.pills("Pendidikan", list(EDU_LABELS.values()), selection_mode="multi", default=list(EDU_LABELS.values()))
        mars = f2.pills("Status nikah", list(MAR_LABELS.values()), selection_mode="multi", default=list(MAR_LABELS.values()))
        ages = f4.slider("Rentang usia", int(data["AGE"].min()), int(data["AGE"].max()), (int(data["AGE"].min()), int(data["AGE"].max())))
    view = data[
        data["Jenis Kelamin"].isin(sexes)
        & data["Pendidikan"].isin(edus)
        & data["Status Nikah"].isin(mars)
        & data["AGE"].between(*ages)
    ]
    if view.empty:
        st.warning("Tidak ada nasabah yang cocok dengan filter.")
        return

    c1, c2, c3, c4 = st.columns(4)
    overall = data["DEFAULT"].mean()
    diff = view["DEFAULT"].mean() - overall
    kpi(c1, "Nasabah Terpilih", f"{len(view):,}".replace(",", "."), f"{100 * len(view) / len(data):.1f}% dari total", COLORS["blue"])
    kpi(c2, "Tingkat Gagal Bayar", f"{100 * view['DEFAULT'].mean():.1f}%", f"{'▲' if diff > 0 else '▼'} {abs(100 * diff):.1f} poin vs rata-rata", COLORS["red"] if diff > 0 else COLORS["green"])
    kpi(c3, "Median Limit", rupiah(view["LIMIT_BAL"].median()), "kredit yang diberikan", COLORS["cyan"])
    kpi(c4, "Median Utilisasi", f"{100 * view['Utilisasi'].median():.0f}%", "tagihan ÷ limit", COLORS["violet"])

    section("Tingkat Gagal Bayar per Segmen")
    left, right = st.columns(2)
    with left:
        show(rate_bar(view, "Pendidikan", "Berdasarkan Pendidikan", list(EDU_LABELS.values())))
    with right:
        show(rate_bar(view, "Kelompok Usia", "Berdasarkan Kelompok Usia", ["21-30", "31-40", "41-50", "51-60", "61+"]))
    left, right = st.columns(2)
    with left:
        show(rate_bar(view, "Status Nikah", "Berdasarkan Status Nikah", list(MAR_LABELS.values())))
    with right:
        fig = px.box(view, x="Status", y="Utilisasi", color="Status", points=False, color_discrete_map={"Lancar": COLORS["blue"], "Gagal Bayar": COLORS["red"]}, category_orders={"Status": ["Lancar", "Gagal Bayar"]})
        fig.update_layout(showlegend=False)
        fig.update_yaxes(title="Tagihan ÷ limit", tickformat=".0%")
        fig.update_xaxes(title="")
        show(style(fig, 320, "Rasio Pemakaian Limit"))

    section("Korelasi Fitur terhadap Gagal Bayar")
    corr = view[metadata["features"] + ["DEFAULT"]].corr()["DEFAULT"].drop("DEFAULT").sort_values()
    fig = go.Figure(go.Bar(x=corr.values, y=[FEATURE_LABELS.get(i, i) for i in corr.index], orientation="h", marker_color=[COLORS["red"] if v > 0 else COLORS["blue"] for v in corr.values], hovertemplate="%{y}: %{x:.3f}<extra></extra>"))
    fig.update_xaxes(title="Koefisien korelasi Pearson")
    show(style(fig, 560, "Fitur riwayat pembayaran paling berkorelasi dengan gagal bayar"))


def apply_preset(name):
    for key, value in PRESETS[name].items():
        st.session_state[f"in_{key}"] = value * KURS if key in MONEY_COLS else value


def input_frame():
    return to_ntd(pd.DataFrame([{f: st.session_state[f"in_{f}"] for f in metadata["features"]}]))


def lr_contributions(row):
    lr = models["Logistic Regression"]
    values = lr.siapkan(row)[0] * lr.model.coef_[0]
    grouped = {}
    for name, value in zip(lr.kolom, values):
        base = next((f for f in metadata["features"] if name == f or name.startswith(f + "_")), name)
        grouped[base] = grouped.get(base, 0.0) + value
    return pd.Series(grouped).sort_values(key=abs, ascending=False)


def page_predict():
    page_header("Prediksi Risiko Nasabah", "Masukkan data satu nasabah untuk memperkirakan peluang gagal bayar bulan depan.")
    if "in_LIMIT_BAL" not in st.session_state:
        apply_preset("Risiko Sedang")

    st.markdown('<span style="color:#6B7468;font-size:.85rem">Isi cepat dengan contoh profil:</span>', unsafe_allow_html=True)
    p1, p2, p3, _ = st.columns([1, 1, 1, 3])
    p1.button("🟢 Risiko Rendah", on_click=apply_preset, args=("Risiko Rendah",), width="stretch")
    p2.button("🟡 Risiko Sedang", on_click=apply_preset, args=("Risiko Sedang",), width="stretch")
    p3.button("🔴 Risiko Tinggi", on_click=apply_preset, args=("Risiko Tinggi",), width="stretch")

    with st.form("predict_form"):
        tab1, tab2, tab3 = st.tabs(["👤 Profil Nasabah", "📅 Riwayat Status Bayar", "💰 Tagihan & Pembayaran"])
        with tab1:
            a, b, c = st.columns(3)
            a.number_input("Limit kredit (Rp)", min_value=10000 * KURS, max_value=1000000 * KURS, step=1000000, key="in_LIMIT_BAL")
            b.number_input("Usia", min_value=21, max_value=79, step=1, key="in_AGE")
            c.selectbox("Jenis kelamin", list(SEX_LABELS), format_func=SEX_LABELS.get, key="in_SEX")
            a.selectbox("Pendidikan", list(EDU_LABELS), format_func=EDU_LABELS.get, key="in_EDUCATION")
            b.selectbox("Status nikah", list(MAR_LABELS), format_func=MAR_LABELS.get, key="in_MARRIAGE")
        with tab2:
            cols = st.columns(3)
            for i, (col, month) in enumerate(zip(PAY_COLS, MONTHS)):
                cols[i % 3].selectbox(f"Status {month}", list(PAY_STATUS), format_func=lambda v: f"{v:+d} · {PAY_STATUS[v]}" if v else f"0 · {PAY_STATUS[v]}", key=f"in_{col}")
        with tab3:
            head1, head2 = st.columns(2)
            head1.markdown("**Jumlah tagihan (Rp)**")
            head2.markdown("**Jumlah yang dibayar (Rp)**")
            for bill, pay, month in zip(BILL_COLS, PAYAMT_COLS, MONTHS):
                l, r = st.columns(2)
                l.number_input(f"Tagihan {month}", step=500000, key=f"in_{bill}")
                r.number_input(f"Dibayar {month}", min_value=0, step=100000, key=f"in_{pay}")
        submitted = st.form_submit_button("Hitung Risiko", type="primary", width="stretch")

    if not submitted and "last_prediction" not in st.session_state:
        return
    row = input_frame()
    st.session_state["last_prediction"] = True

    probs = {name: float(m.predict_proba(row)[0, 1]) for name, m in models.items()}
    prob = probs[model_name]
    level, color = risk_level(prob, threshold)
    decision = "Gagal Bayar" if prob >= threshold else "Lancar"
    advice = {
        "Tinggi": "Pertimbangkan penurunan limit, penagihan dini, atau penawaran restrukturisasi.",
        "Sedang": "Pantau ketat transaksi dan pembayaran nasabah pada bulan berikutnya.",
        "Rendah": "Profil pembayaran sehat; nasabah layak dipertahankan.",
    }[level]

    section("Hasil Penilaian")
    left, mid, right = st.columns([1.1, 1.2, 1.3])
    with left:
        st.markdown(credit_card(prob, level, color, decision), unsafe_allow_html=True)
        st.markdown(f'<br><div class="info-box"><b>Saran tindakan:</b> {advice}</div>', unsafe_allow_html=True)
        st.markdown("<br>", unsafe_allow_html=True)
        for name, p in probs.items():
            lv, cl = risk_level(p, metadata["models"][name]["threshold"])
            st.markdown(f'<div class="info-box" style="margin-bottom:.5rem">{name}: <b>{100 * p:.1f}%</b> &nbsp;<span class="badge" style="--c:{cl}">{lv}</span></div>', unsafe_allow_html=True)
    with mid:
        fig = go.Figure(
            go.Indicator(
                mode="gauge+number",
                value=100 * prob,
                number=dict(suffix="%", font=dict(size=46, color=color)),
                gauge=dict(
                    axis=dict(range=[0, 100], tickcolor=COLORS["muted"]),
                    bar=dict(color=color, thickness=0.28),
                    bgcolor="rgba(0,0,0,0)",
                    borderwidth=0,
                    steps=[
                        dict(range=[0, 60 * threshold], color="rgba(109,184,31,0.18)"),
                        dict(range=[60 * threshold, 100 * threshold], color="rgba(226,161,11,0.18)"),
                        dict(range=[100 * threshold, 100], color="rgba(224,83,61,0.18)"),
                    ],
                    threshold=dict(line=dict(color=COLORS["text"], width=3), thickness=0.8, value=100 * threshold),
                ),
            )
        )
        fig = style(fig, 300, "Probabilitas Gagal Bayar")
        fig.update_layout(margin=dict(l=45, r=45))
        show(fig)
    with right:
        contrib = lr_contributions(row).head(7).iloc[::-1]
        fig = go.Figure(go.Bar(x=contrib.values, y=[FEATURE_LABELS.get(i, i) for i in contrib.index], orientation="h", marker_color=[COLORS["red"] if v > 0 else COLORS["green"] for v in contrib.values], hovertemplate="%{y}: %{x:+.3f}<extra></extra>"))
        fig.update_xaxes(title="Merah naik · Hijau turun")
        show(style(fig, 300, "Faktor Risiko Utama (LR)"))

    section("Riwayat 6 Bulan Nasabah")
    hist = pd.DataFrame({
        "Bulan": MONTHS[::-1],
        "Tagihan": [st.session_state[f"in_{c}"] for c in BILL_COLS][::-1],
        "Dibayar": [st.session_state[f"in_{c}"] for c in PAYAMT_COLS][::-1],
        "Status": [st.session_state[f"in_{c}"] for c in PAY_COLS][::-1],
    })
    fig = go.Figure()
    fig.add_bar(x=hist["Bulan"], y=hist["Tagihan"], name="Tagihan", marker_color=COLORS["blue"])
    fig.add_bar(x=hist["Bulan"], y=hist["Dibayar"], name="Dibayar", marker_color=COLORS["green"])
    fig.add_scatter(x=hist["Bulan"], y=hist["Status"], name="Status bayar", yaxis="y2", mode="lines+markers", line=dict(color=COLORS["amber"], width=3), marker=dict(size=9))
    fig.update_layout(barmode="group", yaxis=dict(title="Rupiah"), yaxis2=dict(title="Status bayar (≥1 = telat)", overlaying="y", side="right", range=[-2.5, 8.5], tickmode="array", tickvals=[-2, 0, 2, 4, 6, 8], showgrid=False))
    fig = style(fig, 330)
    fig.update_layout(margin=dict(r=70))
    show(fig)


def page_batch():
    page_header("Prediksi Massal", "Unggah file CSV berisi banyak nasabah untuk dinilai sekaligus.")
    template = to_rupiah(test_data()[metadata["features"] + ["DEFAULT"]].sample(50, random_state=7))
    c1, c2 = st.columns([3, 1])
    c1.markdown(
        f'<div class="info-box">File CSV harus memiliki kolom: <b>{", ".join(metadata["features"])}</b>. '
        'Nilai uang (<b>LIMIT_BAL, BILL_AMT*, PAY_AMT*</b>) diisi dalam <b>Rupiah</b>. Kolom <b>DEFAULT</b> (1 = gagal bayar) opsional. Jika ada, dashboard juga menghitung akurasi prediksi. '
        'Contoh 50 nasabah diambil dari <b>data uji</b> yang tidak pernah dilihat model saat pelatihan.</div>',
        unsafe_allow_html=True,
    )
    c2.download_button("⬇ Unduh contoh CSV", template.to_csv(index=False), "contoh_nasabah.csv", "text/csv", width="stretch")
    uploaded = st.file_uploader("Unggah CSV", type="csv", label_visibility="collapsed")
    use_sample = st.toggle("Gunakan contoh 50 nasabah", value=uploaded is None)

    if uploaded is not None and not use_sample:
        batch = pd.read_csv(uploaded)
    elif use_sample:
        batch = template.reset_index(drop=True)
    else:
        return

    missing = [f for f in metadata["features"] if f not in batch.columns]
    if missing:
        st.error(f"Kolom berikut tidak ditemukan: {', '.join(missing)}")
        return

    prob = model.predict_proba(to_ntd(batch[metadata["features"]]))[:, 1]
    result = batch.copy()
    result.insert(0, "PROBABILITAS_GAGAL_BAYAR", prob.round(4))
    result.insert(1, "PREDIKSI", np.where(prob >= threshold, "Gagal Bayar", "Lancar"))
    result.insert(2, "KATEGORI_RISIKO", [risk_level(p, threshold)[0] for p in prob])

    counts = result["KATEGORI_RISIKO"].value_counts()
    c1, c2, c3, c4 = st.columns(4)
    kpi(c1, "Jumlah Nasabah", f"{len(result):,}".replace(",", "."), model_name, COLORS["blue"])
    kpi(c2, "Risiko Tinggi", f"{counts.get('Tinggi', 0)}", f"{100 * counts.get('Tinggi', 0) / len(result):.1f}%", COLORS["red"])
    kpi(c3, "Risiko Sedang", f"{counts.get('Sedang', 0)}", f"{100 * counts.get('Sedang', 0) / len(result):.1f}%", COLORS["amber"])
    kpi(c4, "Risiko Rendah", f"{counts.get('Rendah', 0)}", f"{100 * counts.get('Rendah', 0) / len(result):.1f}%", COLORS["green"])

    if "DEFAULT" in result.columns:
        acc = (result["PREDIKSI"].eq("Gagal Bayar").astype(int) == result["DEFAULT"]).mean()
        caught = ((result["PREDIKSI"] == "Gagal Bayar") & (result["DEFAULT"] == 1)).sum()
        st.markdown(f'<br><div class="info-box">Data memiliki label asli: akurasi <b>{100 * acc:.1f}%</b>, '
                    f'nasabah gagal bayar yang terdeteksi <b>{caught} dari {int(result["DEFAULT"].sum())}</b>.</div>', unsafe_allow_html=True)

    section("Sebaran Probabilitas")
    left, right = st.columns([2, 1])
    with left:
        fig = px.histogram(result, x="PROBABILITAS_GAGAL_BAYAR", color="KATEGORI_RISIKO", nbins=25, color_discrete_map={"Rendah": COLORS["green"], "Sedang": COLORS["amber"], "Tinggi": COLORS["red"]}, category_orders={"KATEGORI_RISIKO": ["Rendah", "Sedang", "Tinggi"]})
        fig.add_vline(x=threshold, line_dash="dash", line_color=COLORS["text"], annotation_text=f"threshold {threshold:.2f}")
        fig.update_xaxes(title="Probabilitas gagal bayar", range=[0, 1])
        show(style(fig, 320))
    with right:
        order = ["Rendah", "Sedang", "Tinggi"]
        fig = go.Figure(go.Pie(labels=order, values=[counts.get(k, 0) for k in order], hole=0.6, marker=dict(colors=[COLORS["green"], COLORS["amber"], COLORS["red"]]), sort=False))
        show(style(fig, 320))

    section("Hasil Prediksi")
    st.dataframe(
        result.sort_values("PROBABILITAS_GAGAL_BAYAR", ascending=False),
        hide_index=True,
        height=420,
        column_config={"PROBABILITAS_GAGAL_BAYAR": st.column_config.ProgressColumn("Probabilitas Gagal Bayar", min_value=0, max_value=1, format="%.2f")},
    )
    st.download_button("⬇ Unduh hasil prediksi", result.to_csv(index=False), "hasil_prediksi.csv", "text/csv", type="primary")


def page_models():
    page_header("Performa Model", "Perbandingan Logistic Regression (baseline) dan Random Forest (pembanding) pada data uji.")
    names = list(metadata["models"])
    metric_names = ["ROC-AUC", "PR-AUC", "Recall", "Precision", "F1-Score", "Accuracy"]
    cols = st.columns(4)
    for col, metric in zip(cols, ["ROC-AUC", "Recall", "Precision", "F1-Score"]):
        values = {n: metadata["models"][n]["metrics"][metric] for n in names}
        winner = max(values, key=values.get)
        kpi(col, metric, f"{values[winner]:.3f}", f"terbaik: {winner}", MODEL_COLORS[winner])

    section("Perbandingan Metrik")
    left, right = st.columns([1.3, 1])
    with left:
        fig = go.Figure()
        for n in names:
            vals = [metadata["models"][n]["metrics"][m] for m in metric_names]
            fig.add_bar(x=metric_names, y=vals, name=n, marker_color=MODEL_COLORS[n], text=[f"{v:.3f}" for v in vals], textposition="outside")
        fig.update_yaxes(range=[0, 1.05])
        show(style(fig, 360, "Metrik pada Data Uji (threshold 0,5)"))
    with right:
        rows = []
        for n in names:
            info = metadata["models"][n]
            rows.append({"Model": n, "Threshold": round(info["threshold"], 3), **{m: round(info["metrics"][m], 4) for m in metric_names}})
        st.dataframe(pd.DataFrame(rows).set_index("Model").T)

    section("Kurva ROC dan Precision-Recall")
    left, right = st.columns(2)
    with left:
        fig = go.Figure()
        for n in names:
            c = metadata["models"][n]["roc_curve"]
            fig.add_scatter(x=c["x"], y=c["y"], name=f"{n} ({metadata['models'][n]['metrics']['ROC-AUC']:.3f})", line=dict(color=MODEL_COLORS[n], width=3))
        fig.add_scatter(x=[0, 1], y=[0, 1], name="Acak", line=dict(color=COLORS["muted"], dash="dot"))
        fig.update_xaxes(title="False positive rate")
        fig.update_yaxes(title="True positive rate")
        show(style(fig, 380, "Kurva ROC"))
    with right:
        fig = go.Figure()
        for n in names:
            c = metadata["models"][n]["pr_curve"]
            fig.add_scatter(x=c["x"], y=c["y"], name=f"{n} ({metadata['models'][n]['metrics']['PR-AUC']:.3f})", line=dict(color=MODEL_COLORS[n], width=3))
        fig.add_hline(y=data["DEFAULT"].mean(), line_dash="dot", line_color=COLORS["muted"])
        fig.update_xaxes(title="Recall")
        fig.update_yaxes(title="Precision")
        show(style(fig, 380, "Kurva Precision-Recall"))

    section("Confusion Matrix")
    cols = st.columns(2)
    for col, n in zip(cols, names):
        cm = np.array(metadata["models"][n]["confusion_matrix"])
        pct = cm / cm.sum(axis=1, keepdims=True)
        text = [[f"<b>{cm[i, j]:,}</b><br>{100 * pct[i, j]:.1f}%" for j in range(2)] for i in range(2)]
        fig = go.Figure(go.Heatmap(z=pct, x=["Prediksi: Lancar", "Prediksi: Gagal Bayar"], y=["Aktual: Lancar", "Aktual: Gagal Bayar"], text=text, texttemplate="%{text}", colorscale=[[0, COLORS["card"]], [1, MODEL_COLORS[n]]], showscale=False, hoverinfo="skip"))
        fig.update_yaxes(autorange="reversed")
        with col:
            show(style(fig, 330, f"{n} · threshold {metadata['models'][n]['threshold']:.2f}"))

    section("Fitur Paling Penting")
    left, right = st.columns(2)
    with left:
        coef = pd.Series(metadata["models"]["Logistic Regression"]["coefficients"]).sort_values(key=abs).tail(12)
        fig = go.Figure(go.Bar(x=coef.values, y=coef.index, orientation="h", marker_color=[COLORS["red"] if v > 0 else COLORS["blue"] for v in coef.values]))
        fig.update_xaxes(title="Koefisien (merah = menaikkan risiko)")
        show(style(fig, 420, "Koefisien Logistic Regression"))
    with right:
        imp = pd.Series(metadata["models"]["Random Forest"]["feature_importance"]).sort_values().tail(12)
        fig = go.Figure(go.Bar(x=imp.values, y=imp.index, orientation="h", marker_color=COLORS["green"]))
        fig.update_xaxes(title="Mean decrease in impurity")
        show(style(fig, 420, "Feature Importance Random Forest"))

    section("Hyperparameter Terbaik")
    cols = st.columns(2)
    for col, n in zip(cols, names):
        params = metadata["models"][n]["best_params"]
        items = "".join(f"<li><b>{k}</b>: {v}</li>" for k, v in params.items())
        col.markdown(f'<div class="info-box"><b style="color:{MODEL_COLORS[n]}">{n}</b><ul style="margin:.5rem 0 0">{items}</ul></div>', unsafe_allow_html=True)


{
    "Ringkasan": page_overview,
    "Analisis Data": page_analysis,
    "Prediksi Nasabah": page_predict,
    "Prediksi Massal": page_batch,
    "Performa Model": page_models,
}[page]()
