# -*- coding: utf-8 -*-
"""Dashboard deteksi sampah pantai: perbandingan YOLOv8s dan YOLO11s.

Jalankan:  streamlit run app.py
"""
import glob
import math
import os
import random
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st
import yaml
from PIL import Image, ImageDraw, ImageFont, ImageOps

# ----------------------------------------------------------------------------
# Konfigurasi
# ----------------------------------------------------------------------------
APP_DIR = Path(__file__).parent
MODEL_ROOT = APP_DIR / "models"

NAVY = "#07202E"
SEA = "#2FB4E9"      # YOLOv8s
CORAL = "#FF7A59"    # YOLO11s
SAND = "#F2C879"

MODELS = {
    "YOLOv8s": {"dir": MODEL_ROOT / "model_yolov8s", "color": SEA},
    "YOLO11s": {"dir": MODEL_ROOT / "model_yolov11s", "color": CORAL},
}
COLOR_SCALE = alt.Scale(
    domain=list(MODELS.keys()), range=[m["color"] for m in MODELS.values()]
)
CLASS_NAME = "sampah_pantai"

# Komposisi dataset (sesuai penjelasan di jurnal; angka sumber sendiri perkiraan)
KOMPOSISI = pd.DataFrame(
    {
        "Tahap": [
            "Dataset bawaan Roboflow (litter)",
            "Data sendiri, anotasi manual",
            "Gabungan kedua sumber",
            "Setelah preprocessing dan augmentasi",
        ],
        "Gambar": [1121, 400, 1532, 3215],
        "Keterangan": ["sekitar", "sekitar", "tepat", "tepat"],
    }
)


def _compat(fn):
    """Pakai width='stretch' (Streamlit baru); kalau versi lama menolak, pakai use_container_width."""
    def wrapper(*a, **k):
        if k.get("width") == "stretch":
            try:
                return fn(*a, **k)
            except Exception:  # noqa: BLE001
                k.pop("width")
                k["use_container_width"] = True
                return fn(*a, **k)
        return fn(*a, **k)
    return wrapper


for _n in ("image", "dataframe", "altair_chart"):
    setattr(st, _n, _compat(getattr(st, _n)))

st.set_page_config(
    page_title="Deteksi sampah pantai",
    page_icon="🌊",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ----------------------------------------------------------------------------
# Tampilan
# ----------------------------------------------------------------------------
CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Bricolage+Grotesque:opsz,wght@12..96,500;12..96,700&family=Figtree:wght@400;500;600&display=swap');

html, body, [class*="css"], .stApp, .stMarkdown, p, li, label, span, div {
  font-family: 'Figtree', system-ui, sans-serif;
}
h1, h2, h3, h4, .ph-title, .card-title, .tile .v {
  font-family: 'Bricolage Grotesque', 'Figtree', sans-serif !important;
  letter-spacing: -0.01em; color: #EAF4F5;
}
h3 { font-size: 1.25rem !important; margin-top: .6rem; }
.stApp {
  background:
    radial-gradient(1100px 520px at 88% -8%, rgba(47,180,233,.16), transparent 60%),
    radial-gradient(900px 480px at -5% 105%, rgba(255,122,89,.10), transparent 60%),
    #07202E;
}
.block-container { padding: 1.1rem 2rem 2.5rem 2rem; max-width: 100% !important; }
header[data-testid="stHeader"] { background: transparent; }
[data-testid="stVerticalBlock"] { gap: .85rem; }

/* Sidebar */
section[data-testid="stSidebar"] { background: #051722; border-right: 1px solid #12384B; }
section[data-testid="stSidebar"] * { color: #D5E6E8; }
section[data-testid="stSidebar"] hr { border-color: #12384B; }
section[data-testid="stSidebar"] [role="radiogroup"] { gap: .2rem; }
section[data-testid="stSidebar"] [role="radiogroup"] label {
  padding: .5rem .75rem; border-radius: 10px; width: 100%; border: 1px solid transparent;
}
section[data-testid="stSidebar"] [role="radiogroup"] label:hover { background: rgba(255,255,255,.06); }
section[data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) {
  background: rgba(255,122,89,.16); border-color: rgba(255,122,89,.6);
}
.side-brand { font-family:'Bricolage Grotesque',sans-serif; font-size:1.3rem;
  font-weight:700; line-height:1.15; color:#fff !important; }
.side-note { font-size:.84rem; color:#8FB0B8 !important; line-height:1.5; }

/* Header halaman: judul di dalam kotak deteksi */
.ph { display:flex; align-items:flex-end; justify-content:space-between; gap:1rem;
  margin: .4rem 0 .6rem 0; }
.ph-box { position:relative; border:2px dashed #FF7A59; border-radius:6px;
  padding: 1.05rem 1.4rem .85rem 1.4rem; background: rgba(255,122,89,.05); max-width: 70%; }
.ph-box .tag { position:absolute; left:-2px; top:-26px; background:#FF7A59; color:#07202E;
  font-size:.8rem; font-weight:700; padding:3px 10px; border-radius:4px 4px 0 0; }
.ph-title { font-size:1.9rem; font-weight:700; line-height:1.1; margin:0; }
.ph-sub { color:#9FC0C7; font-size:1rem; margin:.3rem 0 0 0; }
.chips { display:flex; gap:.5rem; flex-wrap:wrap; justify-content:flex-end; }
.chip { padding:4px 12px; border-radius:99px; font-size:.84rem; font-weight:600;
  border:1px solid #1E4B60; background:#0E3144; color:#CFE3E6; }
.chip.a { border-color:#2FB4E9; color:#2FB4E9; }
.chip.b { border-color:#FF7A59; color:#FF7A59; }

/* Tile KPI */
.tiles { display:grid; grid-template-columns: repeat(4, 1fr); gap:.8rem; }
.tile { background:#0E3144; border:1px solid #1B4A5F; border-radius:14px; padding:.85rem 1.1rem; }
.tile .v { font-size:1.9rem; font-weight:700; line-height:1.1; color:#F2C879 !important; }
.tile .l { font-size:.86rem; color:#9FC0C7; }

/* Kartu model */
.card { background:#0E3144; border:1px solid #1B4A5F; border-radius:16px; padding: 1rem 1.2rem; margin-bottom:.7rem; }
.card.v8  { border-left: 6px solid #2FB4E9; }
.card.v11 { border-left: 6px solid #FF7A59; }
.card-title { font-size:1.25rem; font-weight:700; margin:0; }
.card-sub { color:#9FC0C7; font-size:.86rem; margin-bottom:.6rem; }
.kpis { display:grid; grid-template-columns: repeat(5, 1fr); gap:.5rem; }
.kpi .v { font-family:'Bricolage Grotesque',sans-serif; font-size:1.45rem;
  font-weight:700; color:#fff; line-height:1.1; }
.kpi .l { font-size:.78rem; color:#9FC0C7; }
.pill { display:inline-block; padding:2px 11px; border-radius:99px; font-size:.84rem;
  font-weight:700; color:#07202E; }
.note { background:#0E3144; border:1px solid #1B4A5F; border-left:5px solid #F2C879;
  border-radius:10px; padding:.75rem 1rem; color:#D5E6E8; font-size:.94rem; }
.note b, .note code { color:#F2C879; }
.tbl { width:100%; border-collapse:collapse; background:#0E3144; border-radius:12px;
  overflow:hidden; border:1px solid #1B4A5F; font-size:.95rem; }
.tbl th { background:#12384B; color:#fff; text-align:left; padding:.6rem .8rem; font-weight:600; }
.tbl td { padding:.5rem .8rem; border-top:1px solid #1B4A5F; color:#D5E6E8; }
.tbl td.best { font-weight:700; color:#07202E; background:#F2C879; }

/* Komponen bawaan */
div[data-testid="stMetric"] { background:#0E3144; border:1px solid #1B4A5F;
  border-radius:14px; padding:.7rem 1rem; }
div[data-testid="stExpander"] { background:#0E3144; border:1px solid #1B4A5F; border-radius:12px; }
.stButton button, .stDownloadButton button { border-radius:10px; font-weight:600; }
.stTabs [data-baseweb="tab"] { font-weight:600; }
.stTabs [aria-selected="true"] { color:#FF7A59; }
[data-testid="stImage"] img { border-radius: 10px; }

/* Paksa teks terang di atas latar gelap, apa pun isi config.toml */
.stApp h1, .stApp h2, .stApp h3, .stApp h4, .stApp .ph-title { color:#EAF4F5 !important; }
.stApp [data-testid="stMarkdownContainer"] p,
.stApp [data-testid="stMarkdownContainer"] li,
.stApp [data-testid="stWidgetLabel"] p,
.stApp [data-testid="stWidgetLabel"] label,
.stApp [data-testid="stCaptionContainer"],
.stApp [data-testid="stCaptionContainer"] p { color:#D5E6E8 !important; }
.stApp .ph-box .ph-sub { color:#9FC0C7 !important; }
.stApp .note, .stApp .note p { color:#D5E6E8 !important; }
.stApp .note b, .stApp .note code { color:#F2C879 !important; }
.stApp [data-testid="stMetric"] * { color:#E6F1F2 !important; }
.stApp .stTabs [data-baseweb="tab"] { color:#CFE3E6 !important; }
.stApp .stTabs [aria-selected="true"] { color:#FF7A59 !important; }
.stApp .tile .l, .stApp .kpi .l, .stApp .card-sub { color:#9FC0C7 !important; }
.stApp .kpi .v { color:#FFFFFF !important; }
.stApp .card-title { color:#EAF4F5 !important; }
@media (max-width: 900px) { .tiles { grid-template-columns: repeat(2, 1fr); } .ph-box { max-width:100%; } }
@media (prefers-reduced-motion: reduce) { * { transition: none !important; animation: none !important; } }
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)

def hero(title: str, sub: str, with_box: bool = True, chips: bool = True):
    chip_html = (
        '<div class="chips"><span class="chip a">YOLOv8s</span>'
        '<span class="chip b">YOLO11s</span><span class="chip">1 kelas</span></div>'
        if chips else ""
    )
    st.markdown(
        f'<div class="ph"><div class="ph-box"><span class="tag">{CLASS_NAME}</span>'
        f'<h1 class="ph-title">{title}</h1><p class="ph-sub">{sub}</p></div>{chip_html}</div>',
        unsafe_allow_html=True,
    )


# ----------------------------------------------------------------------------
# Fungsi pembantu
# ----------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def load_results(model_dir: str) -> pd.DataFrame | None:
    path = Path(model_dir) / "results.csv"
    if not path.exists():
        return None
    df = pd.read_csv(path)
    df.columns = [c.strip() for c in df.columns]
    df = df.rename(
        columns={
            "metrics/precision(B)": "Precision",
            "metrics/recall(B)": "Recall",
            "metrics/mAP50(B)": "mAP@50",
            "metrics/mAP50-95(B)": "mAP@50:95",
            "train/box_loss": "Train box loss",
            "train/cls_loss": "Train cls loss",
            "train/dfl_loss": "Train dfl loss",
            "val/box_loss": "Val box loss",
            "val/cls_loss": "Val cls loss",
            "val/dfl_loss": "Val dfl loss",
        }
    )
    p, r = df["Precision"], df["Recall"]
    df["F1-Score"] = np.where((p + r) > 0, 2 * p * r / (p + r), 0.0)
    # Ultralytics memilih best.pt dari fitness = 0.1*mAP50 + 0.9*mAP50-95
    df["fitness"] = 0.1 * df["mAP@50"] + 0.9 * df["mAP@50:95"]
    return df


def best_row(df: pd.DataFrame) -> pd.Series:
    return df.loc[df["fitness"].idxmax()]


@st.cache_resource(show_spinner="Memuat model...")
def load_model(weights_path: str):
    from ultralytics import YOLO  # impor di sini agar halaman lain tetap jalan

    model = YOLO(weights_path)
    model.predict(np.zeros((640, 640, 3), dtype=np.uint8), verbose=False)  # pemanasan
    return model


def draw_boxes(img, xyxy, confs, color, show_label=True, label=CLASS_NAME):
    out = img.copy().convert("RGB")
    d = ImageDraw.Draw(out)
    side = min(out.size)
    lw = max(2, int(side / 260))
    fsize = max(12, int(side / 42))
    try:
        font = ImageFont.load_default(size=fsize)
    except TypeError:
        font = ImageFont.load_default()
    for box, c in zip(xyxy, confs):
        x1, y1, x2, y2 = [float(v) for v in box]
        d.rectangle([x1, y1, x2, y2], outline=color, width=lw)
        if show_label:
            txt = f"{label} {c:.2f}" if c is not None else label
            bb = d.textbbox((0, 0), txt, font=font)
            tw, th = bb[2] - bb[0], bb[3] - bb[1]
            ty = max(0, y1 - th - 8)
            d.rectangle([x1, ty, x1 + tw + 10, ty + th + 8], fill=color)
            d.text((x1 + 5, ty + 3), txt, fill="white", font=font)
    return out


def read_yolo_labels(path: str):
    boxes = []
    if os.path.exists(path):
        with open(path) as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) >= 5:
                    boxes.append([float(x) for x in parts[1:5]])
    return boxes


def find_dataset_root() -> Path | None:
    """Cari folder dataset (yang berisi data.yaml) di samping app.py."""
    candidates = [APP_DIR / "dataset", APP_DIR / "litter-2"]
    candidates += [p.parent for p in APP_DIR.glob("*/data.yaml")]
    candidates += [p.parent for p in APP_DIR.glob("*/*/data.yaml")
                   if "models" not in p.parts]
    for c in candidates:
        if (c / "data.yaml").exists():
            return c
    return None


@st.cache_data(show_spinner="Membaca isi dataset...")
def scan_dataset(root: str):
    root_p = Path(root)
    cfg = yaml.safe_load(open(root_p / "data.yaml"))
    names = cfg.get("names", [CLASS_NAME])
    if isinstance(names, dict):
        names = list(names.values())
    splits = {}
    for label, aliases in {
        "Train": ["train"],
        "Validasi": ["valid", "val"],
        "Uji": ["test"],
    }.items():
        for a in aliases:
            img_dir = root_p / a / "images"
            if img_dir.exists():
                files = sorted(
                    f for ext in ("jpg", "jpeg", "png", "webp")
                    for f in glob.glob(str(img_dir / f"*.{ext}"))
                )
                lbl_dir = root_p / a / "labels"
                rows = []
                for f in files:
                    stem = Path(f).stem
                    n = len(read_yolo_labels(str(lbl_dir / f"{stem}.txt")))
                    rows.append((f, str(lbl_dir / f"{stem}.txt"), n))
                splits[label] = rows
                break
    return names, splits


def image_thumb(path: str, max_side=720):
    img = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
    img.thumbnail((max_side, max_side))
    return img


def metric_cards(rows: dict, stack: bool = False):
    """Dua kartu model dengan lima metrik utama."""
    cols = [st.container(), st.container()] if stack else st.columns(2, gap="medium")
    for col, (name, info) in zip(cols, MODELS.items()):
        r = rows.get(name)
        cls = "v8" if name == "YOLOv8s" else "v11"
        with col:
            if r is None:
                st.markdown(
                    f'<div class="card {cls}"><div class="card-title">{name}</div>'
                    f'<div class="card-sub">results.csv tidak ditemukan.</div></div>',
                    unsafe_allow_html=True,
                )
                continue
            kp = "".join(
                f'<div class="kpi"><div class="v">{r[k]:.3f}</div><div class="l">{k}</div></div>'
                for k in ["mAP@50", "mAP@50:95", "Precision", "Recall", "F1-Score"]
            )
            st.markdown(
                f'<div class="card {cls}"><div class="card-title">{name}</div>'
                f'<div class="card-sub">Epoch terbaik: {int(r["epoch"])} dari 50</div>'
                f'<div class="kpis">{kp}</div></div>',
                unsafe_allow_html=True,
            )


# ----------------------------------------------------------------------------
# Sidebar
# ----------------------------------------------------------------------------
with st.sidebar:
    st.markdown('<div class="side-brand">Deteksi sampah pantai</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="side-note">YOLOv8s dan YOLO11s pada citra pesisir, satu kelas: '
        f"{CLASS_NAME}.</div>",
        unsafe_allow_html=True,
    )
    st.divider()
    page = st.radio(
        "Menu",
        ["Ringkasan", "Isi dataset", "Coba deteksi", "Perbandingan model"],
        label_visibility="collapsed",
    )
    st.divider()
    st.markdown(
        '<div class="side-note">Metrik di dashboard ini berasal dari validasi saat training, '
        "kecuali tabel hasil data uji yang kamu unggah di halaman Perbandingan model.</div>",
        unsafe_allow_html=True,
    )

results = {n: load_results(str(m["dir"])) for n, m in MODELS.items()}
best = {n: (best_row(df) if df is not None else None) for n, df in results.items()}

# ----------------------------------------------------------------------------
# Halaman: Ringkasan
# ----------------------------------------------------------------------------
if page == "Ringkasan":
    hero(
        "Mana yang lebih baik mendeteksi sampah pantai?",
        "YOLOv8s dan YOLO11s dilatih pada dataset satu kelas: model hanya menjawab ada sampah atau tidak, dan di mana letaknya.",
    )
    tiles = [
        ("3.215", "gambar setelah augmentasi"),
        ("1", f"kelas ({CLASS_NAME})"),
        ("50", "epoch training"),
        ("640", "piksel ukuran citra"),
    ]
    st.markdown(
        '<div class="tiles">' + "".join(
            f'<div class="tile"><div class="v">{v}</div><div class="l">{l}</div></div>' for v, l in tiles
        ) + "</div>",
        unsafe_allow_html=True,
    )

    left, right = st.columns([1, 1.25], gap="medium")
    with left:
        metric_cards(best, stack=True)
        if all(b is not None for b in best.values()):
            d50 = best["YOLO11s"]["mAP@50"] - best["YOLOv8s"]["mAP@50"]
            d95 = best["YOLO11s"]["mAP@50:95"] - best["YOLOv8s"]["mAP@50:95"]
            unggul = lambda d: "YOLO11s" if d > 0 else "YOLOv8s"
            st.markdown(
                f'<div class="note">Selisih mAP@50 antar model <b>{abs(d50):.3f}</b> '
                f"(lebih tinggi: {unggul(d50)}), selisih mAP@50:95 <b>{abs(d95):.3f}</b> "
                f"(lebih tinggi: {unggul(d95)}). Selisih sekecil ini berasal dari satu kali training "
                "dengan satu seed, jadi belum cukup untuk menyimpulkan satu model pasti lebih baik. "
                "Cek juga hasil pada data uji.</div>",
                unsafe_allow_html=True,
            )
    with right:
        if all(df is not None for df in results.values()):
            tabs = st.tabs(["mAP@50", "mAP@50:95", "Recall", "Loss box validasi"])
            for tab, col in zip(tabs, ["mAP@50", "mAP@50:95", "Recall", "Val box loss"]):
                with tab:
                    long = pd.concat([df[["epoch", col]].assign(Model=n) for n, df in results.items()])
                    ln = (alt.Chart(long).mark_line(strokeWidth=2.8)
                          .encode(x=alt.X("epoch:Q", title="Epoch"),
                                  y=alt.Y(field=col, type="quantitative", title=col, scale=alt.Scale(zero=False)),
                                  color=alt.Color("Model:N", scale=COLOR_SCALE,
                                                  legend=alt.Legend(orient="top", title=None)),
                                  tooltip=["Model", "epoch", alt.Tooltip(field=col, type="quantitative", format=".4f")])
                          .properties(height=330).interactive())
                    st.altair_chart(ln, width="stretch")

    c1, c2 = st.columns([1.3, 1], gap="medium")
    with c1:
        st.markdown("### Dataset yang dipakai")
        chart = (
            alt.Chart(KOMPOSISI)
            .mark_bar(cornerRadiusEnd=5, color=SEA)
            .encode(
                y=alt.Y("Tahap:N", sort=None, title=None,
                        axis=alt.Axis(labelLimit=300, labelFontSize=13)),
                x=alt.X("Gambar:Q", title="Jumlah gambar"),
                tooltip=["Tahap", "Gambar", "Keterangan"],
            )
            .properties(height=180)
        )
        text = chart.mark_text(align="left", dx=5, color="#F2C879", fontWeight="bold").encode(
            text=alt.Text("Gambar:Q", format=",")
        )
        st.altair_chart(chart + text, width="stretch")
    with c2:
        st.markdown("### Sumber data")
        st.markdown(
            "Dua sumber: dataset **litter** dari Roboflow dan foto pesisir yang dikumpulkan "
            "sendiri lalu dianotasi manual. Keduanya digabung, kemudian melalui preprocessing "
            "dan augmentasi. Contoh gambar dan anotasinya ada di halaman **Isi dataset**."
        )

# ----------------------------------------------------------------------------
# Halaman: Isi dataset
# ----------------------------------------------------------------------------
elif page == "Isi dataset":
    hero("Isi dataset", "Komposisi data, distribusi anotasi, dan contoh gambar beserta kotak sampahnya.", with_box=False)

    st.markdown("### Komposisi")
    c1, c2 = st.columns([1, 1.15], gap="large")
    with c1:
        st.dataframe(
            KOMPOSISI.assign(Gambar=KOMPOSISI["Gambar"].map("{:,}".format)),
            hide_index=True, width="stretch",
        )
        st.caption("Angka data bawaan dan data sendiri berupa perkiraan, ubah di KOMPOSISI pada app.py bila sudah pasti.")
    with c2:
        lab = MODELS["YOLOv8s"]["dir"] / "labels.jpg"
        if lab.exists():
            st.image(str(lab), caption="Distribusi anotasi pada data train (dari hasil training)",
                     width="stretch")

    st.markdown("### Contoh gambar dan anotasi")
    root = find_dataset_root()

    if root is None:
        st.markdown(
            '<div class="note">Folder dataset belum ada di samping <code>app.py</code>, jadi galeri '
            "gambar asli belum bisa ditampilkan. Ada dua cara: letakkan folder hasil download "
            "Roboflow (yang berisi <code>data.yaml</code>) di folder <code>dataset</code>, atau "
            "unduh langsung dengan form di bawah.</div>",
            unsafe_allow_html=True,
        )
        with st.expander("Unduh dataset dari Roboflow", expanded=False):
            ws = st.text_input("Workspace", "elisas-workspace-bvdri")
            pj = st.text_input("Project", "litter-rbx5a-jisoy")
            ver = st.number_input("Versi", min_value=1, value=2, step=1)
            key = st.text_input(
                "API key", type="password",
                value=os.environ.get("ROBOFLOW_API_KEY", ""),
                help="Tidak disimpan di file. Bisa juga lewat variabel lingkungan ROBOFLOW_API_KEY.",
            )
            if st.button("Unduh dataset", type="primary", disabled=not key):
                try:
                    from roboflow import Roboflow

                    with st.spinner("Mengunduh dataset..."):
                        rf = Roboflow(api_key=key)
                        rf.workspace(ws).project(pj).version(int(ver)).download(
                            "yolov8", location=str(APP_DIR / "dataset")
                        )
                    st.cache_data.clear()
                    st.rerun()
                except Exception as e:  # noqa: BLE001
                    st.error(f"Unduhan gagal: {e}")

        st.markdown("##### Sementara itu, gambar dari proses training")
        tabs = st.tabs(["Mosaic train", "Label validasi", "Prediksi validasi"])
        base = MODELS["YOLOv8s"]["dir"]
        groups = [
            ["train_batch0.jpg", "train_batch1.jpg", "train_batch2.jpg"],
            ["val_batch0_labels.jpg", "val_batch1_labels.jpg", "val_batch2_labels.jpg"],
            ["val_batch0_pred.jpg", "val_batch1_pred.jpg", "val_batch2_pred.jpg"],
        ]
        caps = ["Mosaic augmentasi dari data train", "Label asli data validasi",
                "Prediksi YOLOv8s pada data validasi"]
        for tab, files, cap in zip(tabs, groups, caps):
            with tab:
                st.caption(cap)
                cols = st.columns(3)
                for col, f in zip(cols, files):
                    if (base / f).exists():
                        col.image(str(base / f), width="stretch")
    else:
        names, splits = scan_dataset(str(root))
        st.caption(f"Folder dataset: {root}  |  Kelas: {', '.join(map(str, names))}")
        summ = pd.DataFrame(
            [
                {
                    "Split": s,
                    "Gambar": len(rows),
                    "Anotasi": sum(r[2] for r in rows),
                    "Rata-rata per gambar": round(sum(r[2] for r in rows) / max(1, len(rows)), 2),
                    "Gambar tanpa sampah": sum(1 for r in rows if r[2] == 0),
                }
                for s, rows in splits.items()
            ]
        )
        m = st.columns(len(summ) + 1)
        m[0].metric("Total gambar", f"{int(summ['Gambar'].sum()):,}")
        for col, (_, row) in zip(m[1:], summ.iterrows()):
            col.metric(row["Split"], f"{int(row['Gambar']):,}", f"{int(row['Anotasi']):,} anotasi", delta_color="off")
        st.dataframe(summ, hide_index=True, width="stretch")

        cA, cB, cC, cD = st.columns([1.1, 1.2, 1, 1])
        split = cA.selectbox("Split", list(splits.keys()))
        urut = cB.selectbox("Urutan", ["Acak (seed tetap)", "Paling banyak sampah", "Tanpa sampah dulu", "Berdasarkan nama"])
        show_box = cC.toggle("Tampilkan kotak anotasi", value=True)
        per_page = cD.selectbox("Per halaman", [6, 9, 12], index=1)

        rows = list(splits[split])
        if urut.startswith("Acak"):
            random.Random(42).shuffle(rows)
        elif urut.startswith("Paling"):
            rows.sort(key=lambda r: -r[2])
        elif urut.startswith("Tanpa"):
            rows.sort(key=lambda r: r[2])
        pages = max(1, math.ceil(len(rows) / per_page))
        pg = st.number_input(f"Halaman (1 sampai {pages})", 1, pages, 1)
        chunk = rows[(pg - 1) * per_page: pg * per_page]

        cols = st.columns(3)
        for i, (img_path, lbl_path, n) in enumerate(chunk):
            img = image_thumb(img_path)
            if show_box:
                w, h = img.size
                xyxy = []
                for xc, yc, bw, bh in read_yolo_labels(lbl_path):
                    xyxy.append(((xc - bw / 2) * w, (yc - bh / 2) * h, (xc + bw / 2) * w, (yc + bh / 2) * h))
                img = draw_boxes(img, xyxy, [None] * len(xyxy), CORAL, show_label=False)
            with cols[i % 3]:
                st.image(img, width="stretch")
                st.caption(f"{Path(img_path).name[:38]}  |  {n} sampah")

# ----------------------------------------------------------------------------
# Halaman: Coba deteksi
# ----------------------------------------------------------------------------
elif page == "Coba deteksi":
    hero("Coba deteksi", "Unggah foto pantai, lalu lihat hasil YOLOv8s dan YOLO11s berdampingan.", with_box=False)

    missing = [n for n, m in MODELS.items() if not (m["dir"] / "weights" / "best.pt").exists()]
    if missing:
        st.error("File best.pt tidak ditemukan untuk: " + ", ".join(missing) +
                 ". Letakkan di models/<nama_model>/weights/best.pt.")
        st.stop()

    c1, c2, c3, c4 = st.columns([2.2, 1.3, 1, 1])
    files = c1.file_uploader("Foto pantai (bisa lebih dari satu)", type=["jpg", "jpeg", "png", "webp"],
                             accept_multiple_files=True)
    conf = c2.slider("Confidence minimum", 0.05, 0.95, 0.25, 0.05)
    imgsz = c3.selectbox("Ukuran citra", [320, 480, 640, 800, 960], index=2)
    show_label = c4.toggle("Label di kotak", value=True)

    if not files:
        st.markdown(
            '<div class="note">Belum ada foto. Unggah foto pesisir, lalu kedua model akan '
            "memprosesnya dengan pengaturan yang sama. Nilai bawaan (confidence 0,25 dan ukuran 640) "
            "sama dengan yang dipakai di notebook training.</div>",
            unsafe_allow_html=True,
        )
        st.stop()

    try:
        loaded = {n: load_model(str(m["dir"] / "weights" / "best.pt")) for n, m in MODELS.items()}
    except ModuleNotFoundError:
        st.error("Paket ultralytics belum terpasang. Jalankan: pip install ultralytics")
        st.stop()

    for f in files:
        img = ImageOps.exif_transpose(Image.open(f)).convert("RGB")
        st.markdown(f"#### {f.name}")
        cols = st.columns(2, gap="medium")
        rows = []
        for col, (name, info) in zip(cols, MODELS.items()):
            res = loaded[name].predict(np.array(img)[:, :, ::-1], conf=conf, imgsz=imgsz, verbose=False)[0]
            xyxy = res.boxes.xyxy.cpu().numpy()
            confs = res.boxes.conf.cpu().numpy()
            ms = float(sum(res.speed.values()))
            out = draw_boxes(img, xyxy, confs, info["color"], show_label=show_label)
            with col:
                st.markdown(f'<span class="pill" style="background:{info["color"]}">{name}</span>'
                            f"&nbsp; <b>{len(confs)}</b> sampah terdeteksi", unsafe_allow_html=True)
                st.image(out, width="stretch")
                import io
                buf = io.BytesIO()
                out.save(buf, format="PNG")
                st.download_button("Unduh hasil", buf.getvalue(), file_name=f"{name}_{Path(f.name).stem}.png",
                                   mime="image/png", key=f"dl_{name}_{f.name}")
            rows.append({
                "Model": name,
                "Jumlah deteksi": int(len(confs)),
                "Confidence rata-rata": round(float(confs.mean()), 3) if len(confs) else None,
                "Confidence tertinggi": round(float(confs.max()), 3) if len(confs) else None,
                "Waktu proses (ms)": round(ms, 1),
            })
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
        a, b = rows[0]["Jumlah deteksi"], rows[1]["Jumlah deteksi"]
        if a == 0 and b == 0:
            st.info("Kedua model tidak menemukan sampah pada foto ini. Coba turunkan confidence minimum.")
        elif a != b:
            st.caption(f"Jumlah deteksi berbeda: YOLOv8s {a}, YOLO11s {b} (selisih {abs(a - b)}).")
        st.divider()

# ----------------------------------------------------------------------------
# Halaman: Perbandingan model
# ----------------------------------------------------------------------------
else:
    hero("Perbandingan model", "Metrik, kurva training, dan hasil uji kedua model.", with_box=False)

    st.markdown("### Metrik pada epoch terbaik")
    if all(b is not None for b in best.values()):
        metrics = ["Precision", "Recall", "F1-Score", "mAP@50", "mAP@50:95"]
        body = ""
        for k in metrics:
            v8, v11 = best["YOLOv8s"][k], best["YOLO11s"][k]
            c8 = " best" if v8 > v11 else ""
            c11 = " best" if v11 > v8 else ""
            body += (f"<tr><td>{k}</td><td class='{c8.strip()}'>{v8:.4f}</td>"
                     f"<td class='{c11.strip()}'>{v11:.4f}</td><td>{v11 - v8:+.4f}</td></tr>")
        w8 = (MODELS["YOLOv8s"]["dir"] / "weights" / "best.pt")
        w11 = (MODELS["YOLO11s"]["dir"] / "weights" / "best.pt")
        size = ""
        if w8.exists() and w11.exists():
            s8, s11 = w8.stat().st_size / 2**20, w11.stat().st_size / 2**20
            size = (f"<tr><td>Ukuran bobot (MB)</td><td class='{'best' if s8 < s11 else ''}'>{s8:.2f}</td>"
                    f"<td class='{'best' if s11 < s8 else ''}'>{s11:.2f}</td><td>{s11 - s8:+.2f}</td></tr>")
        st.markdown(
            f"<table class='tbl'><tr><th>Metrik</th><th>YOLOv8s (epoch {int(best['YOLOv8s']['epoch'])})</th>"
            f"<th>YOLO11s (epoch {int(best['YOLO11s']['epoch'])})</th><th>Selisih (YOLO11s dikurangi YOLOv8s)</th></tr>"
            f"{body}{size}</table>",
            unsafe_allow_html=True,
        )
        st.caption("Sel yang disorot adalah nilai terbaik per baris. Ini metrik validasi saat training, "
                   "dengan epoch terbaik dipilih seperti best.pt (0,1 × mAP@50 + 0,9 × mAP@50:95).")

    st.markdown("### Hasil pada data uji")
    csv_local = APP_DIR / "hasil_perbandingan_yolov8_vs_yolov11.csv"
    up = st.file_uploader("Unggah hasil_perbandingan_yolov8_vs_yolov11.csv dari notebook", type=["csv"])
    test_df = None
    if up is not None:
        test_df = pd.read_csv(up)
    elif csv_local.exists():
        test_df = pd.read_csv(csv_local)
    if test_df is not None:
        if "Model" in test_df.columns:
            def _norm(x):
                t = str(x).lower().replace(" ", "")
                return "YOLO11s" if "11" in t else ("YOLOv8s" if "8" in t else x)
            test_df["Model"] = test_df["Model"].map(_norm)
        st.dataframe(test_df, hide_index=True, width="stretch")
        if {"Model", "mAP@50"}.issubset(test_df.columns):
            long = test_df.melt(id_vars="Model", value_vars=[c for c in ["Precision", "Recall", "F1-Score", "mAP@50", "mAP@50:95"] if c in test_df.columns],
                                var_name="Metrik", value_name="Skor")
            ch = (alt.Chart(long).mark_bar(cornerRadiusEnd=4)
                  .encode(x=alt.X("Metrik:N", sort=None, title=None, axis=alt.Axis(labelAngle=0)),
                          xOffset="Model:N", y=alt.Y("Skor:Q", scale=alt.Scale(domain=[0, 1])),
                          color=alt.Color("Model:N", scale=COLOR_SCALE, legend=alt.Legend(orient="top", title=None)),
                          tooltip=["Model", "Metrik", alt.Tooltip("Skor:Q", format=".4f")])
                  .properties(height=300))
            st.altair_chart(ch, width="stretch")
        st.caption("Latensi dan FPS pada tabel ini diukur di perangkat saat evaluasi (GPU Colab), jadi tidak sama dengan waktu proses di halaman Coba deteksi.")
    else:
        st.markdown('<div class="note">Tabel hasil data uji belum ada. Unggah file CSV dari notebook, '
                    "atau letakkan di samping app.py dengan nama yang sama.</div>", unsafe_allow_html=True)

    st.markdown("### Kurva training")
    if all(df is not None for df in results.values()):
        opts = {
            "mAP@50": ["mAP@50"], "mAP@50:95": ["mAP@50:95"],
            "Precision": ["Precision"], "Recall": ["Recall"],
            "Loss box (train)": ["Train box loss"], "Loss cls (train)": ["Train cls loss"],
            "Loss dfl (train)": ["Train dfl loss"], "Loss box (validasi)": ["Val box loss"],
            "Loss cls (validasi)": ["Val cls loss"], "Loss dfl (validasi)": ["Val dfl loss"],
        }
        pick = st.selectbox("Metrik", list(opts.keys()))
        col = opts[pick][0]
        long = pd.concat([df[["epoch", col]].assign(Model=n) for n, df in results.items()])
        line = (alt.Chart(long).mark_line(strokeWidth=2.6)
                .encode(x=alt.X("epoch:Q", title="Epoch"), y=alt.Y(field=col, type="quantitative", title=pick, scale=alt.Scale(zero=False)),
                        color=alt.Color("Model:N", scale=COLOR_SCALE, legend=alt.Legend(orient="top", title=None)),
                        tooltip=["Model", "epoch", alt.Tooltip(field=col, type="quantitative", format=".4f")])
                .properties(height=320).interactive())
        st.altair_chart(line, width="stretch")

    st.markdown("### Gambar hasil training")
    tabs = st.tabs(["Confusion matrix", "Kurva PR", "Kurva F1", "Ringkasan training"])
    imgs = ["confusion_matrix_normalized.png", "BoxPR_curve.png", "BoxF1_curve.png", "results.png"]
    for tab, fn in zip(tabs, imgs):
        with tab:
            cols = st.columns(2, gap="medium")
            for c, (n, m) in zip(cols, MODELS.items()):
                p = m["dir"] / fn
                if p.exists():
                    c.image(str(p), caption=n, width="stretch")

    st.markdown("### Konfigurasi training")
    cfg_rows = []
    for n, m in MODELS.items():
        y = m["dir"] / "args.yaml"
        if y.exists():
            a = yaml.safe_load(open(y))
            cfg_rows.append({"Model": n, "Bobot awal": a.get("model"), "Epoch": a.get("epochs"),
                             "Batch": a.get("batch"), "Ukuran citra": a.get("imgsz"), "Seed": a.get("seed"),
                             "fliplr": a.get("fliplr"), "degrees": a.get("degrees"), "scale": a.get("scale"),
                             "hsv_h": a.get("hsv_h"), "hsv_s": a.get("hsv_s"), "hsv_v": a.get("hsv_v")})
    if cfg_rows:
        st.dataframe(pd.DataFrame(cfg_rows), hide_index=True, width="stretch")

    uji = sorted(glob.glob(str(APP_DIR / "hasil_uji" / "*.jpg")))
    if uji:
        st.markdown("### Hasil uji foto sendiri")
        st.caption("Perbandingan YOLOv8s (kiri) dan YOLO11s (kanan) dari notebook.")
        cols = st.columns(2, gap="medium")
        for i, p in enumerate(uji):
            cols[i % 2].image(p, width="stretch")