import json
import os

import gdown
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
import tensorflow as tf
from PIL import Image, ImageDraw, ImageEnhance

st.set_page_config(
    page_title="Klasifikasi Sampah AI",
    page_icon="♻️",
    layout="centered",
    initial_sidebar_state="collapsed",
)

IS_DARK = st.context.theme.type == "dark"


def pick(light: str, dark: str) -> str:
    return dark if IS_DARK else light


INK       = pick("#10283A", "#EAF3F5")
TEAL      = pick("#0E7C86", "#45C5CF")
TEAL_DARK = pick("#0A4F5C", "#8FE3EA")
BG        = pick("#F1F7F6", "#0E171D")
SURFACE   = pick("#FFFFFF", "#17242C")
BORDER    = pick("#D8E6E3", "#30444F")
MUTED     = pick("#4C6170", "#A9BDC8")
TAB_BG    = pick("#E4EFED", "#0A1116")
ORGANIK   = pick("#1B7446", "#4ADE9A")
ANORGANIK = pick("#1F57E0", "#8AAEFF")
B3        = pick("#C0262D", "#FF8589")

MODEL_PATH = os.path.join("models", "e3_best.keras")
MODEL_ID = "1PcHd3yQTyujCfXrTAHCgDiao5jxv55v2"
CLASS_INFO_PATH = os.path.join("models", "class_names.json")
IMG_SIZE = (224, 224)

DEFAULT_CLASS_INFO = {
    "class_names": ["Anorganik", "B3", "Organik"],
    "best_model": "ResNet50",
    "best_scenario": "E3",
    "best_f1": 0.0,
    "preprocessing": "resnet",
}

CATEGORIES = {
    "Organik": {
        "color": ORGANIK,
        "css": "organik",
        "icon": "🌱",
        "desc": "Dapat dijadikan kompos atau dibuang ke tempat sampah <strong>organik (hijau)</strong>.",
        "tips": [
            "Pisahkan dari sampah anorganik & B3",
            "Olah menjadi pupuk kompos rumahan",
            "Contoh: sisa makanan, daun kering, ranting",
        ],
    },
    "Anorganik": {
        "color": ANORGANIK,
        "css": "anorganik",
        "icon": "♻️",
        "desc": "Dapat didaur ulang. Pisahkan dan buang ke tempat sampah <strong>anorganik (biru/kuning)</strong>.",
        "tips": [
            "Bersihkan kemasan sebelum dibuang",
            "Pilah berdasarkan jenis: plastik, kertas, kaca, logam",
            "Kumpulkan ke bank sampah terdekat",
        ],
    },
    "B3": {
        "color": B3,
        "css": "b3",
        "icon": "⚠️",
        "desc": "<strong>BERBAHAYA!</strong> Jangan campur dengan sampah biasa. Bawa ke tempat pengumpulan <strong>limbah B3</strong>.",
        "tips": [
            "Simpan di wadah tertutup & berlabel",
            "JANGAN dibuang ke saluran air / tanah",
            "Hubungi layanan pengumpulan limbah B3 setempat",
        ],
    },
}

CUSTOM_CSS = f"""
<style>
  @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');

  html, body, [class*="css"], .stApp, .stMarkdown, button, input {{
    font-family: 'Plus Jakarta Sans', system-ui, sans-serif !important;
  }}

  :root {{ color-scheme: {pick("light", "dark")}; }}
  section[data-testid="stSidebar"],
  div[data-testid="stSidebarCollapsedControl"],
  div[data-testid="collapsedControl"] {{ display: none !important; }}
  header[data-testid="stHeader"] {{ background: transparent; }}

  .stApp {{ background: {BG}; color: {INK}; }}
  .block-container {{ padding-top: 2rem; max-width: 780px; }}
  .stApp p, .stApp li, .stApp label {{ color: {INK}; }}
  .stApp [data-testid="stCaptionContainer"] p {{ color: {MUTED}; }}

  .main-header {{
    background:
      radial-gradient(circle at 88% 15%, rgba(47,166,106,.55) 0, transparent 38%),
      linear-gradient(135deg, #0A4F5C 0%, #0E7C86 100%);
    padding: 2.2rem 2rem; border-radius: 22px; margin-bottom: 1.6rem;
    box-shadow: 0 10px 30px rgba(10,79,92,.25);
  }}
  .main-header h1 {{ margin: 0; font-size: 2rem; font-weight: 800; letter-spacing: -.8px; line-height: 1.15; }}
  .main-header p {{ margin: .6rem 0 0; font-size: 1rem; max-width: 30rem; }}
  .stApp .main-header h1, .stApp .main-header p, .stApp .main-header .chip {{ color: #FFFFFF !important; }}
  .chip-row {{ margin-top: 1.1rem; display: flex; gap: .5rem; flex-wrap: wrap; }}
  .chip {{
    background: rgba(255,255,255,.16); border: 1px solid rgba(255,255,255,.28);
    padding: .25rem .8rem; border-radius: 999px; font-size: .82rem; font-weight: 600;
  }}

  .stApp .section-title {{
    color: {INK}; font-weight: 800; font-size: 1.1rem;
    margin: 1.6rem 0 .7rem; letter-spacing: -.2px;
    display: flex; align-items: center; gap: .5rem;
  }}
  .section-title::before {{
    content: ""; width: 5px; height: 1.15em; border-radius: 4px;
    background: {TEAL}; display: inline-block;
  }}

  .result-card {{
    background: {SURFACE}; border: 1px solid {BORDER};
    border-radius: 18px; padding: 1.2rem 1.4rem;
    box-shadow: 0 6px 20px rgba(16,40,58,.06);
  }}
  .result-badge {{ padding: .55rem 1.5rem; border-radius: 14px; font-size: 1.3rem; font-weight: 800; display: inline-block; }}
  .stApp .result-badge {{ color: #FFFFFF; }}
  .badge-organik   {{ background: #1B7446; }}
  .badge-anorganik {{ background: #1F57E0; }}
  .badge-b3        {{ background: #C0262D; }}
  .conf-label {{ color: {MUTED}; font-size: .82rem; font-weight: 600; margin-bottom: .2rem; }}
  .conf-value {{ font-size: 2.2rem; font-weight: 800; line-height: 1; letter-spacing: -1px; }}

  div[data-testid="stProgress"] > div > div > div > div {{
    background: linear-gradient(90deg, {TEAL}, {ORGANIK});
  }}

  .guide-box {{ border-radius: 16px; padding: 1.1rem 1.3rem; border: 1px solid {BORDER}; border-left-width: 6px; }}
  .guide-box ul {{ margin: .6rem 0 0; padding-left: 1.2rem; }}
  .guide-box li {{ margin-bottom: .25rem; }}
  .cat-grid {{
    display: grid; grid-template-columns: repeat(auto-fit, minmax(200px, 1fr));
    gap: 1rem; align-items: stretch;
  }}
  .guide-organik   {{ background: {pick("#EDF8F2", "#12291F")}; border-left-color: {ORGANIK}; }}
  .guide-anorganik {{ background: {pick("#EDF2FF", "#151F3A")}; border-left-color: {ANORGANIK}; }}
  .guide-b3        {{ background: {pick("#FEEFEF", "#331A1D")}; border-left-color: {B3}; }}

  div.stTabs [data-baseweb="tab-list"], div.stTabs [role="tablist"] {{
    gap: 6px; background: {TAB_BG}; padding: 5px; border-radius: 14px;
  }}
  div.stTabs [role="tab"] {{
    border-radius: 10px; background: transparent;
    font-weight: 700; padding: .5rem 1.1rem; height: auto;
  }}
  .stApp div.stTabs [role="tab"] p {{ color: {MUTED}; }}
  div.stTabs [role="tab"][aria-selected="true"] {{ background: {SURFACE}; box-shadow: 0 2px 8px rgba(16,40,58,.10); }}
  .stApp div.stTabs [role="tab"][aria-selected="true"] p {{ color: {TEAL_DARK}; }}
  div.stTabs [data-baseweb="tab-highlight"],
  div.stTabs [data-baseweb="tab-border"] {{ display: none; }}

  .metric-card {{
    background: {SURFACE}; border: 1px solid {BORDER};
    border-radius: 14px; padding: .9rem 1rem; text-align: center;
    border-top-width: 5px;
  }}
  .metric-card .val {{ font-size: 1.55rem; font-weight: 800; letter-spacing: -.5px; }}
  .metric-card .lbl {{ font-size: .82rem; color: {MUTED}; margin-top: .15rem; font-weight: 600; }}

  section[data-testid="stFileUploaderDropzone"] {{
    background: {SURFACE}; border: 2px dashed {TEAL}; border-radius: 16px;
  }}
  section[data-testid="stFileUploaderDropzone"] :is(span, small) {{ color: {INK}; }}
  section[data-testid="stFileUploaderDropzone"] button,
  div[data-testid="stCameraInput"] button {{
    background: {SURFACE}; color: {INK}; border: 1px solid {BORDER};
  }}
  .stApp :is([data-testid="stFileUploaderDropzone"], [data-testid="stCameraInput"]) button :is(p, span) {{ color: {INK}; }}
  div[data-testid="stCameraInput"] {{ border-radius: 16px; overflow: hidden; }}
  div[data-testid="stImage"] img {{ border-radius: 14px; }}
</style>
"""


@st.cache_resource(show_spinner="⏳ Memuat model AI, harap tunggu...")
def load_keras_model():
    try:
        if not os.path.exists(MODEL_PATH):
            os.makedirs("models", exist_ok=True)
            gdown.download(id=MODEL_ID, output=MODEL_PATH + ".tmp", quiet=True)
            os.replace(MODEL_PATH + ".tmp", MODEL_PATH)
        return tf.keras.models.load_model(MODEL_PATH), MODEL_PATH
    except Exception as e:
        st.warning(f"Gagal memuat model: {e}")
        return None, None


@st.cache_resource
def load_class_info() -> dict:
    info = dict(DEFAULT_CLASS_INFO)
    if os.path.exists(CLASS_INFO_PATH):
        with open(CLASS_INFO_PATH) as f:
            info.update(json.load(f))
    info.update(best_model="ResNet50", best_scenario="E3", preprocessing="resnet", best_f1=0.0)
    for row in info.get("all_results", []):
        if row.get("scenario") == "E3":
            info["best_f1"] = row.get("f1_macro", 0.0)
    return info


def preprocess_image(pil_image: Image.Image, preprocessing: str = "divide255") -> np.ndarray:
    img = pil_image.convert("RGB").resize(IMG_SIZE)
    arr = np.expand_dims(np.array(img, dtype=np.float32), axis=0)
    if preprocessing == "mobilenet":
        return tf.keras.applications.mobilenet_v2.preprocess_input(arr)
    if preprocessing == "resnet":
        return tf.keras.applications.resnet50.preprocess_input(arr)
    return arr / 255.0


def center_crop(pil_image: Image.Image, ratio: float):
    img = pil_image.convert("RGB")
    w, h = img.size
    cw = max(32, int(w * ratio))
    ch = max(32, int(h * ratio))
    left = (w - cw) // 2
    top = (h - ch) // 2
    box = (left, top, left + cw, top + ch)
    return img.crop(box), box


def highlight_box(pil_image: Image.Image, box: tuple) -> Image.Image:
    img = pil_image.convert("RGB")
    dimmed = ImageEnhance.Brightness(img).enhance(0.40)
    dimmed.paste(img.crop(box), box[:2])
    ImageDraw.Draw(dimmed).rectangle(box, outline=TEAL, width=max(3, img.size[0] // 160))
    return dimmed


def predict(model, arr: np.ndarray, class_names: list):
    preds = model.predict(arr, verbose=0)[0]
    idx = int(np.argmax(preds))
    return class_names[idx], float(preds[idx]), preds


def analyze(model, image: Image.Image, preprocessing: str, class_names: list):
    with st.spinner("🔍 Menganalisis gambar..."):
        result = predict(model, preprocess_image(image, preprocessing), class_names)
    st.success("✅ Analisis selesai!")
    return result


def html(content: str):
    st.markdown(content, unsafe_allow_html=True)


def section_title(text: str):
    html(f'<p class="section-title">{text}</p>')


def metric_card(container, value: str, label: str, color: str, value_style: str):
    container.markdown(
        f'<div class="metric-card" style="border-top-color:{color}">'
        f'<div class="val" style="{value_style}">{value}</div>'
        f'<div class="lbl">{label}</div>'
        f'</div>',
        unsafe_allow_html=True,
    )


def show_header():
    chips = "".join(
        f'<span class="chip">{info["icon"]} {name}</span>'
        for name, info in CATEGORIES.items()
    )
    html(
        '<div class="main-header">'
        '<h1>Waste Management<br>Klasifikasi Sampah Cerdas</h1>'
        '<p>Foto sampahmu, dan AI akan memberi tahu jenis serta cara membuangnya dengan benar.</p>'
        f'<div class="chip-row">{chips}</div>'
        '</div>'
    )


def show_model_missing():
    st.error(
        "⚠️ **Model belum tersedia!**  \n"
        "Jalankan notebook training terlebih dahulu."
    )
    with st.expander("📋 Lihat Langkah-langkah"):
        st.markdown(
            "1. Siapkan Kaggle API key di `~/.kaggle/kaggle.json`\n"
            "2. Install dependensi: `pip install -r requirements.txt`\n"
            "3. Jalankan `garbage_classification.ipynb` dari awal hingga akhir\n"
            "4. Pastikan `models/e3_best.keras` sudah terbentuk\n"
            "5. Restart aplikasi ini: `streamlit run app.py`"
        )


def show_prediction_card(label: str, confidence: float):
    info = CATEGORIES[label]
    section_title("Hasil Klasifikasi")
    html(
        f'<div class="result-card">'
        f'<span class="result-badge badge-{info["css"]}">{info["icon"]} {label}</span>'
        f'<div style="margin-top:1rem">'
        f'<div class="conf-label">Tingkat keyakinan model</div>'
        f'<div class="conf-value" style="color:{info["color"]}">{confidence * 100:.1f}%</div>'
        f'</div></div>'
    )
    st.progress(float(confidence))


def plot_distribution(all_preds: np.ndarray, class_names: list):
    colors = [CATEGORIES.get(name, {}).get("color", TEAL) for name in class_names]
    fig, ax = plt.subplots(figsize=(6, 2.4))
    bars = ax.barh(class_names, [p * 100 for p in all_preds], color=colors, height=0.55)
    for bar, prob in zip(bars, all_preds):
        ax.text(prob * 100 + 1.2, bar.get_y() + bar.get_height() / 2,
                f"{prob * 100:.1f}%", va="center", fontsize=10,
                color=INK, fontweight="bold")
    ax.set_xlim(0, 118)
    ax.set_xlabel("Confidence (%)", color=MUTED, fontsize=9)
    ax.tick_params(colors=INK, labelsize=10, length=0)
    for name, spine in ax.spines.items():
        spine.set_visible(name == "bottom")
        spine.set_edgecolor(BORDER)
    ax.xaxis.grid(True, color=BORDER, linewidth=0.8)
    ax.set_axisbelow(True)
    fig.patch.set_facecolor(SURFACE)
    ax.set_facecolor(SURFACE)
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)


def show_distribution(all_preds: np.ndarray, class_names: list):
    section_title("Distribusi Keyakinan Model")
    ranked = sorted(zip(class_names, all_preds), key=lambda pair: -pair[1])
    for col, (name, prob) in zip(st.columns(len(class_names)), ranked):
        color = CATEGORIES.get(name, {}).get("color", TEAL)
        metric_card(col, f"{prob * 100:.1f}%", name, color, f"color:{color}")
    html("<div style='height:.8rem'></div>")
    plot_distribution(all_preds, class_names)


def show_disposal_guide(label: str):
    info = CATEGORIES[label]
    tips = "".join(f"<li>{tip}</li>" for tip in info["tips"])
    section_title("Panduan Pembuangan")
    html(
        f'<div class="guide-box guide-{info["css"]}">'
        f'<strong style="font-size:1.05rem">{info["icon"]} {label}</strong><br>'
        f'{info["desc"]}'
        f'<ul>{tips}</ul>'
        f'</div>'
    )


def show_result(label: str, confidence: float, all_preds: np.ndarray, class_names: list):
    show_prediction_card(label, confidence)
    show_distribution(all_preds, class_names)
    show_disposal_guide(label)


def render_camera_tab(model, class_names: list, preprocessing: str):
    section_title("Ambil Foto dengan Kamera")
    st.caption("Arahkan kamera ke sampah, lalu klik tombol kamera untuk mengambil foto.")
    focus = st.slider(
        "Area fokus di tengah", min_value=30, max_value=100, value=60, step=5,
        format="%d%%",
        help="Hanya bagian tengah foto yang dianalisis. Perkecil jika ada banyak benda lain di sekitarnya.",
    )
    photo = st.camera_input("Ambil foto", label_visibility="collapsed")
    if photo is None:
        return

    image = Image.open(photo)
    cropped, box = center_crop(image, focus / 100)
    col1, col2 = st.columns(2)
    with col1:
        st.image(highlight_box(image, box),
                 caption="Foto dari kamera (area terang = dianalisis)",
                 use_container_width=True)
    with col2:
        st.image(cropped, caption="Area yang dianalisis", use_container_width=True)
        result = analyze(model, cropped, preprocessing, class_names)
    show_result(*result, class_names)


def render_upload_tab(model, class_names: list, preprocessing: str):
    section_title("Upload Foto Sampah")
    st.caption("Unggah foto dalam format JPG, JPEG, PNG, atau WEBP.")
    uploaded = st.file_uploader(
        "Pilih gambar", type=["jpg", "jpeg", "png", "webp"],
        label_visibility="collapsed",
    )
    if uploaded is None:
        return

    try:
        image = Image.open(uploaded)
    except Exception as e:
        st.error(f"Gagal membaca gambar: {e}")
        return

    col1, col2 = st.columns(2)
    with col1:
        st.image(image, caption=uploaded.name, use_container_width=True)
    with col2:
        result = analyze(model, image, preprocessing, class_names)
    show_result(*result, class_names)


def render_info_page(class_info: dict, model_path: str | None):
    section_title("Tentang Aplikasi")
    html(
        '<div class="result-card">Aplikasi ini memakai <strong>Deep Learning</strong> untuk '
        'mengenali sampah dari foto dan mengelompokkannya menjadi tiga jenis. '
        'Hasilnya dilengkapi tingkat keyakinan model dan panduan cara membuangnya.</div>'
    )

    section_title("Kategori Sampah")
    cards = "".join(
        f'<div class="guide-box guide-{info["css"]}">'
        f'<strong style="font-size:1.05rem">{info["icon"]} {name}</strong><br>'
        f'<span style="font-size:.9rem">{info["desc"]}</span>'
        f'</div>'
        for name, info in CATEGORIES.items()
    )
    html(f'<div class="cat-grid">{cards}</div>')

    section_title("Info Model")
    items = [
        ("Arsitektur", str(class_info.get("best_model", "N/A"))),
        ("Skenario", str(class_info.get("best_scenario", "N/A"))),
        ("Macro F1", f'{class_info.get("best_f1", 0.0):.4f}'),
        ("Status", "Loaded" if model_path else "Not found"),
    ]
    for col, (label, value) in zip(st.columns(len(items)), items):
        metric_card(col, value, label, TEAL, f"color:{TEAL_DARK};font-size:1.2rem")

    all_results = class_info.get("all_results")
    if all_results:
        section_title("Perbandingan Semua Skenario")
        df = pd.DataFrame(all_results)[["scenario", "model", "accuracy", "f1_macro"]]
        df.columns = ["Kode", "Model", "Accuracy", "Macro F1"]
        df = df.sort_values("Macro F1", ascending=False).reset_index(drop=True)
        st.dataframe(df.style.format({"Accuracy": "{:.3f}", "Macro F1": "{:.3f}"}),
                     use_container_width=True, hide_index=True)


def main():
    html(CUSTOM_CSS)
    show_header()

    model, model_path = load_keras_model()
    if model is None:
        show_model_missing()
        return

    class_info = load_class_info()
    class_names = class_info.get("class_names", DEFAULT_CLASS_INFO["class_names"])
    preprocessing = class_info.get("preprocessing", DEFAULT_CLASS_INFO["preprocessing"])

    st.caption(f"Model aktif: {model.name} ({model_path}), preprocessing: {preprocessing}")

    page_classify, page_info = st.tabs(["🗑️  Klasifikasi", "ℹ️  Info Model"])

    with page_info:
        render_info_page(class_info, model_path)

    with page_classify:
        tab_camera, tab_upload = st.tabs(["📷  Kamera Live", "📁  Upload Foto"])
        with tab_camera:
            render_camera_tab(model, class_names, preprocessing)
        with tab_upload:
            render_upload_tab(model, class_names, preprocessing)


if __name__ == "__main__":
    main()
