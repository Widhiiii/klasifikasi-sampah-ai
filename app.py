import json
import numpy as np
import streamlit as st
import tensorflow as tf
from PIL import Image

st.set_page_config(
    page_title="Klasifikasi Jenis Sampah AI",
    page_icon="♻️",
    layout="wide",
    initial_sidebar_state="collapsed",
)

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&display=swap');

    :root {
        --blue: #388ff2;
        --blue-dark: #2175d5;
        --lime: #c5ef3d;
        --ink: #17252f;
        --muted: #667580;
        --line: #e4ebee;
        --paper: #ffffff;
        --orange: #ff9a54;
    }

    html, body, [class*="css"] {
        font-family: "DM Sans", "Trebuchet MS", sans-serif;
        color: var(--ink);
    }

    .stApp, [data-testid="stAppViewContainer"] {
        background: var(--blue);
    }

    header[data-testid="stHeader"] {
        background: transparent;
    }

    .main .block-container {
        max-width: 1240px;
        margin: 22px auto 34px;
        padding: 26px 42px 32px;
        background: var(--paper);
        border-radius: 22px;
        box-shadow: 0 18px 50px rgba(13, 61, 110, 0.16);
    }

    #MainMenu, footer { visibility: hidden; }

    .site-header {
        display: flex;
        align-items: center;
        justify-content: space-between;
        gap: 20px;
        padding: 2px 0 22px;
        border-bottom: 1px solid var(--line);
    }

    .brand-lockup, .header-meta {
        display: flex;
        align-items: center;
        gap: 11px;
    }

    .brand-mark {
        display: grid;
        place-items: center;
        width: 40px;
        height: 40px;
        border-radius: 12px;
        background: var(--lime);
        font-size: 23px;
    }

    .brand-name {
        color: var(--ink);
        font-size: 17px;
        font-weight: 800;
    }

    .brand-name span { color: var(--blue-dark); }

    .header-meta {
        color: var(--muted);
        font-size: 12px;
        font-weight: 700;
        text-transform: uppercase;
    }

    .live-dot {
        width: 8px;
        height: 8px;
        border-radius: 50%;
        background: #56b870;
        box-shadow: 0 0 0 4px #e6f5e8;
    }

    .hero {
        display: grid;
        grid-template-columns: 1.05fr 0.95fr;
        align-items: center;
        gap: 28px;
        padding: 38px 0 30px;
    }

    .eyebrow {
        margin-bottom: 12px;
        color: var(--blue-dark);
        font-size: 12px;
        font-weight: 800;
        letter-spacing: 0;
        text-transform: uppercase;
    }

    .hero-title {
        margin: 0;
        color: var(--ink);
        font-size: 46px;
        font-weight: 800;
        line-height: 1.04;
    }

    .hero-title span { color: var(--blue); }

    .hero-copy {
        max-width: 470px;
        margin: 16px 0 0;
        color: var(--muted);
        font-size: 16px;
        line-height: 1.6;
    }

    .hero-art {
        position: relative;
        min-height: 230px;
        overflow: hidden;
        padding: 24px;
        border-radius: 18px;
        background: var(--blue);
        color: white;
    }

    .hero-art::after {
        position: absolute;
        top: -35px;
        right: -34px;
        width: 155px;
        height: 155px;
        border: 22px solid var(--lime);
        border-radius: 50%;
        content: "";
        opacity: 0.95;
    }

    .art-label {
        position: relative;
        z-index: 1;
        color: rgba(255,255,255,.82);
        font-size: 11px;
        font-weight: 800;
        letter-spacing: 1px;
    }

    .art-count {
        position: relative;
        z-index: 1;
        margin-top: 12px;
        font-size: 34px;
        font-weight: 800;
    }

    .art-count span {
        color: var(--lime);
        font-size: 16px;
        font-weight: 600;
    }

    .art-tiles {
        position: absolute;
        right: 24px;
        bottom: 22px;
        left: 24px;
        z-index: 1;
        display: grid;
        grid-template-columns: repeat(3, 1fr);
        gap: 9px;
    }

    .art-tile {
        min-height: 78px;
        padding: 12px;
        border-radius: 12px;
        color: var(--ink);
        font-size: 11px;
        font-weight: 800;
    }

    .art-tile span {
        display: block;
        margin-bottom: 4px;
        font-size: 25px;
    }

    .art-organic { background: var(--lime); }
    .art-recycle { background: white; }
    .art-hazard { background: #ffe3c9; }

    .section-heading {
        display: flex;
        align-items: end;
        justify-content: space-between;
        gap: 16px;
        margin: 10px 0 16px;
    }

    .section-heading h2 {
        margin: 0;
        color: var(--ink);
        font-size: 23px;
        font-weight: 800;
    }

    .section-heading p {
        margin: 0;
        color: var(--muted);
        font-size: 13px;
    }

    .category-card {
        min-height: 132px;
        padding: 16px;
        border: 1px solid rgba(23,37,47,.06);
        border-radius: 14px;
    }

    .category-card .category-icon {
        margin-bottom: 9px;
        font-size: 27px;
    }

    .category-card h3 {
        margin: 0 0 5px;
        color: var(--ink);
        font-size: 14px;
        font-weight: 800;
    }

    .category-card p {
        margin: 0;
        color: #53636e;
        font-size: 12px;
        line-height: 1.45;
    }

    .category-organic { background: #f0f9d1; }
    .category-recycle { background: #eaf4ff; }
    .category-hazard { background: #fff1e7; }

    div[data-testid="stVerticalBlockBorderWrapper"] {
        border: 1px solid var(--line);
        border-radius: 18px;
        background: #fbfdfe;
    }

    [data-testid="stFileUploaderDropzone"] {
        border: 1.5px dashed #9ab5c5;
        border-radius: 14px;
        background: #f5fafc;
    }

    [data-testid="stFileUploaderDropzone"] button,
    div.stButton > button {
        border: 0;
        border-radius: 999px;
        background: var(--blue);
        color: white;
        font-weight: 700;
    }

    div.stButton > button:hover {
        border: 0;
        background: var(--blue-dark);
        color: white;
    }

    .input-aside {
        padding: 12px 10px;
    }

    .input-aside .aside-icon {
        margin-bottom: 8px;
        font-size: 30px;
    }

    .input-aside strong {
        display: block;
        margin-bottom: 7px;
        color: var(--ink);
        font-size: 15px;
    }

    .input-aside p {
        margin: 0;
        color: var(--muted);
        font-size: 13px;
        line-height: 1.55;
    }

    .result-card {
        margin: 4px 0 18px;
        padding: 22px;
        border-radius: 16px;
        background: #eef7ff;
        border-left: 5px solid var(--blue);
    }

    .result-kicker {
        color: var(--blue-dark);
        font-size: 11px;
        font-weight: 800;
        letter-spacing: 0;
        text-transform: uppercase;
    }

    .result-name {
        margin: 6px 0 2px;
        color: var(--ink);
        font-size: 29px;
        font-weight: 800;
        line-height: 1.15;
    }

    .result-confidence {
        color: var(--muted);
        font-size: 14px;
    }

    [data-testid="stProgress"] > div > div {
        background: var(--blue);
    }

    .site-footer {
        display: flex;
        justify-content: space-between;
        gap: 12px;
        margin-top: 34px;
        padding-top: 16px;
        border-top: 1px solid var(--line);
        color: var(--muted);
        font-size: 11px;
        font-weight: 700;
    }

    @media (max-width: 760px) {
        .main .block-container {
            margin: 0 auto 18px;
            padding: 18px 18px 24px;
            border-radius: 0 0 18px 18px;
        }

        .site-header { padding-bottom: 16px; }
        .header-meta { display: none; }
        .hero { grid-template-columns: 1fr; gap: 22px; padding: 28px 0 24px; }
        .hero-title { font-size: 36px; }
        .hero-art { min-height: 210px; }
        .section-heading { align-items: start; flex-direction: column; }
        .category-card { min-height: 145px; padding: 12px; }
        .site-footer { flex-direction: column; }
    }
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    """
    <div class="site-header">
        <div class="brand-lockup">
            <div class="brand-mark">♻️</div>
            <div class="brand-name">Pilah<span>AI</span></div>
        </div>
        <div class="header-meta"><span class="live-dot"></span> Model klasifikasi aktif</div>
    </div>
    """,
    unsafe_allow_html=True,
)

@st.cache_resource
def load_model_and_labels():
    model = tf.keras.models.load_model("model_terbaik.keras")
    try:
        with open("class_names.json", "r") as f:
            class_names = json.load(f)
    except FileNotFoundError:
        class_names = ["ANORGANIK", "B3", "ORGANIK"]
    return model, class_names

model, class_names = load_model_and_labels()

hero_text, hero_art = st.columns([1.05, 0.95], gap="large", vertical_alignment="center")
with hero_text:
    st.markdown(
        """
        <div class="eyebrow">Klasifikasi sampah berbasis AI</div>
        <h1 class="hero-title">Kenali sampah.<br><span>Pilah lebih tepat.</span></h1>
        <p class="hero-copy">Unggah foto atau ambil gambar langsung untuk mengetahui kategori sampah dan melihat tingkat keyakinan model.</p>
        """,
        unsafe_allow_html=True,
    )
with hero_art:
    st.markdown(
        """
        <div class="hero-art">
            <div class="art-label">PEMINDAIAN SAMPAH</div>
            <div class="art-count">01 <span>/ 03 kategori</span></div>
            <div class="art-tiles">
                <div class="art-tile art-organic"><span>🍃</span>ORGANIK</div>
                <div class="art-tile art-recycle"><span>♻️</span>ANORGANIK</div>
                <div class="art-tile art-hazard"><span>⚠️</span>B3</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

st.markdown(
    """
    <div class="section-heading">
        <div><h2>Kenali kategorinya</h2><p>Tiga kelompok sampah yang dideteksi model.</p></div>
    </div>
    """,
    unsafe_allow_html=True,
)
category_columns = st.columns(3, gap="medium")
category_cards = [
    ("category-organic", "🍃", "Organik", "Sisa makanan, daun, dan bahan yang mudah terurai."),
    ("category-recycle", "♻️", "Anorganik", "Plastik, kertas, kaca, dan material yang dapat dipilah."),
    ("category-hazard", "⚠️", "B3", "Bahan berbahaya seperti baterai atau limbah kimia."),
]
for column, (style, icon, name, description) in zip(category_columns, category_cards):
    with column:
        st.markdown(
            f'<div class="category-card {style}"><div class="category-icon">{icon}</div><h3>{name}</h3><p>{description}</p></div>',
            unsafe_allow_html=True,
        )

st.markdown(
    """
    <div class="section-heading" style="margin-top: 30px;">
        <div><h2>Mulai klasifikasi</h2><p>Gunakan foto yang jelas dan fokus pada satu objek.</p></div>
    </div>
    """,
    unsafe_allow_html=True,
)

with st.container(border=True):
    input_column, aside_column = st.columns([1.1, 0.9], gap="large", vertical_alignment="center")
    with input_column:
        sumber = st.radio(
            "Metode input",
            ["Unggah gambar", "Kamera langsung"],
            horizontal=True,
            label_visibility="collapsed",
        )
        if sumber == "Unggah gambar":
            uploaded_file = st.file_uploader(
                "Pilih foto sampah (JPG/JPEG/PNG)",
                type=["jpg", "jpeg", "png"],
            )
        else:
            uploaded_file = st.camera_input("Ambil foto sampah")
    with aside_column:
        st.markdown(
            """
            <div class="input-aside">
                <div class="aside-icon">📷</div>
                <strong>Foto yang membantu hasil lebih baik</strong>
                <p>Pastikan objek terlihat jelas, pencahayaan cukup, dan latar tidak terlalu ramai. Format JPG, JPEG, atau PNG.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("RGB")
    img_resized = image.resize((224, 224))
    img_array = np.array(img_resized, dtype=np.float32)
    img_batch = np.expand_dims(img_array, axis=0)

    predictions = model.predict(img_batch, verbose=0)[0]
    predicted_idx = int(np.argmax(predictions))
    predicted_class = class_names[predicted_idx]
    confidence = float(predictions[predicted_idx]) * 100

    st.markdown(
        """
        <div class="section-heading" style="margin-top: 30px;">
            <div><h2>Hasil pemindaian</h2><p>Model membandingkan gambar dengan semua kategori.</p></div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    preview_column, result_column = st.columns([0.9, 1.1], gap="large")
    with preview_column:
        st.image(image, caption="Gambar yang dianalisis", use_container_width=True)
    with result_column:
        st.markdown(
            f'<div class="result-card"><div class="result-kicker">Kategori terdeteksi</div><div class="result-name">{predicted_class}</div><div class="result-confidence">Keyakinan model: <strong>{confidence:.2f}%</strong></div></div>',
            unsafe_allow_html=True,
        )
        st.markdown("**Rincian probabilitas**")
        for index, class_name in enumerate(class_names):
            score = float(predictions[index])
            st.markdown(f"{class_name} · {score * 100:.1f}%")
            st.progress(min(max(score, 0.0), 1.0))

st.markdown(
    """
    <div class="site-footer">
        <span>PilahAI · Klasifikasi sampah</span>
        <span>Untuk edukasi dan pemilahan awal</span>
    </div>
    """,
    unsafe_allow_html=True,
)