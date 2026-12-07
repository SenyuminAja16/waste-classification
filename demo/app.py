"""Demo klasifikasi sampah: upload foto, lihat perbandingan 6 model, analisis, dan penilaian sampah / bukan sampah.

Jalankan:  uv run --group dl streamlit run demo/app.py
"""
import hashlib
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # supaya `core`, `demo`, dll. bisa di-import saat deploy (tanpa install paket)

import cv2
import streamlit as st

from core.config import SCENARIOS
from core.image import load_image
from demo import ood
from demo.analysis import URUTAN
from demo.predict import fitur_raw, model_available, predict_all
from demo.ui import penuh, render_hasil

st.set_page_config(page_title="Klasifikasi Sampah", page_icon="♻️", layout="wide")
st.title("♻️ Klasifikasi Sampah: perbandingan 6 model")
st.caption("Upload satu foto. Input Raw dan PCD masing-masing diklasifikasikan oleh Machine Learning, MobileNetV2, dan "
           "EfficientNet-B0; hasilnya ditampilkan berdampingan, lengkap dengan analisisnya.")

with st.sidebar:
    st.header("Status model")
    for sid in URUTAN:
        st.write(("✅ " if model_available(sid) else "❌ ") + SCENARIOS[sid].short)
    st.write(("✅ " if ood.tersedia() else "⚪ ") + "Detektor bukan-sampah")
    st.caption("Model dibaca dari folder `models/`.")

st.subheader("1. Upload foto")
up = st.file_uploader("Foto sampah (satu objek per foto)", type=["jpg", "jpeg", "png", "webp"], label_visibility="collapsed")

if up is None:
    st.info("Upload foto dulu.")
    st.stop()

data = up.getvalue()
kunci = hashlib.md5(data).hexdigest()
img = load_image(up)
kiri, kanan = st.columns([1, 2], gap="large")
with kiri:
    penuh(st.image, cv2.cvtColor(img, cv2.COLOR_BGR2RGB), caption="Foto yang diupload")
with kanan:
    st.subheader("2. Prediksi")
    jalan = penuh(st.button, "🔍 Prediksi dengan 6 model", type="primary")

if jalan:
    with st.spinner("Menjalankan 6 model (PCD dijalankan sekali)..."):
        hasil, base, pcd = predict_all(img, URUTAN)
        try:
            info_ood = ood.skor(fitur_raw(base))
        except Exception:  # noqa: BLE001
            info_ood = None
    st.session_state["demo"] = {"kunci": kunci, "hasil": hasil, "base": base, "pcd": pcd, "ood": info_ood}

state = st.session_state.get("demo")
if state and state["kunci"] == kunci:
    st.divider()
    render_hasil(state["base"], state["hasil"], state["pcd"], state["ood"])
else:
    with kanan:
        st.info("Klik **Prediksi** untuk menjalankan keenam model.")
