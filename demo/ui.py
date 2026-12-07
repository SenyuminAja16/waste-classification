"""Tampilan hasil perbandingan 6 model (dipisah dari app.py supaya bisa diuji)."""
import cv2
import pandas as pd
import streamlit as st

from core.config import CLASS_INFO, CLASSES, SCENARIOS
from demo.analysis import BARIS, REFERENSI, hasil_ok, nilai, paling_yakin, teks_analisis, terbaik_umum
from demo.predict import Result


def penuh(fn, *args, **kw):
    """Panggil elemen Streamlit dengan lebar penuh; kompatibel dengan versi lama (use_container_width) dan baru (width)."""
    try:
        return fn(*args, width="stretch", **kw)
    except Exception:  # noqa: BLE001
        return fn(*args, use_container_width=True, **kw)


def _rgb(im):
    return im if im.ndim == 2 else cv2.cvtColor(im, cv2.COLOR_BGR2RGB)


def banner(pen):
    if pen.status == "sampah":
        st.success(f"## ✅ Gambar ini **sampah**: {CLASS_INFO[pen.kelas]['emoji']} {CLASS_INFO[pen.kelas]['title']}")
    elif pen.status == "bukan_sampah":
        st.error("## ❌ Gambar ini **bukan sampah** (di luar plastik, kertas, dan kardus)")
    elif pen.status == "ragu":
        st.warning("## ⚠️ Belum yakin: mungkin sampah, mungkin bukan")
    else:
        st.info("## Belum ada model yang tersedia")
    for a in pen.alasan:
        st.caption("• " + a)


def kartu(sid, h, lencana):
    with st.container(border=True):
        st.markdown(f"**{SCENARIOS[sid].short}**")
        if isinstance(h, Result):
            info = CLASS_INFO[h.label]
            st.markdown(f"### {info['emoji']} {info['title']}")
            st.metric("Keyakinan", f"{h.confidence * 100:.1f}%")
            for c in CLASSES:
                st.progress(min(max(h.probs[c], 0.0), 1.0), text=f"{CLASS_INFO[c]['title']}: {h.probs[c] * 100:.1f}%")
            for l in lencana:
                st.caption(l)
        else:
            st.info(h.alasan)


def render_hasil(base, hasil, pcd, ood_info):
    """base: citra resize BGR; hasil: {id: Result | Gagal}; pcd: keluaran run_pcd atau None; ood_info: dict atau None."""
    pen = nilai(hasil, ood_info)
    ok = hasil_ok(hasil)
    banner(pen)

    st.subheader("Perbandingan 6 model")
    sy, tu = paling_yakin(ok), terbaik_umum(ok)
    for input_, sids in BARIS.items():
        st.markdown(f"**Input {input_}**")
        for col, sid in zip(st.columns(len(sids)), sids):
            lencana = []
            if sid == sy and len(ok) > 1:
                lencana.append("⭐ paling yakin untuk foto ini")
            if sid == tu and len(ok) > 1:
                lencana.append("🏆 F1 uji tertinggi")
            with col:
                kartu(sid, hasil[sid], lencana)

    st.subheader("Analisis")
    for t in teks_analisis(hasil, pen):
        st.markdown("- " + t)

    if ok:
        baris = [{"Model": SCENARIOS[s].name.split(": ")[-1], "Prediksi": CLASS_INFO[r.label]["title"],
                  "Keyakinan": f"{r.confidence * 100:.1f}%", "F1 uji (referensi)": f"{REFERENSI.get(s, {}).get('f1_test', float('nan')):.3f}"}
                 for s, r in ok.items()]
        baris.append({"Model": "Gabungan (terbobot F1 uji)", "Prediksi": CLASS_INFO[pen.kelas]["title"],
                      "Keyakinan": f"{pen.conf * 100:.1f}%", "F1 uji (referensi)": "-"})
        penuh(st.dataframe, pd.DataFrame(baris), hide_index=True)

    if pcd:
        with st.expander("Lihat tahap PCD"):
            langkah = [("Resize 4:3", pcd["resized"]), ("CLAHE", pcd["enhanced"]),
                       ("Mask segmentasi", pcd["mask"]), ("Hasil (dipakai model)", pcd["segmented"])]
            if pcd.get("roi") is not None:
                langkah.append(("ROI", pcd["roi"]))
            for col, (cap, im) in zip(st.columns(len(langkah)), langkah):
                penuh(col.image, _rgb(im), caption=cap)

    with st.expander("Cara kerja dan keterbatasan"):
        st.markdown(
            "- **6 model:** input Raw atau PCD, masing-masing dengan Machine Learning (Random Forest dengan fitur warna, tekstur, "
            "dan bentuk) serta dua CNN Deep Learning (MobileNetV2 dan EfficientNet-B0).\n"
            "- **Prediksi gabungan:** rata-rata probabilitas keenam model, dibobot dengan F1 pada data uji.\n"
            "- **'Sampah / bukan sampah' adalah perkiraan.** Model hanya dilatih pada plastik, kertas, dan kardus, "
            "jadi tidak pernah melihat contoh bukan-sampah. Penilaiannya memakai jarak fitur foto ke foto latih dan keyakinan model, "
            "sehingga bisa keliru (benda non-sampah yang mirip, atau sampah dengan latar sangat berbeda).\n"
            "- **F1 uji** hanya referensi dari test set kecil (24 objek); satu objek yang salah menggeser angka sekitar 4 poin."
        )
