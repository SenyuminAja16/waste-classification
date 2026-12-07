"""Analisis 6 model (2 ML + 4 DL) dan penilaian "sampah / bukan sampah" untuk satu foto."""
from collections import Counter
from dataclasses import dataclass

import numpy as np

from core.config import CLASS_INFO, CLASSES, SCENARIOS
from demo.predict import Result

BARIS = {"Raw": (2, 4, 6), "PCD": (1, 3, 5)}   # tampilan: satu baris per input, kolom ML, MobileNetV2, EfficientNet-B0
URUTAN = BARIS["Raw"] + BARIS["PCD"]
PASANGAN_PCD = ((2, 1, "Machine Learning"), (4, 3, "MobileNetV2"), (6, 5, "EfficientNet-B0"))   # (raw, pcd, nama)

# Hasil uji (F1 macro pada test set) tiap model. >>> UBAH SESUAI HASIL FINAL TIM <<<
# ML: ml/hasil/ringkasan.md. DL: reports/dl/head3_full_finetune/*/test.json.
REFERENSI = {
    2: {"f1_test": 0.547, "model": "Random Forest, 47 fitur"},
    1: {"f1_test": 0.603, "model": "Random Forest, 61 fitur"},
    4: {"f1_test": 0.979, "model": "MobileNetV2"},
    3: {"f1_test": 0.852, "model": "MobileNetV2"},
    6: {"f1_test": 0.979, "model": "EfficientNet-B0"},
    5: {"f1_test": 0.807, "model": "EfficientNet-B0"},
}

# Ambang penilaian "bukan sampah" (heuristik; sesuaikan bila sudah ada contoh foto bukan-sampah)
RASIO_BUKAN = 1.5     # jarak fitur > 1,5x ambang 95% data latih  -> bukan sampah
RASIO_RAGU = 1.0      # jarak fitur > ambang                      -> ragu
CONF_RAGU = 0.45      # keyakinan gabungan di bawah ini           -> ragu
SETUJU_RAGU = 0.5     # kurang dari separuh model sepakat      -> ragu


def _f1(sid) -> float:
    return REFERENSI.get(sid, {}).get("f1_test", 1.0)


def _nama(sid) -> str:
    return SCENARIOS[sid].short


def _judul(label) -> str:
    return CLASS_INFO[label]["title"]


def hasil_ok(hasil: dict) -> dict:
    return {s: r for s, r in hasil.items() if isinstance(r, Result)}


def terbaik_umum(ok: dict):
    """Model dengan F1 uji tertinggi di antara yang tersedia."""
    return max(ok, key=_f1) if ok else None


def paling_yakin(ok: dict):
    return max(ok, key=lambda s: ok[s].confidence) if ok else None


@dataclass
class Penilaian:
    status: str                 # "sampah" | "ragu" | "bukan_sampah" | "tidak_ada"
    kelas: str | None           # kelas prediksi gabungan
    conf: float                 # keyakinan gabungan
    probs: dict                 # probabilitas gabungan
    setuju: int
    total: int
    konsensus: str | None
    alasan: list


def nilai(hasil: dict, ood: dict | None) -> Penilaian:
    ok = hasil_ok(hasil)
    if not ok:
        return Penilaian("tidak_ada", None, 0.0, {}, 0, 0, None, ["Belum ada model yang tersedia."])
    P = np.array([[r.probs[c] for c in CLASSES] for r in ok.values()])
    w = np.array([_f1(s) for s in ok])
    gab = np.average(P, axis=0, weights=w)
    gab = gab / gab.sum()
    kelas, conf = CLASSES[int(gab.argmax())], float(gab.max())
    kons, setuju = Counter(r.label for r in ok.values()).most_common(1)[0]
    total = len(ok)
    rasio = ood["rasio"] if ood else None

    alasan = []
    if rasio is not None:
        alasan.append(f"Fitur foto berjarak {rasio:.2f}x dari ambang foto latih (1,00 = batas 95% data latih).")
    else:
        alasan.append("Detektor 'bukan sampah' (models/ood_raw.joblib) belum tersedia; penilaian hanya dari keyakinan model.")
    alasan.append(f"{setuju} dari {total} model sepakat pada **{_judul(kons)}**; keyakinan gabungan {conf * 100:.0f}%.")

    if rasio is not None and (rasio > RASIO_BUKAN or (rasio > RASIO_RAGU and conf < CONF_RAGU)):
        status = "bukan_sampah"
    elif (rasio is not None and rasio > RASIO_RAGU) or conf < CONF_RAGU or setuju / total < SETUJU_RAGU:
        status = "ragu"
    else:
        status = "sampah"
    return Penilaian(status, kelas, conf, dict(zip(CLASSES, gab)), setuju, total, kons, alasan)


def teks_analisis(hasil: dict, pen: Penilaian) -> list[str]:
    ok = hasil_ok(hasil)
    if not ok:
        return ["Belum ada model yang bisa dijalankan. Pastikan model ada di folder `models/`."]
    out = []
    kons = pen.konsensus
    beda = [f"{_nama(s)} → {_judul(r.label)}" for s, r in ok.items() if r.label != kons]
    t = f"**Kesepakatan:** {pen.setuju} dari {pen.total} model memilih **{_judul(kons)}**."
    if beda:
        t += " Berbeda: " + "; ".join(beda) + "."
    out.append(t)

    sy = paling_yakin(ok)
    out.append(f"**Paling yakin untuk foto ini:** {_nama(sy)} ({ok[sy].confidence * 100:.0f}% → {_judul(ok[sy].label)}). "
               "Keyakinan antarmodel tidak sebanding langsung, jadi jangan dibaca sebagai akurasi.")

    tu = terbaik_umum(ok)
    out.append(f"**Terbaik secara umum (hasil uji):** {_nama(tu)}, F1 test {_f1(tu):.3f} ({REFERENSI.get(tu, {}).get('model', '-')}).")

    for raw_s, pcd_s, nama in PASANGAN_PCD:
        if raw_s in ok and pcd_s in ok:
            a, b = ok[raw_s], ok[pcd_s]
            if a.label != b.label:
                kal = f"PCD mengubah prediksi {nama} dari **{_judul(a.label)}** (Raw) menjadi **{_judul(b.label)}** (PCD)."
            else:
                kal = f"PCD tidak mengubah kelas {nama} (**{_judul(a.label)}**); keyakinan {a.confidence * 100:.0f}% → {b.confidence * 100:.0f}%."
            if raw_s in REFERENSI and pcd_s in REFERENSI:
                d = REFERENSI[pcd_s]["f1_test"] - REFERENSI[raw_s]["f1_test"]
                kal += f" Pada hasil uji, PCD {'menaikkan' if d > 0 else 'menurunkan'} F1 {nama} ({REFERENSI[raw_s]['f1_test']:.3f} → {REFERENSI[pcd_s]['f1_test']:.3f})."
            out.append("**Pengaruh PCD:** " + kal)

    out.append(f"**Prediksi gabungan** (rata-rata probabilitas, bobot = F1 uji): **{_judul(pen.kelas)}** ({pen.conf * 100:.0f}%).")

    if pen.status == "bukan_sampah":
        rek = "Abaikan jenis hasil di atas: foto ini kemungkinan **bukan sampah** atau terlalu berbeda dari data latih."
    elif pen.status == "ragu":
        rek = "Hasil **kurang meyakinkan**. Ambil ulang foto: satu objek, latar polos, cahaya cukup, objek mengisi 50–70% bingkai."
    elif ok[tu].label == kons:
        rek = f"Gunakan **{_nama(tu)}**: F1 uji tertinggi dan sependapat dengan mayoritas ({_judul(kons)})."
    else:
        rek = (f"Hati-hati: model terbaik umum (**{_nama(tu)}**) memilih {_judul(ok[tu].label)}, sedangkan mayoritas memilih "
               f"{_judul(kons)}. Pakai prediksi gabungan sebagai pembanding.")
    out.append("**Rekomendasi:** " + rek)
    return out
