"""Detektor kasar "bukan sampah" berbasis jarak fitur ke data latih (kNN).

Ini HEURISTIK, bukan klasifikasi sungguhan: model hanya dilatih pada 3 jenis sampah, jadi tidak pernah melihat
contoh "bukan sampah". Foto yang fiturnya jauh dari semua foto latih ditandai sebagai kemungkinan bukan sampah.

Artefak `models/ood_raw.joblib` dibuat oleh sel ekspor di notebook (lihat README demo).
"""
from functools import lru_cache

import joblib
import numpy as np

from core.config import MODELS_DIR

OOD_FILE = "ood_raw.joblib"


def tersedia() -> bool:
    return (MODELS_DIR / OOD_FILE).exists()


@lru_cache(maxsize=1)
def _muat():
    return joblib.load(MODELS_DIR / OOD_FILE)


def skor(x_raw) -> dict | None:
    """x_raw: vektor fitur RAW (47). Mengembalikan jarak, ambang, dan rasio (rasio > 1 = lebih jauh dari 95% foto latih)."""
    if not tersedia():
        return None
    try:
        art = _muat()
        z = np.clip(art["scaler"].transform(np.asarray(x_raw, dtype=float).reshape(1, -1)), -art.get("clip", 5.0), art.get("clip", 5.0))
        d = float(art["nn"].kneighbors(z, n_neighbors=art["k"])[0].mean())
    except Exception:
        return None
    return {"jarak": d, "ambang": float(art["ambang"]), "rasio": d / float(art["ambang"])}
