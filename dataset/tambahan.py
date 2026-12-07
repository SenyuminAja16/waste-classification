"""Data tambahan dari demo: foto yang diupload pengguna dan sudah diberi label oleh pengguna.

Disimpan di data/tambahan/<kelas>/<md5>.<ext> beserta log.csv (waktu, label pengguna, prediksi tiap skenario).
Foto ini TIDAK pernah masuk val/test: saat dipakai untuk training, semuanya diberi split "train". Dengan begitu
angka evaluasi di val/test tetap sebanding dengan sebelumnya.
"""
import hashlib
from datetime import datetime
from pathlib import Path

import pandas as pd

from core.config import CLASSES, DATA_DIR

TAMBAHAN_DIR = DATA_DIR / "tambahan"
LOG_CSV = TAMBAHAN_DIR / "log.csv"
LOG_COLUMNS = ["waktu", "id", "raw_path", "label", "prediksi"]


def simpan(data: bytes, ext: str, label: str, prediksi: dict | None = None) -> tuple[str, bool]:
    """Simpan satu foto berlabel. Mengembalikan (raw_path relatif data/, baru?). Foto yang sama (isi sama) tidak ditulis ulang."""
    if label not in CLASSES:
        raise ValueError(f"Label harus salah satu dari {CLASSES}.")
    digest = hashlib.md5(data).hexdigest()
    ext = ext.lower().lstrip(".") or "jpg"
    rel = Path("tambahan") / label / f"{digest}.{ext}"
    path = DATA_DIR / rel
    sudah_ada = any(TAMBAHAN_DIR.glob(f"*/{digest}.*"))
    if sudah_ada:
        return rel.as_posix(), False
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    baris = pd.DataFrame([{
        "waktu": datetime.now().isoformat(timespec="seconds"), "id": f"TAMBAHAN-{digest[:8]}",
        "raw_path": rel.as_posix(), "label": label,
        "prediksi": "; ".join(f"{k}={v}" for k, v in (prediksi or {}).items()),
    }], columns=LOG_COLUMNS)
    baris.to_csv(LOG_CSV, mode="a", header=not LOG_CSV.exists(), index=False)
    return rel.as_posix(), True


def read_tambahan() -> pd.DataFrame:
    """Foto tambahan sebagai baris metadata (semua split = train). Kosong bila belum ada."""
    kolom = ["object_id", "raw_path", "label", "split"]
    if not LOG_CSV.exists():
        return pd.DataFrame(columns=kolom)
    log = pd.read_csv(LOG_CSV, dtype=str).drop_duplicates("id")
    log = log[log["raw_path"].map(lambda p: (DATA_DIR / p).is_file()) & log["label"].isin(CLASSES)]
    return pd.DataFrame({"object_id": log["id"], "raw_path": log["raw_path"], "label": log["label"], "split": "train"},
                        columns=kolom).reset_index(drop=True)
