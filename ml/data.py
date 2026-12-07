"""Baca data/metadata.csv untuk script ML, dengan nama kolom format lama (kelas, id_objek, subset, posisi, path)."""
from pathlib import Path

import pandas as pd

from core.config import CLASSES, DATA_DIR, METADATA_CSV, ROOT


def read_metadata(path: Path = METADATA_CSV) -> pd.DataFrame:
    """Hanya foto yang sudah punya split. `path` relatif terhadap ROOT, jadi `ROOT / path` tetap berlaku."""
    photos = pd.read_csv(path, dtype=str)
    photos = photos[photos["split"].notna()].reset_index(drop=True)
    if not photos["label"].isin(CLASSES).all():
        raise ValueError("metadata.csv berisi label di luar config.CLASSES.")
    base = DATA_DIR.relative_to(ROOT)
    return pd.DataFrame({
        "kelas": photos["label"],
        "id_objek": photos["object_id"],
        "subset": photos["split"],
        "posisi": photos["view"] if "view" in photos else "",
        "path": [(base / p).as_posix() for p in photos["raw_path"]],
    })
