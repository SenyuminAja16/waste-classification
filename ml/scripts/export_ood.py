"""Buat models/ood_raw.joblib: detektor kasar "bukan sampah" untuk demo (versi .py dari sel ekspor notebook).

Jarak rata-rata ke K tetangga terdekat di ruang fitur RAW (47) pada data train+val. Tetangga dari objek yang sama
dibuang (foto atas dan miring mirip), supaya ambang tidak terlalu kecil. Ambang = persentil 95 jarak itu.

Pemakaian:  python -m ml.scripts.export_ood
"""
import sys

import joblib
import numpy as np
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

from core.config import METADATA_CSV, MODELS_DIR
from ml.data import read_metadata
from ml.features import build_features

CLIP, K_OOD = 5.0, 5


def main():
    if not METADATA_CSV.exists():
        sys.exit(f"{METADATA_CSV} belum ada. Jalankan dulu: python -m dataset.scripts.prepare_dataset")
    df = read_metadata()
    dev = (df.subset != "test").to_numpy()      # train + val saja
    X = build_features(df, "raw")[dev]
    ids = df.id_objek.to_numpy()[dev]

    scaler = StandardScaler().fit(X)
    Z = np.clip(scaler.transform(X), -CLIP, CLIP)
    nn = NearestNeighbors(n_neighbors=K_OOD + 2).fit(Z)
    dist, ind = nn.kneighbors(Z)
    d_loo = [np.mean([d for d, j in zip(dist[i], ind[i]) if ids[j] != ids[i]][:K_OOD]) for i in range(len(Z))]

    MODELS_DIR.mkdir(exist_ok=True)
    out = MODELS_DIR / "ood_raw.joblib"
    joblib.dump({"scaler": scaler, "nn": nn, "k": K_OOD, "clip": CLIP,
                 "ambang": float(np.percentile(d_loo, 95)), "median": float(np.median(d_loo))}, out)
    print(f"Tersimpan: {out}")


if __name__ == "__main__":
    main()
