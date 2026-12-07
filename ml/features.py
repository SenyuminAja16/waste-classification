"""Ekstraksi fitur handcrafted. HARUS identik dengan fungsi `fitur()` di notebook (dipakai Streamlit dan training).

    extract_features(img_bgr, mask=None) -> np.ndarray 1D float32
        mask=None (skenario RAW) : 47 fitur = warna 32 + tekstur 15
        mask dari PCD            : 61 fitur = warna 32 + tekstur 15 + bentuk 14

    warna   (32) histogram HSV ternormalisasi: H 16 + S 8 + V 8, di dalam area objek
    tekstur (15) GLCM 5 (jarak 1 dan 2, 4 sudut dirata-rata) + LBP uniform 10 bin, pada crop objek
    bentuk  (14) area, extent, aspect ratio, solidity, perimeter, eccentricity, circularity + 7 Hu Moments (log)

Bentuk hanya dihitung bila ada mask (tanpa segmentasi, bentuk konstan dan tidak informatif).
Setelah file ini diubah, latih ulang model dan ekspor ke models/.
"""
import cv2
import numpy as np
import pandas as pd
from skimage.feature import graycomatrix, graycoprops, local_binary_pattern
from skimage.measure import regionprops

from core.config import FEATURES_CACHE_DIR, ROOT
from core.image import load_image, resize_43
from pcd.pipeline import run_pcd

# Posisi kelompok di dalam vektor (untuk ablation). Bentuk (47:61) hanya ada pada skenario PCD.
FEATURE_GROUPS = {"warna": slice(0, 32), "tekstur": slice(32, 47), "bentuk": slice(47, 61)}
COLOR_BINS = (16, 8, 8)


def _norm(h):
    h = h.flatten().astype(np.float64)
    return h / h.sum() if h.sum() > 0 else h


def _color(img, mask):
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    return np.concatenate([_norm(cv2.calcHist([hsv], [0], mask, [16], [0, 180])),
                           _norm(cv2.calcHist([hsv], [1], mask, [8], [0, 256])),
                           _norm(cv2.calcHist([hsv], [2], mask, [8], [0, 256]))])


def _texture(img, mask):
    x, y0, bw, bh = cv2.boundingRect(mask)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    crop = gray[y0:y0 + bh, x:x + bw] if bw >= 16 and bh >= 16 else gray
    glcm = graycomatrix((crop // 8).astype(np.uint8), distances=[1, 2], angles=[0, np.pi / 4, np.pi / 2, 3 * np.pi / 4],
                        levels=32, symmetric=True, normed=True)
    glcm_f = np.array([graycoprops(glcm, p).mean() for p in
                       ["contrast", "dissimilarity", "homogeneity", "energy", "correlation"]])
    lbp = _norm(np.histogram(local_binary_pattern(crop, 8, 1, "uniform"), bins=10, range=(0, 10))[0])
    return np.nan_to_num(np.concatenate([glcm_f, lbp]))


def _shape(mask):
    h, w = mask.shape
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return np.zeros(14)
    c = max(cnts, key=cv2.contourArea)
    area, per = cv2.contourArea(c), cv2.arcLength(c, True)
    _, _, rw, rh = cv2.boundingRect(c)
    hull = max(cv2.contourArea(cv2.convexHull(c)), 1.0)
    reg = regionprops((mask > 0).astype(np.uint8))
    dasar = [area / (h * w), area / max(rw * rh, 1), rw / max(rh, 1), area / hull, per / (2 * (h + w)),
             reg[0].eccentricity if reg else 0.0, 4 * np.pi * area / per ** 2 if per > 0 else 0.0]
    hu = cv2.HuMoments(cv2.moments(c)).flatten()
    hu = -np.sign(hu) * np.log10(np.abs(hu) + 1e-30)
    return np.concatenate([dasar, hu])


def extract_features(img_bgr, mask=None):
    m = np.full(img_bgr.shape[:2], 255, np.uint8) if mask is None else mask
    parts = [_color(img_bgr, m), _texture(img_bgr, m)]
    if mask is not None:                      # bentuk hanya bila ada mask (skenario PCD)
        parts.append(_shape(mask))
    return np.nan_to_num(np.concatenate(parts)).astype(np.float32)


def build_features(df: pd.DataFrame, tag: str, refresh: bool = False) -> np.ndarray:
    """Matriks fitur (n_foto x n_fitur). tag 'pcd': resize → PCD → fitur. tag 'raw': resize → fitur.
    Di-cache di cache/features/. Pakai refresh=True kalau PCD / fitur diubah."""
    cache = FEATURES_CACHE_DIR / f"features_{tag}.npz"
    paths = df.path.to_numpy()
    if cache.exists() and not refresh:
        z = np.load(cache, allow_pickle=True)
        if np.array_equal(z["paths"], paths):
            print(f"[{tag}] fitur dari cache: {cache.name}")
            return z["X"]
    feats = []
    for i, p in enumerate(paths, 1):
        img = resize_43(load_image(ROOT / p))
        if tag == "pcd":
            s = run_pcd(img)
            feats.append(extract_features(s["segmented"], s["mask"]))
        else:
            feats.append(extract_features(img))
        if i % 50 == 0 or i == len(paths):
            print(f"[{tag}] ekstraksi fitur {i}/{len(paths)}", end="\r")
    print()
    X = np.stack(feats)
    FEATURES_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    np.savez(cache, X=X, paths=paths)
    return X
