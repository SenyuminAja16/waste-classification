"""Inference untuk 6 model: 2 ML + 4 DL (dipakai app.py)."""
import hashlib
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import numpy as np

from core.config import CLASSES, MODELS_DIR, SCENARIOS
from core.image import resize_43
from dl.transforms import to_rgb, to_tensor
from ml.features import extract_features
from pcd.pipeline import run_pcd


class ModelNotFound(Exception):
    def __init__(self, scenario, path):
        super().__init__(f"Model untuk {scenario.name} belum ada: {path}")
        self.scenario, self.path = scenario, path


@dataclass
class Result:
    scenario_id: int
    label: str
    probs: dict
    is_demo: bool = False
    pcd_steps: dict = field(default_factory=dict)

    @property
    def confidence(self) -> float:
        return self.probs[self.label]


def model_path(scenario_id: int) -> Path:
    return MODELS_DIR / SCENARIOS[scenario_id].file


def model_available(scenario_id: int) -> bool:
    return model_path(scenario_id).exists()


@lru_cache(maxsize=4)
def _load_ml(path: str):
    import joblib
    return joblib.load(path)


def _predict_ml(path: Path, img, mask) -> np.ndarray:
    model = _load_ml(str(path))
    x = np.asarray(extract_features(img, mask)).reshape(1, -1)
    if hasattr(model, "predict_proba"):
        p = model.predict_proba(x)[0]
    else:
        p = np.zeros(len(model.classes_))
        p[list(model.classes_).index(model.predict(x)[0])] = 1.0
    out = np.zeros(len(CLASSES))
    for cls, val in zip(model.classes_, p):
        idx = CLASSES.index(cls) if isinstance(cls, str) else int(cls)
        out[idx] = val
    return out


@lru_cache(maxsize=4)
def _load_dl(path: Path, _mtime_ns: int):
    from dl.utils import load_checkpoint

    model, image_size = load_checkpoint(path, "cpu")
    return model.eval(), image_size


def _predict_dl(path: Path, img) -> np.ndarray:
    import torch
    model, image_size = _load_dl(path, path.stat().st_mtime_ns)
    x = to_tensor(to_rgb(img, image_size)).unsqueeze(0)
    with torch.no_grad():
        return torch.softmax(model(x), dim=1)[0].numpy()


def _demo_probs(img) -> np.ndarray:
    seed = int(hashlib.md5(img.tobytes()).hexdigest()[:8], 16)
    return np.random.default_rng(seed).dirichlet([1.0] * len(CLASSES))


def predict(scenario_id: int, img_bgr: np.ndarray, allow_demo: bool = False) -> Result:
    sc = SCENARIOS[scenario_id]
    base = resize_43(img_bgr)
    steps, mask, model_input = {}, None, base
    if sc.use_pcd:
        try:
            steps = run_pcd(base)
            model_input, mask = steps["segmented"], steps["mask"]
        except NotImplementedError:
            if not allow_demo:      # mode demo boleh lewati PCD yang belum diisi
                raise

    path, is_demo = model_path(scenario_id), False
    if not path.exists():
        if not allow_demo:
            raise ModelNotFound(sc, path)
        probs, is_demo = _demo_probs(img_bgr), True
    elif sc.kind == "ml":
        probs = _predict_ml(path, model_input, mask)
    else:
        probs = _predict_dl(path, model_input)

    probs_d = {c: float(p) for c, p in zip(CLASSES, probs)}
    return Result(scenario_id, max(probs_d, key=probs_d.get), probs_d, is_demo, steps)


# ======================================================================================
# Perbandingan semua model sekaligus (dipakai demo/app.py)
# ======================================================================================
@dataclass
class Gagal:
    """Skenario yang tidak bisa dijalankan (model belum ada, dependensi kurang, atau error)."""
    scenario_id: int
    alasan: str
    kode: str = "error"   # "tidak_ada" | "dependensi" | "error"


def fitur_raw(img_resized: np.ndarray) -> np.ndarray:
    """Fitur RAW (47) untuk detektor 'bukan sampah'."""
    return np.asarray(extract_features(img_resized))


def predict_all(img_bgr: np.ndarray, urutan=tuple(SCENARIOS)):
    """Jalankan semua skenario pada satu foto. PCD hanya dijalankan SEKALI dan dipakai bersama.

    Mengembalikan (hasil, base, pcd): hasil = {id_skenario: Result | Gagal}.
    """
    base = resize_43(img_bgr)
    pcd, pcd_err = None, None
    if any(SCENARIOS[s].use_pcd and model_available(s) for s in urutan):
        try:
            pcd = run_pcd(base)
        except Exception as e:  # noqa: BLE001
            pcd_err = e

    hasil = {}
    for sid in urutan:
        sc = SCENARIOS[sid]
        path = model_path(sid)
        if not path.exists():
            hasil[sid] = Gagal(sid, f"Model belum tersedia (`models/{path.name}`).", "tidak_ada")
            continue
        try:
            if sc.use_pcd:
                if pcd is None:
                    raise RuntimeError(f"PCD gagal dijalankan: {pcd_err}")
                inp, mask = pcd["segmented"], pcd["mask"]
            else:
                inp, mask = base, None
            probs = _predict_ml(path, inp, mask) if sc.kind == "ml" else _predict_dl(path, inp)
            probs_d = {c: float(p) for c, p in zip(CLASSES, probs)}
            hasil[sid] = Result(sid, max(probs_d, key=probs_d.get), probs_d, False, pcd if sc.use_pcd else {})
        except ImportError:
            hasil[sid] = Gagal(sid, "Butuh `torch` dan `torchvision` untuk skenario Deep Learning.", "dependensi")
        except NotImplementedError as e:
            hasil[sid] = Gagal(sid, f"Bagian belum diisi: {e}", "error")
        except Exception as e:  # noqa: BLE001
            hasil[sid] = Gagal(sid, f"Gagal: {e}", "error")
    return hasil, base, pcd
