"""Pengaturan bersama untuk dataset, pcd, ml, dl, dan demo."""
import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / ".env")

DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
METADATA_CSV = DATA_DIR / "metadata.csv"
OBJECT_SPLITS_CSV = ROOT / "dataset" / "object_splits.csv"
SPLIT_CSV = DATA_DIR / "splits" / "split.csv"
FEATURES_CACHE_DIR = ROOT / "cache" / "features"
REPORTS_DIR = ROOT / "reports"
DATASET_SUMMARY = REPORTS_DIR / "dataset" / "summary.md"
MODELS_DIR = Path(os.environ.get("WASTE_MODELS_DIR") or ROOT / "models")

SHEET_ID = os.environ.get("WASTE_SHEET_ID", "")
SHEET_CSV_URL = "https://docs.google.com/spreadsheets/d/{}/gviz/tq?tqx=out:csv&sheet=Form%20Responses%201"
LOG_SOURCES = [SHEET_CSV_URL.format(SHEET_ID)] if SHEET_ID else []

CLASSES = ["plastik", "kertas", "kardus"]

CLASS_INFO = {
    "plastik": {"title": "Plastik", "emoji": "🧴", "contoh": "botol, gelas cup, wadah/tutup plastik, kresek"},
    "kertas": {"title": "Kertas", "emoji": "📄", "contoh": "HVS, koran, struk, kertas cokelat tipis, amplop, tisu"},
    "kardus": {"title": "Kardus", "emoji": "📦", "contoh": "karton bergelombang: kardus paket, kardus mi/air mineral"},
}

SIZE_LANDSCAPE = (320, 240)
DL_INPUT = 224

SEED = 42
VAL_FRAC = 0.15
TEST_FRAC = 0.15


@dataclass(frozen=True)
class Scenario:
    id: int
    name: str
    short: str
    tag: str
    use_pcd: bool
    kind: str
    file: str
    desc: str


SCENARIOS = {
    1: Scenario(id=1, name="Skenario 1: PCD + Machine Learning", short="PCD + ML", tag="pcd",
                use_pcd=True, kind="ml", file="ml_pcd.joblib",
                desc="PCD, fitur warna/tekstur/bentuk, SVM / Random Forest"),
    2: Scenario(id=2, name="Skenario 2: Raw + Machine Learning", short="Raw + ML", tag="raw",
                use_pcd=False, kind="ml", file="ml_raw.joblib",
                desc="Foto mentah, fitur warna/tekstur/bentuk, SVM / Random Forest"),
    # Deep Learning: dua arsitektur (MobileNetV2, EfficientNet-B0) x dua input (PCD, Raw), dari eksperimen final
    # reports/dl/head3_full_finetune (head 3 epoch lalu full fine-tuning).
    3: Scenario(id=3, name="Skenario 3: PCD + Deep Learning (MobileNetV2)", short="PCD + MobileNetV2", tag="pcd",
                use_pcd=True, kind="dl", file="dl_pcd_mobilenet_v2.pt",
                desc="PCD, MobileNetV2 dengan transfer learning"),
    4: Scenario(id=4, name="Skenario 4: Raw + Deep Learning (MobileNetV2)", short="Raw + MobileNetV2", tag="raw",
                use_pcd=False, kind="dl", file="dl_raw_mobilenet_v2.pt",
                desc="Foto mentah, MobileNetV2 dengan transfer learning"),
    5: Scenario(id=5, name="Skenario 3: PCD + Deep Learning (EfficientNet-B0)", short="PCD + EfficientNet-B0",
                tag="pcd",
                use_pcd=True, kind="dl", file="dl_pcd_efficientnet_b0.pt",
                desc="PCD, EfficientNet-B0 dengan transfer learning"),
    6: Scenario(id=6, name="Skenario 4: Raw + Deep Learning (EfficientNet-B0)", short="Raw + EfficientNet-B0",
                tag="raw",
                use_pcd=False, kind="dl", file="dl_raw_efficientnet_b0.pt",
                desc="Foto mentah, EfficientNet-B0 dengan transfer learning"),
}
