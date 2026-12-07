"""Kandidat model Machine Learning (SVM RBF, SVM linear, Random Forest).

Dipindahkan dari notebook `klasifikasi_sampah_pcd2_1_ekspor.ipynb` (bagian 5 dan 6), jadi hasilnya sama dengan
yang dilaporkan di notebook:
  - class_weight seimbang untuk semua model
  - gamma SVM ditetapkan eksplisit lewat grid (bukan "scale")
  - grid C diperluas, Random Forest dibatasi kedalamannya

Kontrak (dipakai ml/scripts/train_ml.py):
    candidates(seed) -> dict[nama_model] = (estimator, param_grid)
"""
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

C_GRID = [0.1, 0.3, 1, 3, 10, 30, 100]                        # SVM RBF
GAMMA_GRID = [0.0005, 0.001, 0.002, 0.005, 0.01, 0.02, 0.05]  # SVM RBF
C_LINEAR = [0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1]            # SVM linear
RF_DEPTH_GRID = [3, 4, 5, 6, 8]
RF_LEAF_GRID = [2, 4, 8]


def candidates(seed: int = 42) -> dict:
    svm_rbf = Pipeline([("sc", StandardScaler()),
                        ("clf", SVC(kernel="rbf", class_weight="balanced", probability=True, random_state=seed))])
    svm_linear = Pipeline([("sc", StandardScaler()),
                           ("clf", SVC(kernel="linear", class_weight="balanced", probability=True, random_state=seed))])
    forest = Pipeline([("clf", RandomForestClassifier(n_estimators=300, class_weight="balanced_subsample",
                                                      random_state=seed))])
    return {
        "svm_rbf": (svm_rbf, {"clf__C": C_GRID, "clf__gamma": GAMMA_GRID}),
        "svm_linear": (svm_linear, {"clf__C": C_LINEAR}),
        "random_forest": (forest, {"clf__max_depth": RF_DEPTH_GRID, "clf__min_samples_leaf": RF_LEAF_GRID}),
    }
