# Ringkasan hasil

## EDA

| Kelas | Foto | Objek |
|---|---|---|
| plastik | 106 | 53 |
| kertas | 102 | 51 |
| kardus | 100 | 50 |

Gambar: eda_distribusi.png, eda_kualitas.png, eda_contoh.png

## PCD

PCD tim (`pcd.pipeline.run_pcd`): CLAHE + GrabCut + morfologi.

| Kelas | Median luas mask | Segmentasi gagal | Foto |
|---|---|---|---|
| plastik | 0.19 | 0 | 106 |
| kertas | 0.19 | 0 | 102 |
| kardus | 0.27 | 0 | 100 |

## Perbandingan cepat dua skenario (F1 macro, CV per objek)

Setelan tetap: SVM RBF C=1.0, gamma=0.01; Random Forest max_depth=5, min_samples_leaf=3; class_weight seimbang.

| Skenario | Jumlah fitur | SVM | Random Forest |
|---|---|---|---|
| RAW + ML | 47 | 0.481 ± 0.064 | 0.585 ± 0.064 |
| PCD + ML | 61 | 0.654 ± 0.066 | 0.662 ± 0.075 |

## Ablation fitur

| Fitur | F1 SVM, RAW + ML | F1 SVM, PCD + ML |
|---|---|---|
| bentuk | - | 0.434 ± 0.095 |
| tekstur | 0.498 ± 0.072 | 0.541 ± 0.069 |
| warna | 0.417 ± 0.060 | 0.606 ± 0.081 |
| tekstur + bentuk | - | 0.511 ± 0.083 |
| warna + bentuk | - | 0.612 ± 0.096 |
| warna + tekstur | 0.481 ± 0.064 | 0.659 ± 0.066 |
| warna + tekstur + bentuk | - | 0.654 ± 0.066 |

## Parameter terpilih (tiap skenario)

**RAW + ML**: model **random_forest** | fitur: 47 | class_weight: balanced | F1 CV tuning: 0.562

| Parameter | Nilai |
|---|---|
| max_depth | 3 |
| min_samples_leaf | 8 |

**PCD + ML**: model **random_forest** | fitur: 61 | class_weight: balanced | F1 CV tuning: 0.646

| Parameter | Nilai |
|---|---|
| max_depth | 3 |
| min_samples_leaf | 8 |

Grid (sama untuk kedua skenario): C [0.1, 0.3, 1, 3, 10, 30, 100], gamma [0.0005, 0.001, 0.002, 0.005, 0.01, 0.02, 0.05] (SVM RBF); C [0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1] (SVM linear); max_depth [3, 4, 5, 6, 8], min_samples_leaf [2, 4, 8] (RF). Dipilih dengan aturan 1 SE, CV per objek x 3 seed, lipatan sama.

## Perbandingan RAW + ML vs PCD + ML

Data, split, lipatan CV, dan grid tuning sama untuk kedua skenario.

| Metrik | RAW + ML | PCD + ML | Selisih (PCD − RAW) |
|---|---|---|---|
| Model terpilih | random_forest | random_forest |  |
| Jumlah fitur | 47 | 61 |  |
| F1 latih | 0.803 | 0.793 | -0.010 |
| F1 CV per foto | 0.588 | 0.635 | 0.047 |
| Selisih latih-CV (overfitting) | 0.215 | 0.158 | -0.057 |
| Accuracy CV per foto | 0.588 | 0.635 | 0.046 |
| F1 CV per objek (n=130) | 0.608 | 0.645 | 0.037 |
| Recall plastik (CV) | 0.522 | 0.622 | 0.100 |
| Recall kertas (CV) | 0.651 | 0.640 | -0.012 |
| Recall kardus (CV) | 0.595 | 0.643 | 0.048 |
| F1 test per foto | 0.547 | 0.603 | 0.055 |
| Accuracy test per foto | 0.562 | 0.604 | 0.042 |
| F1 test per objek (n=24) | 0.574 | 0.668 | 0.094 |

Per lipatan CV: PCD lebih tinggi di 4 dari 5 lipatan; rata-rata selisih F1 +0.044 (SE 0.026). **PCD + ML sedikit lebih tinggi, tapi beda tipis (masih dalam rentang noise).**

Gambar: perbandingan_skenario.png, confusion_matrix_cv_raw.png, confusion_matrix_cv_pcd.png, confusion_matrix_test_raw.png, confusion_matrix_test_pcd.png

## Perbandingan setelan lama vs baru (data dan split sama, kedua skenario)

RAW + ML: SVM lama memilih {'clf__C': 10, 'clf__gamma': 0.01}; SVM baru memilih {'C': 3, 'gamma': 0.02}.
PCD + ML: SVM lama memilih {'clf__C': 1, 'clf__gamma': 0.01}; SVM baru memilih {'C': 1, 'gamma': 0.005}.

| Metrik | RAW + ML | SVM lama | RAW + ML | SVM baru | RAW + ML | Terpilih (random_forest) | PCD + ML | SVM lama | PCD + ML | SVM baru | PCD + ML | Terpilih (random_forest) |
|---|---|---|---|---|---|---|
| F1 latih | 0.973 | 0.973 | 0.803 | 0.874 | 0.792 | 0.793 |
| F1 CV per foto | 0.536 | 0.559 | 0.588 | 0.619 | 0.626 | 0.635 |
| Selisih latih-CV | 0.437 | 0.414 | 0.215 | 0.256 | 0.165 | 0.158 |
| F1 CV per objek | 0.586 | 0.600 | 0.608 | 0.652 | 0.646 | 0.645 |
| Recall plastik (CV) | 0.422 | 0.467 | 0.522 | 0.678 | 0.678 | 0.622 |
| Recall kertas (CV) | 0.570 | 0.605 | 0.651 | 0.581 | 0.605 | 0.640 |
| Recall kardus (CV) | 0.619 | 0.607 | 0.595 | 0.595 | 0.595 | 0.643 |
| F1 test per foto | 0.701 | 0.643 | 0.547 | 0.708 | 0.687 | 0.603 |

## Akurasi CV menurut metadata

| Kolom | Nilai | n foto | RAW + ML | PCD + ML |
|---|---|---|---|---|
| kondisi | bersih | 152 | 59% | 66% |
| kondisi | rusak | 80 | 62% | 66% |
| kondisi | kotor | 28 | 50% | 39% |
| cahaya | dalam-lampu | 124 | 54% | 55% |
| cahaya | dalam-alami | 72 | 62% | 75% |
| cahaya | luar-terang | 38 | 45% | 61% |
| cahaya | luar-teduh | 26 | 92% | 77% |
| lokasi | kost/rumah | 246 | 57% | 63% |
| lokasi | UB | 12 | 83% | 58% |
| lokasi | tempat umum | 2 | 100% | 100% |
| anggota | Farhan | 96 | 59% | 66% |
| anggota | Jefri | 82 | 61% | 59% |
| anggota | Mafaza | 82 | 56% | 66% |

## Model akhir

Skenario terbaik menurut F1 CV (train+val): **PCD + ML**. Kedua skenario disimpan di `model_skenario.joblib`.

## Pasangan kelas yang tertukar (CV)

| Benar → prediksi | RAW + ML | PCD + ML |
|---|---|---|
| plastik → kertas | 24 | 18 |
| kertas → kardus | 16 | 20 |
| kardus → plastik | 19 | 16 |
| plastik → kardus | 19 | 16 |
| kardus → kertas | 15 | 14 |
