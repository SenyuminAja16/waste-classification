# Klasifikasi Sampah: Plastik, Kertas, Kardus

Final Project PCD & Visi Komputer. Empat skenario dibandingkan:

| # | Skenario | File model |
|---|---|---|
| 1 | PCD + Machine Learning | `models/ml_pcd.joblib` |
| 2 | Raw + Machine Learning | `models/ml_raw.joblib` |
| 3 | PCD + Deep Learning | `models/dl_pcd_mobilenet_v2.pt`, `models/dl_pcd_efficientnet_b0.pt` |
| 4 | Raw + Deep Learning | `models/dl_raw_mobilenet_v2.pt`, `models/dl_raw_efficientnet_b0.pt` |

## Struktur proyek

| Folder | Isi |
|---|---|
| `core/` | Konfigurasi kelas dan skenario, pembacaan gambar, serta metrik evaluasi. |
| `dataset/` | Akuisisi, validasi, pembagian per objek, dan notebook eksplorasi data. |
| `pcd/` | Pipeline pengolahan citra, anotasi mask, dan evaluasi segmentasi. |
| `ml/` | Ekstraksi fitur, kandidat model, serta script training dan analisis ML. |
| `dl/` | Konfigurasi YAML, training MobileNetV2, EfficientNet-B0, atau ConvNeXt V2 Femto, dan evaluasi checkpoint. |
| `demo/` | Aplikasi Streamlit dan inferensi. |
| `reports/` | Hasil evaluasi dataset, PCD, dan eksperimen model. |
| `report/` | Naskah laporan LaTeX. |

## Menyiapkan dataset

Jalankan dari root proyek. Salin `.env.example` ke `.env` jika belum ada, lalu isi `WASTE_SHEET_ID` dengan ID Google Sheet `log_akuisisi` dari grup.

```bash
uv sync
uv run python -m dataset.scripts.prepare_dataset
```

Script menyimpan foto di `data/raw/` dan metadata di `data/metadata.csv`. Foto atas dan miring dari setiap objek masuk ke subset yang sama. Panduan sumber data, pembagian, dan alternatif CSV lokal ada di [panduan data](docs/panduan-data.md).

## Eksperimen Deep Learning

Edit [`dl/config.yaml`](dl/config.yaml) untuk memilih model, skenario `raw`, `pcd`, atau `both`, dan hyperparameter. Konfigurasi awal melatih head MobileNetV2 pada Raw. Evaluasi checkpoint terpilih pada test menggunakan folder run yang dicetak saat training.

```bash
uv run --group dl python -m dl.train
uv run --group dl python -m dl.predict reports/dl/NAMA_FOLDER_RUN
```

Training memilih `best.pt` berdasarkan F1 macro validation. Folder run juga berisi riwayat epoch, laporan metrik, dan confusion matrix. Lihat [panduan eksperimen DL](docs/panduan-data.md#eksperimen-deep-learning) untuk opsi konfigurasi dan pemakaian di Colab.

## Machine Learning

Fitur (`ml/features.py`: warna HSV, tekstur GLCM + LBP, bentuk) dan kandidat model (`ml/models.py`: SVM RBF, SVM linear, Random Forest) sudah terisi. Script ML membaca `data/metadata.csv` lewat `ml/data.py`.

```bash
uv run python -m ml.scripts.train_ml --eval-on val   # latih skenario 1 dan 2 -> models/ml_pcd.joblib, models/ml_raw.joblib
uv run python -m ml.scripts.export_ood               # detektor "bukan sampah" -> models/ood_raw.joblib
uv run python -m ml.scripts.analyze_ml               # CV, ablation, foto salah
uv run python -m ml.scripts.train_ml                 # di AKHIR saja: skor test
```

Setelah `pcd/` atau `ml/features.py` berubah, tambahkan `--refresh` agar fitur dihitung ulang. Model ML lama harus dilatih ulang kalau PCD berubah.

## Demo

Demo membandingkan 6 model sekaligus: input Raw dan PCD, masing-masing dengan Machine Learning, MobileNetV2, dan EfficientNet-B0. Model yang filenya belum ada ditampilkan sebagai belum tersedia. Isi `models/` ikut di-commit supaya demo bisa di-deploy:

| File | Sumber |
|---|---|
| `ml_raw.joblib`, `ml_pcd.joblib` | Random Forest dari `ml/hasil/model_skenario.joblib` (notebook `ml/klasifikasi_sampah_pcd2_1_ekspor.ipynb`) |
| `dl_{raw,pcd}_{mobilenet_v2,efficientnet_b0}.pt` | `best.pt` dari eksperimen final `reports/dl/head3_full_finetune/` |
| `ood_raw.joblib` | `uv run python -m ml.scripts.export_ood` |

```bash
uv run --group dl streamlit run demo/app.py
```

### Deploy ke Streamlit Community Cloud

Di [share.streamlit.io](https://share.streamlit.io), pilih **Create app**, lalu isi repo ini, branch, dan main file `demo/app.py`. Di **Advanced settings**, pilih **Python 3.12**. Dependensi dibaca dari `demo/requirements.txt` (torch versi CPU), bukan dari `uv.lock`.

Demo memakai urutan kelas dari `core/config.py` dan pipeline PCD yang sama dengan training.
