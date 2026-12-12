# Rata.In — AI Road Damage Detection (End-to-End Pipeline & API)

Repositori publik berisi alur *end-to-end* AI proyek **Rata.In** (*Road Damage Detection* — 12 kelas komposit skema `RatainData` berbasis **YOLO11s**), mencakup *notebook* pengolahan data dan pelatihan model, bobot model produksi (ONNX & TFLite), layanan REST API FastAPI, antarmuka Web Tester HTML5 `<canvas>`, serta modul *handover* Flutter.

## Peta Artefak AI & Tautan Pengumpulan

| Tahap | Deskripsi & Kode | Lokasi / Tautan |
| :--- | :--- | :--- |
| **1. Data Engineering** | Akuisisi Roboflow, EDA, *cleaning*, metrik PSG & *upsampling* | `notebooks/RatainData.ipynb` |
| **1b. Dataset Mentah** | `Road-Damage-ReadyToTrain.zip` (12 Kelas, `640x640`) | [Unduh di Google Drive (Public Viewer)](https://drive.google.com/drive/folders/1OrpaH3M_qBIG1v64h-HniU2qZciaeQ3S?usp=sharing) |
| **2. Model Training** | Komparasi 4 varian YOLO (50 *epoch*), evaluasi `mAP` & ekspor | `notebooks/RatainModel.ipynb` |
| **2b. Bobot Model** | Produksi: `.onnx` (38.18 MB) & `.tflite` \| Mentah: `.pt` & log | `models/` (di repo ini) & [Google Drive](https://drive.google.com/drive/folders/1OrpaH3M_qBIG1v64h-HniU2qZciaeQ3S?usp=sharing) |
| **3. MLOps & Backend** | FastAPI + ONNX Runtime CPU (<200 MB RAM), `pytest`, Flutter | `app.py`, `src/`, `tests/`, `flutter_handover/`, `render.yaml` |
| **3b. Live Production** | Web Tester & Dokumentasi API Interaktif (Render) | [Web Demo](https://rataindeploy.onrender.com/) \| [Swagger `/docs`](https://rataindeploy.onrender.com/docs) \| [Health `/health`](https://rataindeploy.onrender.com/health) |

## Ringkasan Performa Model & Layanan
- **Model Terpilih:** YOLO11s (`conf=0.35`, `iou=0.45`, `agnostic_nms=true`).
- **Evaluasi:** Validation `mAP@50 = 0.575` (`mAP@50-95 = 0.271`), Unseen Test `mAP@50 = 0.530`, kelas kritis `Pothole_Berat` `mAP@50 = 0.7506`.
- **Performa Backend (CPU):** RAM < 200 MB (ONNX Runtime murni tanpa PyTorch), latensi lokal `P50 = 113.35 ms`, `P95 = 120.07 ms`.

## Menjalankan Secara Lokal
```bash
uv sync
uv run python app.py
# Jalankan pengujian kontrak API & benchmark:
uv run pytest
```

## Tim Pengembang AI (Rata.In — Kotanesia)
* **Zakki Zakwan Adysti ([@zakkizakwan](https://github.com/zakkizakwan))** — *Data Engineer* (Akuisisi dataset Roboflow, pembersihan data, rekayasa fitur metrik PSG 12 kelas, & *upsampling* pada `RatainData.ipynb`)
* **Fahrunnisa ([@Fahrunnisa27](https://github.com/Fahrunnisa27))** — *Machine Learning Engineer* (Pelatihan komparatif 4 arsitektur YOLO, evaluasi metrik per-kelas, & ekspor ONNX pada `RatainModel.ipynb`)
* **Nicholas Gendy Putra Mahardika ([@NicGendy](https://github.com/NicGendy))** — *MLOps Engineer* (Sanitasi pipeline, optimasi inferensi CPU ONNX Runtime, REST API FastAPI, *deployment* Render, & *handover* kontrak TFLite Flutter)
* **Khairunisa Nada ([@khairunisanada11](https://github.com/khairunisanada11))** — *Design Researcher & Scrum Master* (Riset kebutuhan pengguna, perancangan alur UX/UI deteksi kerusakan jalan, & koordinasi sprint tim)
