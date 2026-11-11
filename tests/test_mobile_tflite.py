from pathlib import Path
import subprocess

TFLITE_MODEL_PATH = Path("models/RataIn_yolo11s_fp16.tflite")
FLUTTER_SERVICE_PATH = Path("flutter_handover/lib/services/ratain_tflite_service.dart")
FLUTTER_REPO_PATH = Path("flutter_handover/lib/services/ratain_hybrid_repository.dart")


def test_5_tflite_artifact_and_flatbuffer_header() -> None:
    """Memastikan file model TFLite tersedia, tidak korup, dan memiliki magic header TFL3."""
    assert TFLITE_MODEL_PATH.is_file(), f"Model TFLite belum ada di {TFLITE_MODEL_PATH}"
    size_mb = TFLITE_MODEL_PATH.stat().st_size / (1024 * 1024)
    assert size_mb > 5.0, f"Ukuran file TFLite terlalu kecil ({size_mb:.2f} MB), kemungkinan korup."

    with TFLITE_MODEL_PATH.open("rb") as f:
        header = f.read(8)
    assert b"TFL3" in header, f"Header FlatBuffer TFLite tidak valid: {header}"
    print(f"\n[TFLITE ARTIFACT OK] Ukuran: {size_mb:.2f} MB | Header: TFL3 Valid")


def test_6_flutter_handover_files_integrity() -> None:
    """Memastikan berkas kode Dart untuk tim Flutter tersedia dan bebas dari bug tag terpotong."""
    assert FLUTTER_SERVICE_PATH.is_file(), "ratain_tflite_service.dart belum dibuat"
    assert FLUTTER_REPO_PATH.is_file(), "ratain_hybrid_repository.dart belum dibuat"

    repo_code = FLUTTER_REPO_PATH.read_text(encoding="utf-8")
    assert "Future>" in repo_code, "Tipe generik Future rusak/terpotong!"
    assert "Lateral_Cracking_Ringan" in FLUTTER_SERVICE_PATH.read_text(encoding="utf-8"), (
        "Urutan kelas di Dart belum sesuai skema RDDES_v4!"
    )
