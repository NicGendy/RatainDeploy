from pathlib import Path
from typing import Dict, Any
import sys
import os
import time
import httpx

# ==============================================================================
# PERBAIKAN IMPORT PATH (Solusi Otomatis untuk Masalah 'No module named src')
# Memasukkan direktori root proyek secara dinamis ke dalam sys.path Python
# ==============================================================================
CURRENT_FILE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = CURRENT_FILE_DIR.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# Sekarang src bisa di-import dengan aman walau dijalankan langsung tanpa flag -m
from src.schemas import COMPOSITE_CLASSES

# Ganti dengan URL Render Anda yang sudah berstatus Live
DEFAULT_CLOUD_URL: str = "https://rataindeploy.onrender.com/"
TEST_IMAGES_DIR: Path = Path("/mnt/c/Users/Lenovo/Code/RatainYOLO/Road-Damage-ReadyToTrain/test/images")
REQUEST_TIMEOUT_SEC: float = 30.0
MAX_SAMPLES_TO_TEST: int = 3


def verify_cloud_health(client: httpx.Client, base_url: str) -> None:
    """Memastikan server cloud aktif dan memuat 12 kelas RDDES_v4 dengan benar."""
    res = client.get(f"{base_url}/health")
    assert res.status_code == 200, f"Health check gagal dengan HTTP {res.status_code}"
    payload: Dict[str, Any] = res.json()
    assert payload.get("status") == "healthy", f"Status model tidak sehat: {payload}"
    assert payload.get("num_classes") == 12, "Jumlah kelas tidak sesuai kontrak (12)"
    assert payload.get("classes") == COMPOSITE_CLASSES, "Urutan nama kelas tidak sesuai RDDES_v4"
    print(f"[CLOUD HEALTH OK] Status: {payload['status']} | Kelas: {payload['num_classes']}")


def verify_cloud_inference(client: httpx.Client, base_url: str, img_path: Path) -> Dict[str, Any]:
    """Mengunggah gambar uji asli ke cloud dan memvalidasi kontrak respons JSON."""
    assert img_path.is_file(), f"Berkas gambar tidak ditemukan: {img_path}"

    t0 = time.perf_counter()
    with img_path.open("rb") as f:
        files = {"file": (img_path.name, f, "image/jpeg")}
        res = client.post(f"{base_url}/v1/detect?conf=0.35&iou=0.50", files=files)
    roundtrip_ms = round((time.perf_counter() - t0) * 1000.0, 2)

    assert res.status_code == 200, f"Inferensi gagal (HTTP {res.status_code}): {res.text}"
    data: Dict[str, Any] = res.json()

    assert data.get("status") == "success"
    assert "summary" in data and "detections" in data
    infer_ms = data["inference_time_ms"]
    total_defects = data["summary"]["total_defects"]
    urgency = data["summary"]["urgency_status"]

    print(
        f"[SAMPLE OK] {img_path.name} -> Deteksi: {total_defects} objek | "
        f"Inferensi CPU Cloud: {infer_ms} ms | Total HTTP Roundtrip: {roundtrip_ms} ms | "
        f"Status: {urgency}"
    )
    return data

def main() -> None:
    # Mengambil argumen terminal jika ada, jika tidak gunakan DEFAULT_CLOUD_URL
    raw_url = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_CLOUD_URL
    # Pastikan bagian akhir URL bersih dari karakter '/' sebelum digabungkan dengan endpoint
    cloud_url = raw_url.rstrip("/") 
    
    sample_files = sorted(list(TEST_IMAGES_DIR.glob("*.jpg")))[:MAX_SAMPLES_TO_TEST]
    assert len(sample_files) > 0, f"Tidak ditemukan gambar .jpg di {TEST_IMAGES_DIR}"

    print(f"Menguji endpoint produksi: {cloud_url}")
    with httpx.Client(timeout=REQUEST_TIMEOUT_SEC) as client:
        verify_cloud_health(client, cloud_url)
        for img_path in sample_files:
            verify_cloud_inference(client, cloud_url, img_path)

# def main() -> None:
#     cloud_url = sys.argv[1].rstrip("/") if len(sys.argv) > 1 else DEFAULT_CLOUD_URL
#     sample_files = sorted(list(TEST_IMAGES_DIR.glob("*.jpg")))[:MAX_SAMPLES_TO_TEST]
#     assert len(sample_files) > 0, f"Tidak ditemukan gambar .jpg di {TEST_IMAGES_DIR}"

#     print(f"Menguji endpoint produksi: {cloud_url}")
#     with httpx.Client(timeout=REQUEST_TIMEOUT_SEC) as client:
#         verify_cloud_health(client, cloud_url)
#         for img_path in sample_files:
#             verify_cloud_inference(client, cloud_url, img_path)


if __name__ == "__main__":
    main()

# from pathlib import Path
# from typing import Dict, Any
# import sys
# import time
# import httpx
# from src.schemas import COMPOSITE_CLASSES

# # Ganti dengan URL Render Anda yang sudah berstatus Live
# DEFAULT_CLOUD_URL: str = "https://rataindeploy.onrender.com/"
# TEST_IMAGES_DIR: Path = Path("/mnt/c/Users/Lenovo/Code/RatainYOLO/Road-Damage-ReadyToTrain/test/images")
# REQUEST_TIMEOUT_SEC: float = 30.0
# MAX_SAMPLES_TO_TEST: int = 3


# def verify_cloud_health(client: httpx.Client, base_url: str) -> None:
#     """Memastikan server cloud aktif dan memuat 12 kelas RDDES_v4 dengan benar."""
#     res = client.get(f"{base_url}/health")
#     assert res.status_code == 200, f"Health check gagal dengan HTTP {res.status_code}"
#     payload: Dict[str, Any] = res.json()
#     assert payload.get("status") == "healthy", f"Status model tidak sehat: {payload}"
#     assert payload.get("num_classes") == 12, "Jumlah kelas tidak sesuai kontrak (12)"
#     assert payload.get("classes") == COMPOSITE_CLASSES, "Urutan nama kelas tidak sesuai RDDES_v4"
#     print(f"[CLOUD HEALTH OK] Status: {payload['status']} | Kelas: {payload['num_classes']}")


# def verify_cloud_inference(client: httpx.Client, base_url: str, img_path: Path) -> Dict[str, Any]:
#     """Mengunggah gambar uji asli ke cloud dan memvalidasi kontrak respons JSON."""
#     assert img_path.is_file(), f"Berkas gambar tidak ditemukan: {img_path}"

#     t0 = time.perf_counter()
#     with img_path.open("rb") as f:
#         files = {"file": (img_path.name, f, "image/jpeg")}
#         res = client.post(f"{base_url}/v1/detect?conf=0.35&iou=0.50", files=files)
#     roundtrip_ms = round((time.perf_counter() - t0) * 1000.0, 2)

#     assert res.status_code == 200, f"Inferensi gagal (HTTP {res.status_code}): {res.text}"
#     data: Dict[str, Any] = res.json()

#     assert data.get("status") == "success"
#     assert "summary" in data and "detections" in data
#     infer_ms = data["inference_time_ms"]
#     total_defects = data["summary"]["total_defects"]
#     urgency = data["summary"]["urgency_status"]

#     print(
#         f"[SAMPLE OK] {img_path.name} -> Deteksi: {total_defects} objek | "
#         f"Inferensi CPU Cloud: {infer_ms} ms | Total HTTP Roundtrip: {roundtrip_ms} ms | "
#         f"Status: {urgency}"
#     )
#     return data


# def main() -> None:
#     cloud_url = sys.argv[1].rstrip("/") if len(sys.argv) > 1 else DEFAULT_CLOUD_URL
#     sample_files = sorted(list(TEST_IMAGES_DIR.glob("*.jpg")))[:MAX_SAMPLES_TO_TEST]
#     assert len(sample_files) > 0, f"Tidak ditemukan gambar .jpg di {TEST_IMAGES_DIR}"

#     print(f"Menguji endpoint produksi: {cloud_url}")
#     with httpx.Client(timeout=REQUEST_TIMEOUT_SEC) as client:
#         verify_cloud_health(client, cloud_url)
#         for img_path in sample_files:
#             verify_cloud_inference(client, cloud_url, img_path)


# if __name__ == "__main__":
#     main()