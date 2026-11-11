import io
import time
import cv2
import numpy as np
from fastapi.testclient import TestClient
from app import app, engine
from src.schemas import COMPOSITE_CLASSES

client = TestClient(app)


def create_synthetic_road_image(width: int = 1280, height: int = 720) -> bytes:
    img = np.full((height, width, 3), 120, dtype=np.uint8)
    cv2.circle(img, (width // 2, height // 2), 90, (20, 20, 20), -1)
    ok, encoded = cv2.imencode(".jpg", img)
    assert ok, "Gagal mengenkode gambar JPEG"
    return encoded.tobytes()


def test_1_health_endpoint_contract() -> None:
    res = client.get("/health")
    assert res.status_code == 200
    data = res.json()
    assert data["status"] == "healthy"
    assert data["num_classes"] == 12
    assert data["classes"] == COMPOSITE_CLASSES


def test_2_valid_image_detection_and_bbox_clamping() -> None:
    img_bytes = create_synthetic_road_image(1280, 720)
    files = {"file": ("road.jpg", io.BytesIO(img_bytes), "image/jpeg")}
    res = client.post("/v1/detect?conf=0.35&iou=0.50", files=files)
    assert res.status_code == 200

    payload = res.json()
    assert payload["status"] == "success"
    assert payload["image_resolution"] == {"width": 1280, "height": 720}
    assert isinstance(payload["inference_time_ms"], float)

    for det in payload["detections"]:
        assert 0 <= det["class_id"] <= 11
        assert 0.35 <= det["confidence"] <= 1.0
        bbox = det["bbox"]
        assert 0.0 <= bbox["x1"] <= 1280.0
        assert 0.0 <= bbox["x2"] <= 1280.0
        assert 0.0 <= bbox["y1"] <= 720.0
        assert 0.0 <= bbox["y2"] <= 720.0


def test_3_corrupted_frame_rejection() -> None:
    files = {"file": ("broken.jpg", io.BytesIO(b"corrupted_binary_stream"), "image/jpeg")}
    res = client.post("/v1/detect", files=files)
    assert res.status_code == 400


def test_4_latency_percentile_p95_benchmark() -> None:
    assert engine is not None, "Engine ONNX belum terinisialisasi"
    dummy_img = np.random.randint(0, 255, (640, 640, 3), dtype=np.uint8)
    latencies = []
    for _ in range(25):
        t0 = time.perf_counter()
        engine.predict(dummy_img, conf_thresh=0.35, iou_thresh=0.50)
        latencies.append((time.perf_counter() - t0) * 1000.0)

    p50 = float(np.percentile(latencies, 50))
    p95 = float(np.percentile(latencies, 95))
    print(f"\n[LATENCY BENCHMARK] P50: {p50:.2f} ms | P95: {p95:.2f} ms")
    assert p95 < 500.0, f"Latensi P95 terlalu tinggi: {p95:.2f} ms"