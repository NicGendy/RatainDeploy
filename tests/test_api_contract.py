import io
import cv2
import numpy as np
from fastapi.testclient import TestClient
from app import app
from src.schemas import COMPOSITE_CLASSES

client = TestClient(app)


def _generate_test_jpeg(width: int = 800, height: int = 600) -> bytes:
    img = np.full((height, width, 3), 130, dtype=np.uint8)
    cv2.rectangle(img, (250, 200), (450, 380), (25, 25, 25), -1)
    ok, buf = cv2.imencode(".jpg", img)
    assert ok, "Gagal membuat JPEG sintetis"
    return buf.tobytes()


def test_health_contract() -> None:
    res = client.get("/health")
    assert res.status_code == 200
    body = res.json()
    assert body["status"] == "healthy"
    assert body["num_classes"] == 12
    assert body["classes"] == COMPOSITE_CLASSES


def test_detect_io_contract_and_clamping() -> None:
    jpeg_bytes = _generate_test_jpeg(1024, 768)
    files = {"file": ("test_road.jpg", io.BytesIO(jpeg_bytes), "image/jpeg")}
    res = client.post("/v1/detect?conf=0.35&iou=0.50", files=files)
    assert res.status_code == 200

    data = res.json()
    assert data["status"] == "success"
    assert data["image_resolution"] == {"width": 1024, "height": 768}
    assert data["inference_time_ms"] > 0.0
    assert "priority_score" in data["summary"]

    for item in data["detections"]:
        assert 0 <= item["class_id"] <= 11
        assert 0.35 <= item["confidence"] <= 1.0
        assert 0.0 <= item["bbox"]["x1"] <= 1024.0
        assert 0.0 <= item["bbox"]["x2"] <= 1024.0
        assert 0.0 <= item["bbox"]["y1"] <= 768.0
        assert 0.0 <= item["bbox"]["y2"] <= 768.0


def test_corrupted_image_handling() -> None:
    files = {"file": ("corrupt.jpg", io.BytesIO(b"invalid_image_bytes"), "image/jpeg")}
    res = client.post("/v1/detect", files=files)
    assert res.status_code == 400