from pathlib import Path
from typing import Any, Dict
import os
import cv2
import numpy as np
import uvicorn
from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse
from src.engine import IMG_SIZE, RataInONNXEngine
from src.schemas import COMPOSITE_CLASSES, DetectionResponse

MODEL_PATH = Path("models/RataIn_yolo11s_best.onnx")
MAX_UPLOAD_BYTES = 10 * 1024 * 1024  # 10 MB

engine = RataInONNXEngine(MODEL_PATH, max_threads=2) if MODEL_PATH.is_file() else None

app = FastAPI(
    title="Rata.In Road Damage Detection API",
    description="API Deteksi Kerusakan Jalan 12 Kelas Berbasis YOLO11s (ONNX Runtime)",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/", response_class=HTMLResponse, tags=["Web UI"])
async def web_dashboard() -> str:
    """Antarmuka web ringan (0 MB RAM overhead) untuk menguji unggah gambar ke /v1/detect."""
    return """
    <!DOCTYPE html>
    <html lang="id">
    <head>
        <meta charset="UTF-8">
        <title>Rata.In - Road Damage API Tester</title>
        <style>
            body { font-family: system-ui, sans-serif; max-width: 820px; margin: 2rem auto; padding: 0 1rem; background: #f8fafc; color: #0f172a; }
            .card { background: white; padding: 1.5rem; border-radius: 10px; box-shadow: 0 2px 8px rgba(0,0,0,0.08); margin-bottom: 1.5rem; }
            button { background: #2563eb; color: white; border: none; padding: 0.6rem 1.2rem; border-radius: 6px; cursor: pointer; font-weight: 600; }
            pre { background: #1e293b; color: #e2e8f0; padding: 1rem; border-radius: 8px; overflow-x: auto; font-size: 0.85rem; }
        </style>
    </head>
    <body>
        <div class="card">
            <h2>🛣️ Rata.In — Road Damage Detection API</h2>
            <p>Swagger Docs: <a href="/docs">/docs</a> | Health Check: <a href="/health">/health</a></p>
            <input type="file" id="fileInput" accept="image/*">
            <button onclick="uploadImage()">Analisis Gambar</button>
        </div>
        <div class="card">
            <h3>Respons Kontrak JSON (<code>POST /v1/detect</code>):</h3>
            <pre id="jsonOutput">Silakan pilih gambar jalan dan klik Analisis Gambar...</pre>
        </div>
        <script>
            async function uploadImage() {
                const input = document.getElementById('fileInput');
                const out = document.getElementById('jsonOutput');
                if (!input.files.length) { alert('Pilih berkas gambar terlebih dahulu!'); return; }
                const formData = new FormData();
                formData.append('file', input.files[0]);
                out.textContent = 'Memproses inferensi ONNX...';
                try {
                    const res = await fetch('/v1/detect?conf=0.35&iou=0.50', { method: 'POST', body: formData });
                    const data = await res.json();
                    out.textContent = JSON.stringify(data, null, 2);
                } catch (err) {
                    out.textContent = 'Error: ' + err;
                }
            }
        </script>
    </body>
    </html>
    """


@app.get("/health", tags=["System"])
async def health_check() -> Dict[str, Any]:
    return {
        "status": "healthy" if engine is not None else "model_missing",
        "model_loaded": engine is not None,
        "input_resolution": f"{IMG_SIZE}x{IMG_SIZE}",
        "num_classes": len(COMPOSITE_CLASSES),
        "classes": COMPOSITE_CLASSES,
    }


@app.post("/v1/detect", response_model=DetectionResponse, tags=["Inference"])
async def detect_road_damage(
    file: UploadFile = File(..., description="Citra jalan (JPG/PNG/WEBP)"),
    conf: float = Query(0.35, ge=0.10, le=0.95, description="Ambang confidence (F1 peak = 0.35)"),
    iou: float = Query(0.50, ge=0.10, le=0.90, description="Ambang IoU Class-Agnostic NMS"),
) -> DetectionResponse:
    if engine is None:
        raise HTTPException(status_code=503, detail="Model ONNX tidak ditemukan di server.")

    raw_bytes = await file.read()
    if len(raw_bytes) == 0 or len(raw_bytes) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=400, detail="Ukuran berkas kosong atau melebihi batas 10 MB.")

    np_arr = np.frombuffer(raw_bytes, np.uint8)
    img_bgr = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
    if img_bgr is None:
        raise HTTPException(status_code=400, detail="Berkas gambar rusak (corrupted) atau format tidak valid.")

    orig_h, orig_w = img_bgr.shape[:2]
    detections, summary, infer_ms = engine.predict(img_bgr, conf_thresh=conf, iou_thresh=iou)

    return DetectionResponse(
        image_resolution={"width": orig_w, "height": orig_h},
        inference_time_ms=infer_ms,
        summary=summary,
        detections=detections,
    )


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 7860))
    uvicorn.run(app, host="0.0.0.0", port=port)