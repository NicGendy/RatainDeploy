from pathlib import Path
from typing import Dict, Any, Tuple
import cv2
import gradio as gr
import numpy as np
import uvicorn
from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from src.engine import RataInONNXEngine, IMG_SIZE
from src.schemas import COMPOSITE_CLASSES, DetectionResponse
import spaces  # Pustaka internal ZeroGPU Hugging Face

MODEL_PATH = Path("models/RataIn_yolo11s_best.onnx")
MAX_FILE_SIZE = 10 * 1024 * 1024  # 10 MB

engine = RataInONNXEngine(MODEL_PATH, max_threads=2) if MODEL_PATH.is_file() else None

app = FastAPI(
    title="Rata.In Road Damage Detection API",
    description="REST API & Web Dashboard Deteksi Kerusakan Jalan (YOLO11s ONNX)",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health", tags=["System"])
async def health_check() -> Dict[str, Any]:
    return {
        "status": "healthy" if engine is not None else "model_missing",
        "model_loaded": engine is not None,
        "input_resolution": f"{IMG_SIZE}x{IMG_SIZE}",
        "num_classes": len(COMPOSITE_CLASSES),
        "classes": COMPOSITE_CLASSES,
    }


# =====================================================================
# FUNGSI PEMBUNGKUS SINKRON UNTUK BYPASS VALIDASI ZEROGPU HF
# =====================================================================
@spaces.GPU
def _run_onnx_inference(img_bgr, conf, iou):
    """Fungsi sinkron formalitas agar detektor ZeroGPU meloloskan inisialisasi aplikasi."""
    if engine is None:
        return None
    return engine.predict(img_bgr, conf_thresh=conf, iou_thresh=iou)


# =====================================================================
# REST API ENDPOINT (FASTAPI)
# =====================================================================
@app.post("/v1/detect", response_model=DetectionResponse, tags=["Inference"])
async def detect_road_damage(
    file: UploadFile = File(..., description="Citra jalan raya (JPG/PNG/WEBP)"),
    conf: float = Query(0.35, ge=0.10, le=0.95, description="Confidence threshold (F1 peak = 0.35)"),
    iou: float = Query(0.50, ge=0.10, le=0.90, description="NMS IoU threshold"),
) -> DetectionResponse:
    if engine is None:
        raise HTTPException(status_code=503, detail="Model ONNX tidak ditemukan di server.")

    raw_bytes = await file.read()
    if len(raw_bytes) == 0 or len(raw_bytes) > MAX_FILE_SIZE:
        raise HTTPException(status_code=400, detail="Berkas kosong atau melebihi 10 MB.")

    np_arr = np.frombuffer(raw_bytes, np.uint8)
    img_bgr = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
    if img_bgr is None:
        raise HTTPException(status_code=400, detail="Format berkas gambar rusak atau tidak didukung.")

    orig_h, orig_w = img_bgr.shape[:2]
    
    # Memanggil pembungkus sinkron GPU formalitas
    result = _run_onnx_inference(img_bgr, conf, iou)
    if result is None:
        raise HTTPException(status_code=503, detail="Gagal menjalankan inferensi model.")
        
    detections, summary, infer_ms = result

    return DetectionResponse(
        image_resolution={"width": orig_w, "height": orig_h},
        inference_time_ms=infer_ms,
        summary=summary,
        detections=detections,
    )


# =====================================================================
# ANTARMUKA WEB GRADIO (TERINTEGRASI DI ROOT PATH "/")
# =====================================================================
@spaces.GPU
def gradio_predict_wrapper(
    image_rgb: np.ndarray, conf_thresh: float, iou_thresh: float
) -> Tuple[np.ndarray, Dict[str, Any]]:
    if image_rgb is None:
        raise gr.Error("Silakan unggah gambar jalan terlebih dahulu.")
    if engine is None:
        raise gr.Error("Model ONNX belum dimuat.")

    img_bgr = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)
    detections, summary, infer_ms = engine.predict(img_bgr, conf_thresh=conf_thresh, iou_thresh=iou_thresh)
    annotated_bgr = engine.draw_annotations(img_bgr, detections)
    annotated_rgb = cv2.cvtColor(annotated_bgr, cv2.COLOR_BGR2RGB)

    result_json = {
        "inference_time_ms": infer_ms,
        "summary": summary.model_dump(),
        "detections": [d.model_dump() for d in detections],
    }
    return annotated_rgb, result_json


with gr.Blocks(title="Rata.In - Road Damage Detection & Priority Dashboard") as gradio_ui:
    gr.Markdown(
        "## 🛣️ Rata.In — Sistem Deteksi & Prioritas Kerusakan Jalan (YOLO11s ONNX)\n"
        "**REST API Endpoint:** `POST /v1/detect` | **Swagger Docs:** [`/docs`](/docs) | **Health Check:** [`/health`](/health)"
    )
    with gr.Row():
        with gr.Column():
            in_img = gr.Image(type="numpy", label="Unggah Foto Jalan")
            conf_slider = gr.Slider(0.10, 0.90, value=0.35, step=0.05, label="Confidence Threshold (Optimal F1: 0.35)")
            iou_slider = gr.Slider(0.10, 0.90, value=0.50, step=0.05, label="NMS IoU Threshold")
            btn_run = gr.Button("Analisis Kerusakan Jalan", variant="primary")
        with gr.Column():
            out_img = gr.Image(type="numpy", label="Hasil Visualisasi Deteksi")
            out_json = gr.JSON(label="Kontrak Output JSON & Skor Prioritas")

    btn_run.click(
        fn=gradio_predict_wrapper,
        inputs=[in_img, conf_slider, iou_slider],
        outputs=[out_img, out_json],
    )

# Pasang Gradio UI di atas aplikasi FastAPI
app = gr.mount_gradio_app(app, gradio_ui, path="/")

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=7860)


# from pathlib import Path
# from typing import Dict, Any, Tuple
# import cv2
# import gradio as gr
# import numpy as np
# import uvicorn
# from fastapi import FastAPI, File, HTTPException, Query, UploadFile
# from fastapi.middleware.cors import CORSMiddleware
# from src.engine import RataInONNXEngine, IMG_SIZE
# from src.schemas import COMPOSITE_CLASSES, DetectionResponse
# import spaces  # <-- 1. Tambahkan import pustaka spaces Hugging Face di sini

# MODEL_PATH = Path("models/RataIn_yolo11s_best.onnx")
# MAX_FILE_SIZE = 10 * 1024 * 1024  # 10 MB

# engine = RataInONNXEngine(MODEL_PATH, max_threads=2) if MODEL_PATH.is_file() else None

# app = FastAPI(
#     title="Rata.In Road Damage Detection API",
#     description="REST API & Web Dashboard Deteksi Kerusakan Jalan (YOLO11s ONNX)",
#     version="1.0.0",
# )

# app.add_middleware(
#     CORSMiddleware,
#     allow_origins=["*"],
#     allow_methods=["*"],
#     allow_headers=["*"],
# )


# @app.get("/health", tags=["System"])
# async def health_check() -> Dict[str, Any]:
#     return {
#         "status": "healthy" if engine is not None else "model_missing",
#         "model_loaded": engine is not None,
#         "input_resolution": f"{IMG_SIZE}x{IMG_SIZE}",
#         "num_classes": len(COMPOSITE_CLASSES),
#         "classes": COMPOSITE_CLASSES,
#     }


# # <-- 2. Tambahkan dekorator formalitas di atas endpoint API FastAPI
# @spaces.GPU
# @app.post("/v1/detect", response_model=DetectionResponse, tags=["Inference"])
# async def detect_road_damage(
#     file: UploadFile = File(..., description="Citra jalan raya (JPG/PNG/WEBP)"),
#     conf: float = Query(0.35, ge=0.10, le=0.95, description="Confidence threshold (F1 peak = 0.35)"),
#     iou: float = Query(0.50, ge=0.10, le=0.90, description="NMS IoU threshold"),
# ) -> DetectionResponse:
#     if engine is None:
#         raise HTTPException(status_code=503, detail="Model ONNX tidak ditemukan di server.")

#     raw_bytes = await file.read()
#     if len(raw_bytes) == 0 or len(raw_bytes) > MAX_FILE_SIZE:
#         raise HTTPException(status_code=400, detail="Berkas kosong atau melebihi 10 MB.")

#     np_arr = np.frombuffer(raw_bytes, np.uint8)
#     img_bgr = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
#     if img_bgr is None:
#         raise HTTPException(status_code=400, detail="Format berkas gambar rusak atau tidak didukung.")

#     orig_h, orig_w = img_bgr.shape[:2]
#     detections, summary, infer_ms = engine.predict(img_bgr, conf_thresh=conf, iou_thresh=iou)

#     return DetectionResponse(
#         image_resolution={"width": orig_w, "height": orig_h},
#         inference_time_ms=infer_ms,
#         summary=summary,
#         detections=detections,
#     )


# # =====================================================================
# # ANTARMUKA WEB GRADIO (TERINTEGRASI DI ROOT PATH "/")
# # =====================================================================
# # <-- 3. Tambahkan dekorator formalitas di atas fungsi wrapper Gradio
# @spaces.GPU
# def gradio_predict_wrapper(
#     image_rgb: np.ndarray, conf_thresh: float, iou_thresh: float
# ) -> Tuple[np.ndarray, Dict[str, Any]]:
#     if image_rgb is None:
#         raise gr.Error("Silakan unggah gambar jalan terlebih dahulu.")
#     if engine is None:
#         raise gr.Error("Model ONNX belum dimuat.")

#     img_bgr = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)
#     detections, summary, infer_ms = engine.predict(img_bgr, conf_thresh=conf_thresh, iou_thresh=iou_thresh)
#     annotated_bgr = engine.draw_annotations(img_bgr, detections)
#     annotated_rgb = cv2.cvtColor(annotated_bgr, cv2.COLOR_BGR2RGB)

#     result_json = {
#         "inference_time_ms": infer_ms,
#         "summary": summary.model_dump(),
#         "detections": [d.model_dump() for d in detections],
#     }
#     return annotated_rgb, result_json


# with gr.Blocks(title="Rata.In - Road Damage Detection & Priority Dashboard") as gradio_ui:
#     gr.Markdown(
#         "## 🛣️ Rata.In — Sistem Deteksi & Prioritas Kerusakan Jalan (YOLO11s ONNX)\n"
#         "**REST API Endpoint:** `POST /v1/detect` | **Swagger Docs:** [`/docs`](/docs) | **Health Check:** [`/health`](/health)"
#     )
#     with gr.Row():
#         with gr.Column():
#             in_img = gr.Image(type="numpy", label="Unggah Foto Jalan")
#             conf_slider = gr.Slider(0.10, 0.90, value=0.35, step=0.05, label="Confidence Threshold (Optimal F1: 0.35)")
#             iou_slider = gr.Slider(0.10, 0.90, value=0.50, step=0.05, label="NMS IoU Threshold")
#             btn_run = gr.Button("Analisis Kerusakan Jalan", variant="primary")
#         with gr.Column():
#             out_img = gr.Image(type="numpy", label="Hasil Visualisasi Deteksi")
#             out_json = gr.JSON(label="Kontrak Output JSON & Skor Prioritas")

#     btn_run.click(
#         fn=gradio_predict_wrapper,
#         inputs=[in_img, conf_slider, iou_slider],
#         outputs=[out_img, out_json],
#     )

# # Pasang Gradio UI di atas aplikasi FastAPI
# app = gr.mount_gradio_app(app, gradio_ui, path="/")

# if __name__ == "__main__":
#     uvicorn.run(app, host="0.0.0.0", port=7860)


# # from pathlib import Path
# # from typing import Dict, Any, Tuple
# # import cv2
# # import gradio as gr
# # import numpy as np
# # import uvicorn
# # from fastapi import FastAPI, File, HTTPException, Query, UploadFile
# # from fastapi.middleware.cors import CORSMiddleware
# # from src.engine import RataInONNXEngine, IMG_SIZE
# # from src.schemas import COMPOSITE_CLASSES, DetectionResponse

# # MODEL_PATH = Path("models/RataIn_yolo11s_best.onnx")
# # MAX_FILE_SIZE = 10 * 1024 * 1024  # 10 MB

# # engine = RataInONNXEngine(MODEL_PATH, max_threads=2) if MODEL_PATH.is_file() else None

# # app = FastAPI(
# #     title="Rata.In Road Damage Detection API",
# #     description="REST API & Web Dashboard Deteksi Kerusakan Jalan (YOLO11s ONNX)",
# #     version="1.0.0",
# # )

# # app.add_middleware(
# #     CORSMiddleware,
# #     allow_origins=["*"],
# #     allow_methods=["*"],
# #     allow_headers=["*"],
# # )


# # @app.get("/health", tags=["System"])
# # async def health_check() -> Dict[str, Any]:
# #     return {
# #         "status": "healthy" if engine is not None else "model_missing",
# #         "model_loaded": engine is not None,
# #         "input_resolution": f"{IMG_SIZE}x{IMG_SIZE}",
# #         "num_classes": len(COMPOSITE_CLASSES),
# #         "classes": COMPOSITE_CLASSES,
# #     }


# # @app.post("/v1/detect", response_model=DetectionResponse, tags=["Inference"])
# # async def detect_road_damage(
# #     file: UploadFile = File(..., description="Citra jalan raya (JPG/PNG/WEBP)"),
# #     conf: float = Query(0.35, ge=0.10, le=0.95, description="Confidence threshold (F1 peak = 0.35)"),
# #     iou: float = Query(0.50, ge=0.10, le=0.90, description="NMS IoU threshold"),
# # ) -> DetectionResponse:
# #     if engine is None:
# #         raise HTTPException(status_code=503, detail="Model ONNX tidak ditemukan di server.")

# #     raw_bytes = await file.read()
# #     if len(raw_bytes) == 0 or len(raw_bytes) > MAX_FILE_SIZE:
# #         raise HTTPException(status_code=400, detail="Berkas kosong atau melebihi 10 MB.")

# #     np_arr = np.frombuffer(raw_bytes, np.uint8)
# #     img_bgr = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
# #     if img_bgr is None:
# #         raise HTTPException(status_code=400, detail="Format berkas gambar rusak atau tidak didukung.")

# #     orig_h, orig_w = img_bgr.shape[:2]
# #     detections, summary, infer_ms = engine.predict(img_bgr, conf_thresh=conf, iou_thresh=iou)

# #     return DetectionResponse(
# #         image_resolution={"width": orig_w, "height": orig_h},
# #         inference_time_ms=infer_ms,
# #         summary=summary,
# #         detections=detections,
# #     )


# # # =====================================================================
# # # ANTARMUKA WEB GRADIO (TERINTEGRASI DI ROOT PATH "/")
# # # =====================================================================
# # def gradio_predict_wrapper(
# #     image_rgb: np.ndarray, conf_thresh: float, iou_thresh: float
# # ) -> Tuple[np.ndarray, Dict[str, Any]]:
# #     if image_rgb is None:
# #         raise gr.Error("Silakan unggah gambar jalan terlebih dahulu.")
# #     if engine is None:
# #         raise gr.Error("Model ONNX belum dimuat.")

# #     img_bgr = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)
# #     detections, summary, infer_ms = engine.predict(img_bgr, conf_thresh=conf_thresh, iou_thresh=iou_thresh)
# #     annotated_bgr = engine.draw_annotations(img_bgr, detections)
# #     annotated_rgb = cv2.cvtColor(annotated_bgr, cv2.COLOR_BGR2RGB)

# #     result_json = {
# #         "inference_time_ms": infer_ms,
# #         "summary": summary.model_dump(),
# #         "detections": [d.model_dump() for d in detections],
# #     }
# #     return annotated_rgb, result_json


# # with gr.Blocks(title="Rata.In - Road Damage Detection & Priority Dashboard") as gradio_ui:
# #     gr.Markdown(
# #         "## 🛣️ Rata.In — Sistem Deteksi & Prioritas Kerusakan Jalan (YOLO11s ONNX)\n"
# #         "**REST API Endpoint:** `POST /v1/detect` | **Swagger Docs:** [`/docs`](/docs) | **Health Check:** [`/health`](/health)"
# #     )
# #     with gr.Row():
# #         with gr.Column():
# #             in_img = gr.Image(type="numpy", label="Unggah Foto Jalan")
# #             conf_slider = gr.Slider(0.10, 0.90, value=0.35, step=0.05, label="Confidence Threshold (Optimal F1: 0.35)")
# #             iou_slider = gr.Slider(0.10, 0.90, value=0.50, step=0.05, label="NMS IoU Threshold")
# #             btn_run = gr.Button("Analisis Kerusakan Jalan", variant="primary")
# #         with gr.Column():
# #             out_img = gr.Image(type="numpy", label="Hasil Visualisasi Deteksi")
# #             out_json = gr.JSON(label="Kontrak Output JSON & Skor Prioritas")

# #     btn_run.click(
# #         fn=gradio_predict_wrapper,
# #         inputs=[in_img, conf_slider, iou_slider],
# #         outputs=[out_img, out_json],
# #     )

# # # Pasang Gradio UI di atas aplikasi FastAPI
# # app = gr.mount_gradio_app(app, gradio_ui, path="/")

# # if __name__ == "__main__":
# #     uvicorn.run(app, host="0.0.0.0", port=7860)