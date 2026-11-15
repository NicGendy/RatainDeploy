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
    """Dashboard Interaktif penuh (setara RatainAppDemo.py) tanpa ketergantungan Gradio."""
    model_name = MODEL_PATH.name if engine is not None else "Model Belum Dimuat"
    return f"""
    <!DOCTYPE html>
    <html lang="id">
    <head>
        <meta charset="UTF-8">
        <meta name="viewport" content="width=device-width, initial-scale=1.0">
        <title>Rata.In - Road Damage Detection Demo & API</title>
        <style>
            :root {{
                --bg: #f8fafc; --card: #ffffff; --border: #e2e8f0; --text: #0f172a;
                --muted: #64748b; --primary: #ea580c; --primary-hover: #c2410c;
                --ringan: rgb(39, 174, 96); --sedang: rgb(230, 126, 34); --berat: rgb(192, 57, 43);
            }}
            * {{ box-sizing: border-box; }}
            body {{
                font-family: system-ui, -apple-system, sans-serif;
                background: var(--bg); color: var(--text);
                max-width: 1280px; margin: 0 auto; padding: 1.5rem 1rem; line-height: 1.5;
            }}
            .header {{
                background: var(--card); border: 1px solid var(--border);
                border-radius: 12px; padding: 1.25rem 1.5rem; margin-bottom: 1.25rem;
                box-shadow: 0 1px 3px rgba(0,0,0,0.04);
            }}
            .header h2 {{ margin: 0 0 0.4rem 0; font-size: 1.4rem; }}
            .meta-bar {{ font-size: 0.9rem; color: var(--muted); display: flex; flex-wrap: wrap; gap: 1rem; align-items: center; }}
            .meta-bar code {{ background: #f1f5f9; padding: 0.15rem 0.4rem; border-radius: 4px; color: #0f172a; font-weight: 600; }}
            .meta-bar a {{ color: #2563eb; text-decoration: none; font-weight: 600; }}
            .grid-2 {{ display: grid; grid-template-columns: 1fr 1fr; gap: 1.25rem; margin-bottom: 1.25rem; }}
            @media (max-width: 900px) {{ .grid-2 {{ grid-template-columns: 1fr; }} }}
            .card {{
                background: var(--card); border: 1px solid var(--border);
                border-radius: 12px; padding: 1.25rem; box-shadow: 0 1px 3px rgba(0,0,0,0.04);
            }}
            .card-title {{ font-weight: 700; font-size: 0.95rem; margin: 0 0 0.85rem 0; color: #1e293b; display: flex; justify-content: space-between; align-items: center; }}
            .dropzone {{
                border: 2px dashed #cbd5e1; border-radius: 10px; padding: 1.25rem;
                text-align: center; cursor: pointer; transition: all 0.2s; background: #f8fafc;
                min-height: 220px; display: flex; flex-direction: column; justify-content: center; align-items: center;
            }}
            .dropzone:hover, .dropzone.dragover {{ border-color: var(--primary); background: #fff7ed; }}
            .dropzone img {{ max-width: 100%; max-height: 260px; border-radius: 8px; margin-top: 0.5rem; display: none; }}
            .control-group {{ margin-top: 1rem; padding-top: 1rem; border-top: 1px solid var(--border); }}
            .slider-row {{ margin-bottom: 0.85rem; }}
            .slider-label {{ display: flex; justify-content: space-between; font-size: 0.85rem; font-weight: 600; margin-bottom: 0.25rem; }}
            input[type="range"] {{ width: 100%; accent-color: var(--primary); cursor: pointer; }}
            .checkbox-row {{ display: flex; align-items: center; gap: 0.5rem; font-size: 0.88rem; font-weight: 500; margin: 0.75rem 0 1rem; cursor: pointer; }}
            .btn-primary {{
                width: 100%; background: var(--primary); color: white; border: none;
                padding: 0.75rem 1rem; border-radius: 8px; font-size: 0.95rem; font-weight: 700;
                cursor: pointer; transition: background 0.2s;
            }}
            .btn-primary:hover {{ background: var(--primary-hover); }}
            .btn-secondary {{
                background: #e2e8f0; color: #1e293b; border: none; padding: 0.35rem 0.75rem;
                border-radius: 6px; font-size: 0.8rem; font-weight: 600; cursor: pointer;
            }}
            .canvas-wrap {{
                background: #0f172a; border-radius: 10px; min-height: 300px;
                display: flex; justify-content: center; align-items: center; overflow: hidden;
            }}
            canvas {{ max-width: 100%; height: auto; display: block; }}
            .status-box {{
                margin-top: 0.85rem; padding: 0.75rem 1rem; background: #f1f5f9;
                border: 1px solid var(--border); border-radius: 8px; font-family: monospace;
                font-size: 0.83rem; color: #334155;
            }}
            .priority-banner {{
                margin-top: 0.65rem; padding: 0.65rem 1rem; border-radius: 8px;
                font-size: 0.88rem; font-weight: 700; display: none; justify-content: space-between;
            }}
            table {{ width: 100%; border-collapse: collapse; font-size: 0.85rem; }}
            th, td {{ padding: 0.65rem 0.75rem; text-align: left; border-bottom: 1px solid var(--border); }}
            th {{ background: #f8fafc; font-weight: 700; color: #475569; }}
            .badge {{ padding: 0.2rem 0.55rem; border-radius: 999px; color: white; font-weight: 700; font-size: 0.75rem; }}
            .bg-Ringan {{ background: var(--ringan); }}
            .bg-Sedang {{ background: var(--sedang); }}
            .bg-Berat {{ background: var(--berat); }}
            pre {{
                background: #0f172a; color: #e2e8f0; padding: 1rem; border-radius: 8px;
                overflow-x: auto; font-size: 0.82rem; max-height: 360px; margin: 0;
            }}
        </style>
    </head>
    <body>
        <div class="header">
            <h2>🛣️ Rata.In — Demo Interaktif Deteksi & Keparahan Kerusakan Jalan</h2>
            <div class="meta-bar">
                <span>Engine Aktif: <code>{model_name}</code></span>
                <span>Input Standar: <code>{IMG_SIZE}x{IMG_SIZE} px</code> (12 Kelas Komposit)</span>
                <span>Swagger API: <a href="/docs" target="_blank">/docs</a></span>
                <span>Health Check: <a href="/health" target="_blank">/health</a></span>
            </div>
        </div>

        <div class="grid-2">
            <!-- KOLOM KIRI: INPUT GAMBAR & PARAMETER INFERENSI -->
            <div class="card">
                <div class="card-title">📤 Unggah Foto Jalan (Drag & Drop / Klik)</div>
                <div class="dropzone" id="dropzone" onclick="document.getElementById('fileInput').click()">
                    <input type="file" id="fileInput" accept="image/jpeg,image/png,image/webp" style="display:none" onchange="previewSelectedFile(this.files[0])">
                    <div id="dropPrompt">
                        <p style="margin:0; font-weight:600; color:#475569;">Klik atau seret gambar jalan ke sini</p>
                        <p style="margin:0.25rem 0 0; font-size:0.8rem; color:#94a3b8;">Mendukung JPG, PNG, WEBP (Maks 10 MB)</p>
                    </div>
                    <img id="previewImg" alt="Preview Input">
                </div>

                <div class="control-group">
                    <div class="card-title" style="margin-bottom:0.6rem;">⚙️ Pengaturan Parameter Inferensi</div>
                    <div class="slider-row">
                        <div class="slider-label">
                            <span>Confidence Threshold (Puncak F1 = 0.35)</span>
                            <code id="confVal">0.35</code>
                        </div>
                        <input type="range" id="confSlider" min="0.10" max="0.90" step="0.05" value="0.35" oninput="document.getElementById('confVal').textContent=parseFloat(this.value).toFixed(2)">
                    </div>

                    <div class="slider-row">
                        <div class="slider-label">
                            <span>IoU Threshold (NMS)</span>
                            <code id="iouVal">0.45</code>
                        </div>
                        <input type="range" id="iouSlider" min="0.10" max="0.90" step="0.05" value="0.45" oninput="document.getElementById('iouVal').textContent=parseFloat(this.value).toFixed(2)">
                    </div>

                    <label class="checkbox-row">
                        <input type="checkbox" id="agnosticChk" checked>
                        <span>Aktifkan Agnostic NMS (Cegah deteksi ganda antar-kelas)</span>
                    </label>

                    <button class="btn-primary" id="btnSubmit" onclick="runDetection()">🔍 Jalankan Deteksi Kerusakan</button>
                </div>
            </div>

            <!-- KOLOM KANAN: VISUALISASI CANVAS & TELEMETRI -->
            <div class="card">
                <div class="card-title">
                    <span>🎯 Hasil Visualisasi Deteksi</span>
                    <button class="btn-secondary" onclick="downloadCanvas()">⬇️ Unduh Hasil</button>
                </div>
                <div class="canvas-wrap">
                    <canvas id="outputCanvas" width="640" height="420"></canvas>
                </div>
                <div class="status-box" id="statusBox">
                    Silakan unggah atau pilih gambar jalan terlebih dahulu.
                </div>
                <div class="priority-banner" id="priorityBanner"></div>
            </div>
        </div>

        <!-- TABEL RINCIAN OBJEK KERUSAKAN & ESTIMASI KEPARAHAN (PSG) -->
        <div class="card" style="margin-bottom: 1.25rem;">
            <div class="card-title">📊 Tabel Rincian Objek Kerusakan & Estimasi Keparahan (PSG)</div>
            <div style="overflow-x: auto;">
                <table>
                    <thead>
                        <tr>
                            <th>No</th>
                            <th>Jenis Kerusakan</th>
                            <th>Severity</th>
                            <th>Confidence</th>
                            <th>Area (px² @640)</th>
                            <th>Max Dim (px @640)</th>
                            <th>Koordinat [x1, y1, x2, y2]</th>
                        </tr>
                    </thead>
                    <tbody id="psgTableBody">
                        <tr><td colspan="7" style="text-align:center; color:#94a3b8;">Belum ada data deteksi.</td></tr>
                    </tbody>
                </table>
            </div>
        </div>

        <!-- PANEL RESPONS KONTRAK JSON (POST /v1/detect) -->
        <div class="card">
            <div class="card-title">
                <span>🔌 Respons Kontrak JSON (<code>POST /v1/detect</code>)</span>
                <button class="btn-secondary" onclick="copyJsonContract()">📋 Salin JSON</button>
            </div>
            <pre id="jsonOutput">Menunggu eksekusi inferensi...</pre>
        </div>

        <script>
            const IMG_SIZE_STD = 640;
            const SEVERITY_COLORS = {{
                Ringan: "rgb(39, 174, 96)",
                Sedang: "rgb(230, 126, 34)",
                Berat:  "rgb(192, 57, 43)",
                Unknown: "rgb(41, 128, 185)"
            }};

            let selectedFile = null;

            // Drag & Drop Handlers
            const dropzone = document.getElementById('dropzone');
            dropzone.addEventListener('dragover', (e) => {{ e.preventDefault(); dropzone.classList.add('dragover'); }});
            dropzone.addEventListener('dragleave', () => dropzone.classList.remove('dragover'));
            dropzone.addEventListener('drop', (e) => {{
                e.preventDefault();
                dropzone.classList.remove('dragover');
                if (e.dataTransfer.files.length) {{
                    document.getElementById('fileInput').files = e.dataTransfer.files;
                    previewSelectedFile(e.dataTransfer.files[0]);
                }}
            }});

            function previewSelectedFile(file) {{
                if (!file) return;
                selectedFile = file;
                const imgEl = document.getElementById('previewImg');
                imgEl.src = URL.createObjectURL(file);
                imgEl.style.display = 'block';
                document.getElementById('dropPrompt').style.display = 'none';
            }}

            function boxesOverlap(r1, r2) {{
                return !(r1[2] < r2[0] || r1[0] > r2[2] || r1[3] < r2[1] || r1[1] > r2[3]);
            }}

            async function runDetection() {{
                if (!selectedFile) {{
                    alert("Silakan unggah atau pilih gambar jalan terlebih dahulu!");
                    return;
                }}

                const conf = document.getElementById('confSlider').value;
                const iou = document.getElementById('iouSlider').value;
                const agnostic = document.getElementById('agnosticChk').checked;
                const btn = document.getElementById('btnSubmit');
                const statusBox = document.getElementById('statusBox');
                const jsonOut = document.getElementById('jsonOutput');

                btn.disabled = true;
                btn.textContent = "⏳ Memproses Inferensi ONNX...";
                statusBox.textContent = "Menjalankan prediksi pada server...";

                const formData = new FormData();
                formData.append('file', selectedFile);

                try {{
                    const url = `/v1/detect?conf=${{conf}}&iou=${{iou}}&agnostic_nms=${{agnostic}}`;
                    const res = await fetch(url, {{ method: 'POST', body: formData }});
                    const data = await res.json();

                    if (!res.ok) {{
                        throw new Error(data.detail || `HTTP Error ${{res.status}}`);
                    }}

                    // 1. Tampilkan Kontrak JSON Utuh
                    jsonOut.textContent = JSON.stringify(data, null, 2);

                    // 2. Perbarui Status Telemetri & Banner Prioritas
                    const origW = data.image_resolution.width;
                    const origH = data.image_resolution.height;
                    statusBox.textContent = `Model Aktif: ${{data.model_version}} | Resolusi Asli: ${{origW}}x${{origH}} px | Waktu Inferensi: ${{data.inference_time_ms.toFixed(1)}} ms | Terdeteksi: ${{data.summary.total_defects}} objek`;

                    const banner = document.getElementById('priorityBanner');
                    banner.style.display = 'flex';
                    if (data.summary.severity_counts.Berat > 0 || data.summary.priority_score >= 8) {{
                        banner.style.background = '#fee2e2'; banner.style.color = '#991b1b';
                    }} else if (data.summary.severity_counts.Sedang > 0 || data.summary.priority_score >= 3) {{
                        banner.style.background = '#ffedd5'; banner.style.color = '#9a3412';
                    }} else {{
                        banner.style.background = '#dcfce7'; banner.style.color = '#166534';
                    }}
                    banner.innerHTML = `<span>🚨 Status: ${{data.summary.urgency_status}}</span><span>Skor Prioritas: ${{data.summary.priority_score}} (Berat: ${{data.summary.severity_counts.Berat}}, Sedang: ${{data.summary.severity_counts.Sedang}}, Ringan: ${{data.summary.severity_counts.Ringan}})</span>`;

                    // 3. Gambar Anotasi Visual & Susun Tabel PSG (7 Kolom)
                    renderVisualAndTable(selectedFile, data);
                }} catch (err) {{
                    statusBox.textContent = "Error: " + err.message;
                    jsonOut.textContent = JSON.stringify({{ status: "error", message: err.message }}, null, 2);
                }} finally {{
                    btn.disabled = false;
                    btn.textContent = "🔍 Jalankan Deteksi Kerusakan";
                }}
            }}

            function renderVisualAndTable(file, data) {{
                const canvas = document.getElementById('outputCanvas');
                const ctx = canvas.getContext('2d');
                const tbody = document.getElementById('psgTableBody');
                const img = new Image();
                const objUrl = URL.createObjectURL(file);

                img.onload = () => {{
                    const origW = data.image_resolution.width || img.naturalWidth;
                    const origH = data.image_resolution.height || img.naturalHeight;
                    canvas.width = origW;
                    canvas.height = origH;

                    ctx.clearRect(0, 0, origW, origH);
                    ctx.drawImage(img, 0, 0, origW, origH);

                    const lineW = Math.max(3, Math.floor(origW * 0.004));
                    const fontSize = Math.max(14, Math.floor(origW * 0.018));
                    ctx.font = `bold ${{fontSize}}px sans-serif`;

                    const occupiedRects = [];
                    tbody.innerHTML = "";

                    if (!data.detections || data.detections.length === 0) {{
                        tbody.innerHTML = `<tr><td colspan="7" style="text-align:center; color:#64748b;">Tidak ada kerusakan jalan terdeteksi di atas ambang confidence.</td></tr>`;
                        URL.revokeObjectURL(objUrl);
                        return;
                    }}

                    data.detections.forEach((det, index) => {{
                        const idx = index + 1;
                        const x1 = Math.round(det.bbox.x1);
                        const y1 = Math.round(det.bbox.y1);
                        const x2 = Math.round(det.bbox.x2);
                        const y2 = Math.round(det.bbox.y2);

                        // Kalkulasi Geometri PSG pada skala standar 640x640 (identik RatainAppDemo.py)
                        const wNorm = (det.bbox.x2 - det.bbox.x1) / origW;
                        const hNorm = (det.bbox.y2 - det.bbox.y1) / origH;
                        const area640 = ((wNorm * IMG_SIZE_STD) * (hNorm * IMG_SIZE_STD)).toFixed(1);
                        const maxDim640 = Math.max(wNorm * IMG_SIZE_STD, hNorm * IMG_SIZE_STD).toFixed(1);
                        const confPct = (det.confidence * 100).toFixed(1) + "%";

                        const color = SEVERITY_COLORS[det.severity_level] || SEVERITY_COLORS.Unknown;

                        // Gambar kotak objek
                        ctx.strokeStyle = color;
                        ctx.lineWidth = lineW;
                        ctx.strokeRect(x1, y1, x2 - x1, y2 - y1);

                        // Algoritma Anti-Overlap Label (identik RatainAppDemo.py)
                        const caption = `#${{idx}} ${{det.damage_type}} (${{det.severity_level}}) ${{confPct}}`;
                        const textW = Math.ceil(ctx.measureText(caption).width) + 12;
                        const textH = fontSize + 10;

                        let lblX1 = Math.max(0, Math.min(x1, origW - textW));
                        let lblY1 = Math.max(0, y1 - textH);
                        let candRect = [lblX1, lblY1, lblX1 + textW, lblY1 + textH];

                        while (occupiedRects.some(prev => boxesOverlap(candRect, prev))) {{
                            lblY1 += (textH + 2);
                            if (lblY1 + textH > origH) break;
                            candRect = [lblX1, lblY1, lblX1 + textW, lblY1 + textH];
                        }}
                        occupiedRects.push(candRect);

                        ctx.fillStyle = color;
                        ctx.fillRect(candRect[0], candRect[1], textW, textH);
                        ctx.fillStyle = "#ffffff";
                        ctx.fillText(caption, candRect[0] + 6, candRect[1] + fontSize + 1);

                        // Tambahkan baris ke Tabel PSG
                        const tr = document.createElement('tr');
                        tr.innerHTML = `
                            <td><b>#${{idx}}</b></td>
                            <td>${{det.damage_type}}</td>
                            <td><span class="badge bg-${{det.severity_level}}">${{det.severity_level}}</span></td>
                            <td><b>${{confPct}}</b></td>
                            <td>${{area640}}</td>
                            <td>${{maxDim640}}</td>
                            <td><code>[${{x1}}, ${{y1}}, ${{x2}}, ${{y2}}]</code></td>
                        `;
                        tbody.appendChild(tr);
                    }});

                    URL.revokeObjectURL(objUrl);
                }};
                img.src = objUrl;
            }}

            function copyJsonContract() {{
                const text = document.getElementById('jsonOutput').textContent;
                navigator.clipboard.writeText(text);
                alert("Respons JSON berhasil disalin ke clipboard!");
            }}

            function downloadCanvas() {{
                const canvas = document.getElementById('outputCanvas');
                const link = document.createElement('a');
                link.download = 'RataIn_Detection_Result.jpg';
                link.href = canvas.toDataURL('image/jpeg', 0.92);
                link.click();
            }}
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
    iou: float = Query(0.45, ge=0.10, le=0.90, description="Ambang IoU NMS"),
    agnostic_nms: bool = Query(True, description="Aktifkan Class-Agnostic NMS"),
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
    detections, summary, infer_ms = engine.predict(
        img_bgr, conf_thresh=conf, iou_thresh=iou, agnostic_nms=agnostic_nms
    )

    return DetectionResponse(
        image_resolution={"width": orig_w, "height": orig_h},
        inference_time_ms=infer_ms,
        summary=summary,
        detections=detections,
    )


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 7860))
    uvicorn.run(app, host="0.0.0.0", port=port)
