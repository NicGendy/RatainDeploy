from pathlib import Path
from typing import Dict, List, Tuple
import threading
import time
import cv2
import numpy as np
import onnxruntime as ort
from src.schemas import (
    BoundingBox,
    COMPOSITE_CLASSES,
    DamageDetectionItem,
    RoadPrioritySummary,
    SEVERITY_WEIGHTS,
)

IMG_SIZE: int = 640
NUM_CLASSES: int = 12
NUM_ANCHORS: int = 8400
EXPECTED_CHANNELS: int = 4 + NUM_CLASSES  # 16


class RataInONNXEngine:
    """Engine inferensi YOLO11s berbasis ONNX Runtime dengan pre-allocated buffer & thread safety."""

    def __init__(self, onnx_path: Path, max_threads: int = 2) -> None:
        assert onnx_path.is_file(), f"Berkas model ONNX tidak ditemukan: {onnx_path}"
        assert max_threads >= 1, "Jumlah thread minimal 1"

        sess_opts = ort.SessionOptions()
        sess_opts.intra_op_num_threads = max_threads
        sess_opts.inter_op_num_threads = 1
        sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

        available = ort.get_available_providers()
        providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
        active_providers = [p for p in providers if p in available]

        self.session = ort.InferenceSession(str(onnx_path), sess_options=sess_opts, providers=active_providers)
        self.input_name: str = self.session.get_inputs()[0].name
        self.output_name: str = self.session.get_outputs()[0].name

        # Pra-alokasi buffer statis BCHW (1, 3, 640, 640) untuk mencegah fragmentasi memori
        self._input_buffer = np.zeros((1, 3, IMG_SIZE, IMG_SIZE), dtype=np.float32)
        self._lock = threading.Lock()

        # Warmup run saat startup
        self.session.run([self.output_name], {self.input_name: self._input_buffer})

    @staticmethod
    def preprocess_letterbox(
        img_bgr: np.ndarray, out_buffer: np.ndarray
    ) -> Tuple[float, Tuple[float, float]]:
        """
        Resize gambar menjaga rasio aspek (letterbox 640x640), konversi BGR->RGB,
        HWC->BCHW, dan salin langsung ke buffer statis float32 [0.0, 1.0].
        """
        assert img_bgr is not None and img_bgr.ndim == 3 and img_bgr.shape[2] == 3, (
            "Input wajib berupa array gambar 3 kanal (BGR)"
        )
        orig_h, orig_w = img_bgr.shape[:2]
        assert orig_h > 0 and orig_w > 0, "Dimensi resolusi gambar harus positif"

        scale = min(IMG_SIZE / orig_h, IMG_SIZE / orig_w)
        new_w, new_h = int(round(orig_w * scale)), int(round(orig_h * scale))
        pad_w, pad_h = (IMG_SIZE - new_w) / 2.0, (IMG_SIZE - new_h) / 2.0

        resized = cv2.resize(img_bgr, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
        top, bottom = int(round(pad_h - 0.1)), int(round(pad_h + 0.1))
        left, right = int(round(pad_w - 0.1)), int(round(pad_w + 0.1))
        padded_bgr = cv2.copyMakeBorder(
            resized, top, bottom, left, right, cv2.BORDER_CONSTANT, value=(114, 114, 114)
        )

        img_rgb = cv2.cvtColor(padded_bgr, cv2.COLOR_BGR2RGB)
        np.divide(np.transpose(img_rgb, (2, 0, 1)), 255.0, out=out_buffer[0], casting="unsafe")

        assert not np.isnan(out_buffer).any(), "Terdeteksi nilai NaN pada tensor input!"
        return scale, (pad_w, pad_h)

    def predict(
        self, img_bgr: np.ndarray, conf_thresh: float = 0.35, iou_thresh: float = 0.50
    ) -> Tuple[List[DamageDetectionItem], RoadPrioritySummary, float]:
        """Menjalankan inferensi, Class-Agnostic NMS, clamping koordinat, dan skoring prioritas."""
        assert 0.05 <= conf_thresh <= 0.95, "conf_thresh harus di antara 0.05 dan 0.95"
        assert 0.05 <= iou_thresh <= 0.95, "iou_thresh harus di antara 0.05 dan 0.95"

        orig_h, orig_w = img_bgr.shape[:2]

        with self._lock:
            scale, (pad_w, pad_h) = self.preprocess_letterbox(img_bgr, self._input_buffer)
            t0 = time.perf_counter()
            raw_out = self.session.run([self.output_name], {self.input_name: self._input_buffer})[0]
            infer_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        assert raw_out.shape == (1, EXPECTED_CHANNELS, NUM_ANCHORS), (
            f"Pelanggaran kontrak output tensor! Ekspektasi (1, 16, 8400), diterima {raw_out.shape}"
        )
        assert not np.isnan(raw_out).any(), "Output model mengandung NaN!"

        preds = np.squeeze(raw_out, axis=0).T  # (8400, 16)
        boxes_xywh = preds[:, :4]
        scores_matrix = preds[:, 4:]

        class_ids = np.argmax(scores_matrix, axis=1)
        max_scores = np.max(scores_matrix, axis=1)

        valid_mask = max_scores >= conf_thresh
        boxes_xywh = boxes_xywh[valid_mask]
        max_scores = max_scores[valid_mask]
        class_ids = class_ids[valid_mask]

        detections: List[DamageDetectionItem] = []
        if len(boxes_xywh) > 0:
            x1 = boxes_xywh[:, 0] - (boxes_xywh[:, 2] / 2.0)
            y1 = boxes_xywh[:, 1] - (boxes_xywh[:, 3] / 2.0)
            nms_boxes = np.column_stack((x1, y1, boxes_xywh[:, 2], boxes_xywh[:, 3])).tolist()

            indices = cv2.dnn.NMSBoxes(
                bboxes=nms_boxes,
                scores=max_scores.tolist(),
                score_threshold=conf_thresh,
                nms_threshold=iou_thresh,
            )

            for idx in np.array(indices).flatten():
                bx, by, bw, bh = nms_boxes[idx]
                rx1 = float(np.clip((bx - pad_w) / scale, 0.0, float(orig_w)))
                ry1 = float(np.clip((by - pad_h) / scale, 0.0, float(orig_h)))
                rx2 = float(np.clip((bx + bw - pad_w) / scale, 0.0, float(orig_w)))
                ry2 = float(np.clip((by + bh - pad_h) / scale, 0.0, float(orig_h)))

                c_id = int(class_ids[idx])
                comp_label = COMPOSITE_CLASSES[c_id]
                dmg_type, sev_level = comp_label.rsplit("_", 1)
                weight = SEVERITY_WEIGHTS.get(sev_level, 1)

                detections.append(
                    DamageDetectionItem(
                        class_id=c_id,
                        composite_label=comp_label,
                        damage_type=dmg_type.replace("_", " "),
                        severity_level=sev_level,
                        confidence=round(float(max_scores[idx]), 4),
                        priority_weight=weight,
                        bbox=BoundingBox(
                            x1=round(rx1, 2),
                            y1=round(ry1, 2),
                            x2=round(rx2, 2),
                            y2=round(ry2, 2),
                            area_px=round((rx2 - rx1) * (ry2 - ry1), 2),
                        ),
                    )
                )

        summary = self._compute_summary(detections)
        return detections, summary, infer_ms

    @staticmethod
    def _compute_summary(detections: List[DamageDetectionItem]) -> RoadPrioritySummary:
        counts = {"Ringan": 0, "Sedang": 0, "Berat": 0}
        score = 0
        for d in detections:
            counts[d.severity_level] = counts.get(d.severity_level, 0) + 1
            score += d.priority_weight

        if counts["Berat"] > 0 or score >= 8:
            urgency = "Perbaikan Segera (Prioritas Tinggi)"
        elif counts["Sedang"] > 0 or score >= 3:
            urgency = "Jadwalkan Pemeliharaan (Prioritas Sedang)"
        elif score > 0:
            urgency = "Pantau Berkala (Prioritas Rendah)"
        else:
            urgency = "Kondisi Jalan Normal"

        return RoadPrioritySummary(
            total_defects=len(detections),
            severity_counts=counts,
            priority_score=score,
            urgency_status=urgency,
        )

    @staticmethod
    def draw_annotations(img_bgr: np.ndarray, detections: List[DamageDetectionItem]) -> np.ndarray:
        """Menggambar kotak prediksi berwarna berdasarkan tingkat keparahan untuk Web UI."""
        canvas = img_bgr.copy()
        color_map = {
            "Ringan": (0, 215, 255),   # Kuning/Emas (BGR)
            "Sedang": (0, 140, 255),   # Oranye (BGR)
            "Berat": (0, 0, 255),      # Merah (BGR)
        }
        for det in detections:
            color = color_map.get(det.severity_level, (0, 255, 0))
            x1, y1 = int(det.bbox.x1), int(det.bbox.y1)
            x2, y2 = int(det.bbox.x2), int(det.bbox.y2)
            cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2)
            label_txt = f"{det.composite_label} ({det.confidence:.2f})"
            cv2.putText(
                canvas, label_txt, (x1, max(y1 - 8, 15)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2
            )
        return canvas