from typing import Dict, List
from pydantic import BaseModel, Field

# WAJIB identik dengan urutan kelas RDDES_v4 pada notebook pelatihan (Sel 1 & Sel 2)
COMPOSITE_CLASSES: List[str] = [
    "Alligator_Cracking_Ringan", "Alligator_Cracking_Sedang", "Alligator_Cracking_Berat",
    "Lateral_Cracking_Ringan", "Lateral_Cracking_Sedang", "Lateral_Cracking_Berat",
    "Longitudinal_Cracking_Ringan", "Longitudinal_Cracking_Sedang", "Longitudinal_Cracking_Berat",
    "Pothole_Ringan", "Pothole_Sedang", "Pothole_Berat"
]

SEVERITY_WEIGHTS: Dict[str, int] = {"Ringan": 1, "Sedang": 3, "Berat": 5}


class BoundingBox(BaseModel):
    x1: float = Field(..., ge=0.0, description="Koordinat X kiri-atas (piksel asli)")
    y1: float = Field(..., ge=0.0, description="Koordinat Y kiri-atas (piksel asli)")
    x2: float = Field(..., ge=0.0, description="Koordinat X kanan-bawah (piksel asli)")
    y2: float = Field(..., ge=0.0, description="Koordinat Y kanan-bawah (piksel asli)")
    area_px: float = Field(..., ge=0.0, description="Luas kotak deteksi (piksel persegi)")


class DamageDetectionItem(BaseModel):
    class_id: int = Field(..., ge=0, le=11)
    composite_label: str
    damage_type: str
    severity_level: str
    confidence: float = Field(..., ge=0.0, le=1.0)
    priority_weight: int = Field(..., ge=1, le=5)
    bbox: BoundingBox


class RoadPrioritySummary(BaseModel):
    total_defects: int = Field(..., ge=0)
    severity_counts: Dict[str, int]
    priority_score: int = Field(..., ge=0)
    urgency_status: str


class DetectionResponse(BaseModel):
    status: str = "success"
    model_version: str = "RataIn-YOLO11s-v4-ONNX"
    image_resolution: Dict[str, int]
    inference_time_ms: float
    summary: RoadPrioritySummary
    detections: List[DamageDetectionItem]