from dataclasses import dataclass
from typing import Any


@dataclass
class SegmentationRequest:
    analysis_id: str
    image_id: str
    model_id: str


@dataclass
class InferenceConfig:
    image_width: int = 640
    image_height: int = 640
    confidence_threshold: float = 0.60
    iou_threshold: float = 0.70
    max_detections: int = 50
    device: str = "0"
    half_precision: bool = False


@dataclass
class SegmentationInstance:
    class_id: int
    class_name: str
    confidence: float
    bbox: list[float]
    polygon: list[list[float]]
    area_px: int


@dataclass
class InferenceDiagnostics:
    inference_time_ms: float
    postprocessing_time_ms: float
    total_time_ms: float
    device: str
    instance_count: int


@dataclass
class SegmentationResult:
    analysis_id: str
    image_id: str
    model_id: str
    image_shape: list[int]
    detections: list[SegmentationInstance]
    diagnostics: InferenceDiagnostics

    def to_dict(self) -> dict[str, Any]:
        return {
            "analysis_id": self.analysis_id,
            "image_id": self.image_id,
            "model_id": self.model_id,
            "image_shape": self.image_shape,
            "detections": [
                {
                    "class_id": d.class_id,
                    "class_name": d.class_name,
                    "confidence": d.confidence,
                    "bbox": d.bbox,
                    "polygon": d.polygon,
                    "area_px": d.area_px,
                }
                for d in self.detections
            ],
            "diagnostics": {
                "inference_time_ms": self.diagnostics.inference_time_ms,
                "postprocessing_time_ms": self.diagnostics.postprocessing_time_ms,
                "total_time_ms": self.diagnostics.total_time_ms,
                "device": self.diagnostics.device,
                "instance_count": self.diagnostics.instance_count,
            },
        }