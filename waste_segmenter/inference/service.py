import time
import numpy as np

from waste_segmenter.inference.loader import load_model
from waste_segmenter.inference.validation import validate_image
from waste_segmenter.inference.predictor import run_inference
from waste_segmenter.inference.postprocessing import extract_instances
from waste_segmenter.inference.diagnostics import build_diagnostics
from waste_segmenter.inference.schemas import (
    SegmentationRequest,
    InferenceConfig,
    SegmentationResult,
)


def segment_waste(
    image: np.ndarray,
    request: SegmentationRequest,
    config: InferenceConfig,
) -> SegmentationResult:
    """
    Función principal del módulo.

    Recibe una imagen, ejecuta YOLOv8-Seg y devuelve:
    - clases detectadas
    - confianza
    - bbox
    - polígono
    - área en píxeles
    - diagnósticos de tiempo
    """

    start_total = time.perf_counter()

    validate_image(image)

    model = load_model()

    yolo_result, inference_time_ms = run_inference(
        model=model,
        image=image,
        config=config,
    )

    detections, postprocessing_time_ms = extract_instances(yolo_result)

    total_time_ms = (time.perf_counter() - start_total) * 1000

    diagnostics = build_diagnostics(
        inference_time_ms=inference_time_ms,
        postprocessing_time_ms=postprocessing_time_ms,
        device=config.device,
        instance_count=len(detections),
    )

    diagnostics.total_time_ms = round(total_time_ms, 2)

    return SegmentationResult(
        analysis_id=request.analysis_id,
        image_id=request.image_id,
        model_id=request.model_id,
        image_shape=list(image.shape),
        detections=detections,
        diagnostics=diagnostics,
    )