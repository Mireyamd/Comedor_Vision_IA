import time
import numpy as np

from waste_segmenter.inference.config import CLASS_NAMES
from waste_segmenter.inference.schemas import SegmentationInstance
from waste_segmenter.inference.errors import PostprocessingError


def extract_instances(result) -> tuple[list[SegmentationInstance], float]:
    """
    Convierte el resultado crudo de YOLO en una lista de detecciones ordenadas.

    Extrae:
    - class_id
    - class_name
    - confidence
    - bbox
    - polygon
    - area_px
    """

    start_time = time.perf_counter()

    try:
        detections = []

        if result.boxes is None or result.masks is None:
            postprocessing_time_ms = (time.perf_counter() - start_time) * 1000
            return detections, postprocessing_time_ms

        boxes = result.boxes
        masks = result.masks

        if len(boxes) != len(masks.data):
            raise PostprocessingError(
                "La cantidad de cajas no coincide con la cantidad de máscaras."
            )

        for i in range(len(boxes)):
            class_id = int(boxes.cls[i].item())
            class_name = CLASS_NAMES.get(class_id, f"class_{class_id}")
            confidence = float(boxes.conf[i].item())

            bbox = boxes.xyxy[i].cpu().numpy().tolist()

            polygon = masks.xy[i].tolist()

            mask_data = masks.data[i].cpu().numpy()
            mask_binary = (mask_data > 0.5).astype(np.uint8)
            area_px = int(np.sum(mask_binary))

            detection = SegmentationInstance(
                class_id=class_id,
                class_name=class_name,
                confidence=round(confidence, 4),
                bbox=[round(float(x), 2) for x in bbox],
                polygon=[
                    [round(float(point[0]), 2), round(float(point[1]), 2)]
                    for point in polygon
                ],
                area_px=area_px,
            )

            detections.append(detection)

        postprocessing_time_ms = (time.perf_counter() - start_time) * 1000
        return detections, postprocessing_time_ms

    except Exception as e:
        raise PostprocessingError(f"Falló el postprocesamiento: {e}") from e