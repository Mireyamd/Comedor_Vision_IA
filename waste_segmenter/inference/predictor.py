import time
import torch

from waste_segmenter.inference.errors import InferenceError


def run_inference(model, image, config):
    """
    Ejecuta la inferencia YOLO sobre una imagen.
    No guarda imágenes.
    No abre ventanas.
    Solo devuelve el resultado crudo de YOLO y el tiempo usado.
    """

    start_time = time.perf_counter()

    try:
        with torch.inference_mode():
            result = model.predict(
                source=image,
                imgsz=config.image_width,
                conf=config.confidence_threshold,
                iou=config.iou_threshold,
                max_det=config.max_detections,
                device=config.device,
                half=config.half_precision,
                save=False,
                verbose=False,
            )[0]

    except Exception as e:
        raise InferenceError(f"Falló la inferencia YOLO: {e}") from e

    inference_time_ms = (time.perf_counter() - start_time) * 1000

    return result, inference_time_ms