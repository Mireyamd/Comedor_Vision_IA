import json
from pathlib import Path

import cv2

from waste_segmenter.inference.service import segment_waste
from waste_segmenter.inference.schemas import SegmentationRequest, InferenceConfig


BASE = Path(__file__).resolve().parent.parent

IMAGE_PATH = BASE / "imagenes_prueba" / "bandeja3_jpeg_jpg.rf.8467921e00159f0749c2deff120684d6.jpg"


def main():
    image = cv2.imread(str(IMAGE_PATH))

    if image is None:
        raise FileNotFoundError(f"No se pudo leer la imagen: {IMAGE_PATH}")

    request = SegmentationRequest(
        analysis_id="analisis_001",
        image_id=IMAGE_PATH.name,
        model_id="merma_multiclase_v3_sin_sobra",
    )

    config = InferenceConfig(
        image_width=640,
        image_height=640,
        confidence_threshold=0.60,
        iou_threshold=0.70,
        max_detections=50,
        device="0",
        half_precision=False,
    )

    result = segment_waste(
        image=image,
        request=request,
        config=config,
    )

    print(json.dumps(result.to_dict(), indent=4, ensure_ascii=False))
    OUTPUT_PATH = BASE / "resultados" / "detecciones_test_service.json"
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    with open(OUTPUT_PATH, "w", encoding="utf-8") as file:
       json.dump(result.to_dict(), file, indent=4, ensure_ascii=False)

    print(f"\nResultado guardado en: {OUTPUT_PATH}")

if __name__ == "__main__":
    main()