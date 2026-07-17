from ultralytics import YOLO

from waste_segmenter.inference.config import MODEL_PATH
from waste_segmenter.inference.errors import ModelNotFoundError, ModelLoadError


_model_cache = None


def load_model():
    """
    Carga el modelo YOLO una sola vez y lo guarda en caché.
    """

    global _model_cache

    if _model_cache is not None:
        return _model_cache

    if not MODEL_PATH.exists():
        raise ModelNotFoundError(f"No se encontró el modelo en: {MODEL_PATH}")

    try:
        _model_cache = YOLO(str(MODEL_PATH))
        return _model_cache

    except Exception as e:
        raise ModelLoadError(f"No se pudo cargar el modelo YOLO: {e}") from e