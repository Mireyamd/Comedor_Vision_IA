class WasteSegmenterError(Exception):
    """Error base del módulo waste_segmenter."""
    pass


class InvalidImageTypeError(WasteSegmenterError):
    """La imagen no es un numpy.ndarray."""
    pass


class InvalidImageShapeError(WasteSegmenterError):
    """La imagen no tiene la forma esperada."""
    pass


class InvalidImageChannelsError(WasteSegmenterError):
    """La imagen no tiene 3 canales."""
    pass


class InvalidImageDtypeError(WasteSegmenterError):
    """La imagen no está en formato uint8."""
    pass


class ModelNotFoundError(WasteSegmenterError):
    """No se encontró el archivo del modelo."""
    pass


class ModelLoadError(WasteSegmenterError):
    """No se pudo cargar el modelo YOLO."""
    pass


class InferenceError(WasteSegmenterError):
    """Falló la inferencia del modelo."""
    pass


class PostprocessingError(WasteSegmenterError):
    """Falló el postprocesamiento de los resultados."""
    pass