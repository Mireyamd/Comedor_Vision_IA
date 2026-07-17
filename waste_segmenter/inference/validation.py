import numpy as np

from waste_segmenter.inference.errors import (
    InvalidImageTypeError,
    InvalidImageShapeError,
    InvalidImageChannelsError,
    InvalidImageDtypeError,
)


def validate_image(image: np.ndarray) -> None:
    """
    Valida que la imagen sea compatible con el módulo YOLO.

    Requisitos:
    - Debe ser numpy.ndarray
    - Debe tener 3 dimensiones: alto, ancho, canales
    - Debe tener 3 canales BGR
    - Debe ser uint8
    """

    if image is None:
        raise InvalidImageTypeError("La imagen no puede ser None.")

    if not isinstance(image, np.ndarray):
        raise InvalidImageTypeError("La imagen debe ser un numpy.ndarray.")

    if len(image.shape) != 3:
        raise InvalidImageShapeError(
            f"La imagen debe tener 3 dimensiones. Forma recibida: {image.shape}"
        )

    if image.shape[2] != 3:
        raise InvalidImageChannelsError(
            f"La imagen debe tener 3 canales. Canales recibidos: {image.shape[2]}"
        )

    if image.dtype != np.uint8:
        raise InvalidImageDtypeError(
            f"La imagen debe ser uint8. Tipo recibido: {image.dtype}"
        )