from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent.parent

MODEL_ID = "merma_multiclase_v3_sin_sobra"

MODEL_PATH = BASE_DIR / "waste_segmenter" / "models" / "merma_v2" / "best.pt"

CLASS_NAMES = {
    0: "Bebida",
    1: "Complemento",
    2: "Contorno",
    3: "Ensalada",
    4: "Ensalada-sopa",
    5: "Frutas",
    6: "Plato-principal",
    7: "Postre",
    8: "pan",
}

CONFIDENCE_THRESHOLD = 0.60
IOU_THRESHOLD = 0.70
IMAGE_SIZE = 640