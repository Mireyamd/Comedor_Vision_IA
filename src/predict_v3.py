from pathlib import Path
from ultralytics import YOLO

BASE = Path(__file__).resolve().parent.parent

MODEL = BASE / "modelos" / "merma_multiclase_v3_sin_sobra" / "weights" / "best.pt"
SOURCE = BASE / "imagenes_prueba"

model = YOLO(str(MODEL))

if __name__ == "__main__":
    model.predict(
        source=str(SOURCE),
        conf=0.60,
        imgsz=640,
        save=True,
        project=str(BASE / "resultados"),
        name="predicciones_multiclase_v3_sin_sobra"
    )