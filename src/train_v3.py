from pathlib import Path
from ultralytics import YOLO

BASE = Path(__file__).resolve().parent.parent

DATA = BASE / "dataset_v3" / "data.yaml"

model = YOLO("yolov8n-seg.pt")

if __name__ == "__main__":
    model.train(
        data=str(DATA),
        epochs=60,
        imgsz=640,
        batch=8,
        patience=15,
        project=str(BASE / "modelos"),
        name="merma_multiclase_v3_sin_sobra",
        device=0,
        workers=0,
        amp=True
    )