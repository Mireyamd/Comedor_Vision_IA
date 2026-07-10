from pathlib import Path
from ultralytics import YOLO
import multiprocessing

BASE = Path(__file__).resolve().parent.parent

def main():
    model = YOLO("yolov8n-seg.pt")

    model.train(
    data=str(BASE / "dataset" / "data.yaml"),
    epochs=30,
    imgsz=640,
    batch=8,
    workers=0,
    project=str(BASE / "modelos"),
    name="merma_v1"
)

if __name__ == "__main__":
    multiprocessing.freeze_support()
    main()