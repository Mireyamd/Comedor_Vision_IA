from ultralytics import YOLO

model = YOLO("modelos/merma_v1-3/weights/best.pt")

results = model.predict(
    source=r"C:\Users\Lenovo\Downloads\prueba1.jpeg",
    conf=0.70,
    save=True
)

for result in results:
    for i, box in enumerate(result.boxes):
        print(f"Sobra {i+1}: {float(box.conf):.2%}")