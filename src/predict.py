from ultralytics import YOLO


def main():
    model = YOLO("../runs/detect/runs/detect/fiber_detection_v1/weights/best.pt")

    results = model.predict(
    source="test.jpg",    
    conf=0.1,             
    iou=0.45,
    save=True,
    show=True             
)

    for result in results:
        print(f"Найдено объектов: {len(result.boxes)}")


if __name__ == "__main__":
    main()