from ultralytics import YOLO


def main():
    model = YOLO("runs/detect/runs/coco8_test-2/weights/best.pt")

    results = model.predict(
        source="test.jpg",
        conf=0.25,
        save=True
    )

    for result in results:
        print(f"Найдено объектов: {len(result.boxes)}")


if __name__ == "__main__":
    main()