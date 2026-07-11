from ultralytics import YOLO


def main():
    # Загружаем предобученную модель
    model = YOLO("yolov8n.pt")

    # Запускаем обучение
    model.train(
        data="coco8.yaml",   # встроенный тестовый датасет
        epochs=30,           # для проверки достаточно 10 эпох
        imgsz=640,
        batch=4,
        workers=2,
        device="cpu",        # если есть NVIDIA, замените на 0
        project="runs",
        name="coco8_test"
    )


if __name__ == "__main__":
    main()