from ultralytics import YOLO

def main():
    # Продолжаем от последней модели
    model = YOLO("../runs/detect/fiber_detection_v2/weights/best.pt")   # или best.pt # поменяй на свою последнюю папку

    model.train(
        data="../data/data.yaml",
        epochs=100,                   # больше эпох
        imgsz=640,
        batch=6,
        workers=4,
        device="cpu",
        
        optimizer="auto",
        lr0=0.005,                    # маленький learning rate
        patience=50,                  # чтобы не переобучалась слишком рано
        
        # Аугментации
        fliplr=0.5,
        degrees=6.0,
        translate=0.1,
        scale=0.35,
        hsv_h=0.015,
        hsv_s=0.55,
        hsv_v=0.4,
        mosaic=0.2,
        mixup=0.08,
        
        name="fiber_detection_v3",
        exist_ok=True,
        plots=True,
        save=True
    )

if __name__ == "__main__":
    main()