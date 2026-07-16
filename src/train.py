from ultralytics import YOLO

def main():
    # Загружаем предобученную модель
    model = YOLO("yolov8m.pt")   

    # Обучение модели
    model.train(
        
        data="../data/data.yaml",                 
        
        # Основные параметры
        epochs=30,                           
        imgsz=640,
        batch=8,                             
        workers=4,                          
        device="cpu",                       
        
        # Оптимизатор
        optimizer="AdamW",                    
        lr0=0.01,
        weight_decay=0.0005,
        
        # Early stopping
        patience=20,
        
        # Аугментации 
        fliplr=0.5,
        flipud=0.0,
        degrees=10.0,                       
        translate=0.1,
        scale=0.5,
        hsv_h=0.015,
        hsv_s=0.7,
        hsv_v=0.4,
        
        # Отключаем остальные
        shear=0.0,
        perspective=0.0,
        mixup=0.0,
        copy_paste=0.0,
        mosaic=0.0,                          
        
        # Сохранение
        project="runs/detect",
        name="fiber_detection_v1",
        exist_ok=True,
        save=True,
        plots=True,
        verbose=True
    )

if __name__ == "__main__":
    main()