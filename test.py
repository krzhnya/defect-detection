# -*- coding: utf-8 -*-

from ultralytics import YOLO
import cv2

# Загружаем предобученную модель
model = YOLO("yolov8n.pt")

# Тест на одной картинке (можно скачать любую с интернета)
results = model("https://ultralytics.com/images/bus.jpg")

# Сохраняем результат
results[0].save("test_result.jpg")

print("Тест успешно выполнен! Изображение сохранено как test_result.jpg")
