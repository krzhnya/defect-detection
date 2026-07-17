from flask import Flask, render_template, request, jsonify, send_from_directory
from ultralytics import YOLO
import os
import cv2
from werkzeug.utils import secure_filename

app = Flask(__name__)

model = YOLO("../runs/detect/fiber_detection_v3/weights/best.pt")

UPLOAD_FOLDER = "static/uploads"
RESULT_FOLDER = "static/results"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(RESULT_FOLDER, exist_ok=True)

ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg', 'webp'}

def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/upload', methods=['POST'])
def upload():
    if 'image' not in request.files:
        return jsonify({"error": "Файл не передан"}), 400
    
    file = request.files['image']
    if file.filename == '':
        return jsonify({"error": "Файл не выбран"}), 400
    if not allowed_file(file.filename):
        return jsonify({"error": "Недопустимый формат файла"}), 400
    
    filename = secure_filename(file.filename)
    upload_path = os.path.join(UPLOAD_FOLDER, filename)
    file.save(upload_path)
    
    try:
        results = model.predict(
            source=upload_path, 
            save=False, 
            verbose=False,
            conf=0.1,      # Порог уверенности
            iou=0.45       # Порог подавления пересекающихся боксов
        )
    except Exception as e:
        return jsonify({"error": f"Ошибка модели: {str(e)}"}), 500
    
    result = results[0]
    img_with_boxes = result.plot()
    
    base, ext = os.path.splitext(filename)
    result_filename = f"{base}_result{ext}"
    result_path = os.path.join(RESULT_FOLDER, result_filename)
   
    cv2.imwrite(result_path, img_with_boxes)
    
    detections = []
    if result.boxes is not None:
        for box in result.boxes:
            cls_id = int(box.cls[0])
            label = model.names[cls_id]
            conf = float(box.conf[0])
            detections.append({"label": label, "confidence": conf})
    
    return jsonify({
        "original": filename,
        "result": result_filename,
        "original_url": f"/static/uploads/{filename}",
        "result_url": f"/static/results/{result_filename}",
        "detections": detections
    })
   

@app.route('/static/uploads/<filename>')
def uploaded_file(filename):
    return send_from_directory(UPLOAD_FOLDER, filename)

@app.route('/static/results/<filename>')
def result_file(filename):
    return send_from_directory(RESULT_FOLDER, filename)

if __name__ == '__main__':
    app.run(debug=True)