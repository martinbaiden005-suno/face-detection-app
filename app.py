import base64
from flask import Flask, request, jsonify, render_template
from ultralytics import YOLO
import cv2
import numpy as np

app = Flask(__name__)

# Load your trained model ONCE when the app starts
model = YOLO('best.pt')

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    if 'file' not in request.files:
        return jsonify({'error': 'No file uploaded'}), 400

    file = request.files['file']
    if file.filename == '':
        return jsonify({'error': 'No selected file'}), 400

    # Read image
    img_bytes = file.read()
    nparr = np.frombuffer(img_bytes, np.uint8)
    img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

    # Run YOLO
        # Get confidence from frontend, default to 0.25 if not provided
    conf_threshold = float(request.form.get('confidence', 0.25))
    results = model(img, conf=conf_threshold)
    # Collect detections
    detections = []
    for result in results:
        if result.boxes is not None:
            for box in result.boxes:
                x1, y1, x2, y2 = box.xyxy[0].tolist()
                conf = box.conf[0].item()
                cls = int(box.cls[0].item())
                detections.append({
                    'box': [x1, y1, x2, y2],
                    'confidence': conf,
                    'label': model.names[cls]
                })

    # Draw boxes on image and return as base64
    annotated = results[0].plot()
    _, buffer = cv2.imencode('.jpg', annotated)
    img_base64 = base64.b64encode(buffer).decode('utf-8')

    return jsonify({
        'detections': detections,
        'image': img_base64
    })

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)