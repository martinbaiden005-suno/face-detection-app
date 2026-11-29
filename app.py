import os
import cv2
import numpy as np
import onnxruntime as ort
from flask import Flask, request, jsonify, render_template
import base64

app = Flask(__name__)

# Load ONNX model
ort_session = ort.InferenceSession("best.onnx")

def preprocess_image(img):
    img = cv2.resize(img, (640, 640))
    img = img.astype(np.float32) / 255.0
    img = np.transpose(img, (2, 0, 1))  # HWC to CHW
    img = np.expand_dims(img, axis=0)   # Add batch dimension
    return img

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

    img_bytes = file.read()
    nparr = np.frombuffer(img_bytes, np.uint8)
    img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    original_shape = img.shape[:2]

    input_tensor = preprocess_image(img)

    # Run inference
    inputs = {ort_session.get_inputs()[0].name: input_tensor}
    outputs = ort_session.run(None, inputs)

    detections = []
    predictions = outputs[0][0].T  # Shape (8400, 84)
    
    conf_threshold = float(request.form.get('confidence', 0.25))
    
    for pred in predictions:
        box = pred[:4]
        scores = pred[4:]
        class_id = np.argmax(scores)
        confidence = scores[class_id]
        
        if confidence > conf_threshold:
            x_center, y_center, w, h = box
            x1 = int((x_center - w/2) * original_shape[1] / 640)
            y1 = int((y_center - h/2) * original_shape[0] / 640)
            x2 = int((x_center + w/2) * original_shape[1] / 640)
            y2 = int((y_center + h/2) * original_shape[0] / 640)
            
            detections.append({
                'box': [x1, y1, x2, y2],
                'confidence': float(confidence),
                'label': 'face'
            })

    # Draw boxes
    for det in detections:
        x1, y1, x2, y2 = det['box']
        cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)

    _, buffer = cv2.imencode('.jpg', img)
    img_base64 = base64.b64encode(buffer).decode('utf-8')

    return jsonify({
        'detections': detections,
        'image': img_base64
    })

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)