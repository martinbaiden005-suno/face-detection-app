import io
import ast
import base64
import numpy as np
import onnxruntime as ort
from PIL import Image, ImageDraw, ImageFont
from flask import Flask, request, jsonify, render_template

app = Flask(__name__)

# Load ONNX model
ort_session = ort.InferenceSession("best.onnx")

# Extract class names from the ONNX model metadata
meta = ort_session.get_modelmeta()
try:
    # Ultralytics stores class names in a dictionary string like "{0: 'Martin'}"
    class_names_dict = ast.literal_eval(meta.custom_metadata_map.get('names', "{0: 'Face'}"))
except Exception:
    class_names_dict = {0: 'Face'}

def preprocess_image(img):
    img_resized = img.resize((640, 640))
    img_np = np.array(img_resized).astype(np.float32) / 255.0
    img_np = np.transpose(img_np, (2, 0, 1))
    img_np = np.expand_dims(img_np, axis=0)
    return img_np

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
    img = Image.open(io.BytesIO(img_bytes)).convert('RGB')
    original_width, original_height = img.size

    input_tensor = preprocess_image(img)

    inputs = {ort_session.get_inputs()[0].name: input_tensor}
    outputs = ort_session.run(None, inputs)

    detections = []
    predictions = outputs[0][0].T  
    conf_threshold = float(request.form.get('confidence', 0.25))
    
    draw = ImageDraw.Draw(img)

    for pred in predictions:
        box = pred[:4]
        scores = pred[4:]
        class_id = int(np.argmax(scores))
        confidence = scores[class_id]
        
        if confidence > conf_threshold:
            x_center, y_center, w, h = box
            x1 = int((x_center - w/2) * original_width / 640)
            y1 = int((y_center - h/2) * original_height / 640)
            x2 = int((x_center + w/2) * original_width / 640)
            y2 = int((y_center + h/2) * original_height / 640)
            
            # Get the real name from the model (e.g., "Martin")
            label_name = class_names_dict.get(class_id, f"Class {class_id}")
            
            detections.append({
                'box': [x1, y1, x2, y2],
                'confidence': float(confidence),
                'label': label_name  # <--- Now sends "Martin" instead of "face"
            })
            
            # Draw box and text
            draw.rectangle([x1, y1, x2, y2], outline="green", width=3)
            draw.text((x1, max(0, y1 - 15)), label_name, fill="green")

    buffered = io.BytesIO()
    img.save(buffered, format="JPEG")
    img_base64 = base64.b64encode(buffered.getvalue()).decode('utf-8')

    return jsonify({
        'detections': detections,
        'image': img_base64
    })

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)