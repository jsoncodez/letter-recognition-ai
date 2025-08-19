from flask import Flask, request, render_template, redirect, url_for
import os
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
import numpy as np
from werkzeug.utils import secure_filename
import base64
from io import BytesIO
from PIL import Image


template_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'templates'))
static_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'static'))

app = Flask(__name__, template_folder=template_dir, static_folder=static_dir)
app.config['UPLOAD_FOLDER'] = os.path.join(static_dir, 'uploads')
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)


model = load_model(os.path.join(os.path.dirname(__file__), '..', 'handwriting_model.h5'))
labels_map = [str(i) for i in range(10)] + [chr(i) for i in range(65, 91)]



@app.route('/')
def index():
    return render_template('index.html')


@app.route('/predict', methods=['POST'])
def predict():
    if 'file' not in request.files:
        return redirect(url_for('index'))

    file = request.files['file']
    if file.filename == '':
        return redirect(url_for('index'))

    filename = secure_filename(file.filename)
    filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
    file.save(filepath)


    img = image.load_img(filepath, color_mode='grayscale', target_size=(28, 28))
    img_array = image.img_to_array(img)
    img_array = np.transpose(img_array, (1, 0, 2))
    img_array = np.flip(img_array, axis=1)
    img_array = img_array.reshape(1, 28, 28, 1) / 255.0

    pred = model.predict(img_array)
    pred_index = np.argmax(pred)
    predicted_letter = labels_map[pred_index]
    confidence = pred[0][pred_index]

    return render_template(
        'result.html',
        prediction=predicted_letter,
        confidence=f"{confidence * 100:.2f}%",
        filename=filename
    )


@app.route('/predict_canvas', methods=['POST'])
def predict_canvas():
    data = request.get_json()
    img_data = data['image'].split(',')[1]
    img_bytes = base64.b64decode(img_data)
    img = Image.open(BytesIO(img_bytes)).convert('L')
    img = img.resize((28, 28))

    img_array = np.array(img)
    img_array = np.transpose(img_array, (1, 0))
    img_array = np.flip(img_array, axis=1)
    img_array = img_array.reshape(1, 28, 28, 1) / 255.0

    pred = model.predict(img_array)
    pred_index = np.argmax(pred)
    predicted_letter = labels_map[pred_index]
    confidence = pred[0][pred_index]

    return {'prediction': predicted_letter, 'confidence': f"{confidence * 100:.2f}%"}


if __name__ == '__main__':
    app.run(debug=True)
