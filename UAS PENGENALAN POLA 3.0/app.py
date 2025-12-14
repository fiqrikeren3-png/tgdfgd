
from flask import Flask, request, render_template_string
import joblib
import cv2
import numpy as np
from preprocessing_glcm import preprocess_image

app = Flask(__name__)
MODEL_PATH = "glcm_svm_model.joblib"

HTML = '''
<!DOCTYPE html>
<html lang="id">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Klasifikasi Tekstur Permukaan</title>
    <link href="https://fonts.googleapis.com/css2?family=Roboto:wght@400;500;700&display=swap" rel="stylesheet">
    <style>
        body {
            font-family: 'Roboto', sans-serif;
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            color: #333;
            margin: 0;
            padding: 20px;
            display: flex;
            flex-direction: column;
            align-items: center;
            min-height: 100vh;
        }
        .container {
            background: rgba(255, 255, 255, 0.9);
            border-radius: 10px;
            padding: 30px;
            box-shadow: 0 4px 20px rgba(0, 0, 0, 0.1);
            max-width: 600px;
            width: 100%;
            text-align: center;
        }
        h2 {
            color: #4a4a4a;
            margin-bottom: 20px;
        }
        form {
            margin-bottom: 20px;
        }
        label {
            display: block;
            margin-bottom: 10px;
            font-weight: 500;
        }
        input[type="file"] {
            margin-bottom: 15px;
            padding: 10px;
            border: 2px solid #ddd;
            border-radius: 5px;
            width: 100%;
            box-sizing: border-box;
        }
        button {
            background: #667eea;
            color: white;
            border: none;
            padding: 12px 30px;
            border-radius: 5px;
            cursor: pointer;
            font-size: 16px;
            transition: background 0.3s;
        }
        button:hover {
            background: #5a6fd8;
        }
        hr {
            border: none;
            height: 1px;
            background: #ddd;
            margin: 20px 0;
        }
        h4 {
            color: #4a4a4a;
            margin-bottom: 10px;
        }
        img {
            max-width: 100%;
            height: auto;
            border-radius: 5px;
            margin-bottom: 15px;
        }
        h3 {
            color: #333;
        }
        p {
            font-size: 18px;
            margin-bottom: 15px;
        }
        ul {
            list-style: none;
            padding: 0;
        }
        li {
            background: #f9f9f9;
            margin: 5px 0;
            padding: 10px;
            border-radius: 5px;
        }
        @media (max-width: 768px) {
            .container {
                padding: 20px;
            }
            button {
                width: 100%;
            }
        }
    </style>
</head>
<body>
    <div class="container">
        <h2>Klasifikasi Tekstur (Kayu, Kain, Metal)</h2>
        <form method="POST" enctype="multipart/form-data">
            <label>Masukkan Gambar Tekstur:</label>
            <input type="file" name="file" multiple required>
            <button type="submit">Klasifikasi</button>
        </form>
        {% if img_datas %}
            <hr>
            <h4>Gambar yang diupload:</h4>
            {% for img in img_datas %}
                <img src="data:image/jpeg;base64,{{ img }}" alt="Uploaded Image" style="max-width:150px; margin:5px;" />
            {% endfor %}
        {% endif %}
        {% if gabungan %}
            <hr>
            <h3>Hasil Prediksi & Persentase Tiap Gambar:</h3>
            {% for item in gabungan %}
                <div style="margin-bottom:20px; padding:10px; border:1px solid #eee; border-radius:8px; background:#fafafa;">
                    <img src="data:image/jpeg;base64,{{ item.img }}" alt="Uploaded Image" style="max-width:120px; margin-bottom:8px;" />
                    <div><b>Prediksi:</b> {{ item.prediksi }}</div>
                    <div><b>Persentase:</b></div>
                    <ul style="margin:0;">
                        {% for k, v in item.proba.items() %}
                            <li>{{ k }} : {{ '%.2f'|format(v) if v is not none else 'N/A' }}%</li>
                        {% endfor %}
                    </ul>
                </div>
            {% endfor %}
        {% endif %}
        {% if error_msg %}
            <p style="color:red"><b>{{ error_msg }}</b></p>
        {% endif %}
    </div>
</body>
</html>
'''

@app.route('/', methods=['GET', 'POST'])
def index():
    predictions = []
    img_datas = []
    proba_list = []
    error_msg = None
    if request.method == 'POST' and 'file' in request.files:
        files = request.files.getlist('file')
        try:
            model_pack = joblib.load(MODEL_PATH)
            model = model_pack["model"]
            scaler = model_pack.get("scaler")
            label_encoder = model_pack.get("label_encoder")
            # Ambil urutan label dari label_encoder agar output selalu konsisten
            if label_encoder:
                classes = list(label_encoder.classes_)
            else:
                classes = list(model_pack["classes"])
            class_count = {label_encoder.inverse_transform([i])[0] if label_encoder else classes[i]: 0 for i in range(len(classes))}
            for idx, file in enumerate(files):
                filepath = f'temp_upload_{idx}.jpg'
                file.save(filepath)
                features = preprocess_image(filepath)
                features = np.array([features])
                if scaler:
                    features = scaler.transform(features)
                if hasattr(model, "predict_proba"):
                    proba = model.predict_proba(features)[0]
                    pred_encoded = np.argmax(proba)
                    if label_encoder:
                        pred_label = label_encoder.inverse_transform([pred_encoded])[0]
                    else:
                        pred_label = classes[pred_encoded]
                    predictions.append(pred_label)
                    proba_dict = {classes[i]: float(proba[i]*100) for i in range(len(classes))}
                    proba_list.append(proba_dict)
                else:
                    pred_encoded = model.predict(features)[0]
                    if label_encoder:
                        pred_label = label_encoder.inverse_transform([pred_encoded])[0]
                    else:
                        pred_label = classes[pred_encoded]
                    predictions.append(pred_label)
                    proba_dict = {c: None for c in classes}
                    proba_list.append(proba_dict)
                # Encode gambar untuk preview
                import base64
                with open(filepath, "rb") as img_f:
                    img_datas.append(base64.b64encode(img_f.read()).decode("utf-8"))
            total = len(files)
            percent_dict = {k: f"{(v/total)*100:.2f}%" for k, v in class_count.items()}
        except Exception as e:
            error_msg = f"Error processing images: {str(e)}"
    gabungan = []
    if predictions and img_datas and 'proba_list' in locals():
        for i in range(len(predictions)):
            gabungan.append({
                'prediksi': predictions[i],
                'proba': proba_list[i] if 'proba_list' in locals() else None,
                'img': img_datas[i]
            })
    return render_template_string(HTML, gabungan=gabungan, error_msg=error_msg)

if __name__ == '__main__':
    app.run(debug=True)
