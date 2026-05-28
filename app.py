import tensorflow as tf
import numpy as np
import csv
import os
import cv2
import base64
from datetime import datetime
from collections import deque
from flask import Flask, render_template, request, jsonify
from flask_cors import CORS

# ==============================
# FLASK APP
# ==============================

app = Flask(__name__)
CORS(app)

# ==============================
# CARGAR MODELO — MiniXception 4 clases
# Entrenado con RAF-DB: 9,291 imágenes
# Accuracy: 88.12% en validación
# El servidor NO abre la cámara — la cámara la maneja el navegador
# Flask solo recibe frames, procesa y responde
# ==============================

model = tf.keras.models.load_model("minixception_4clases_rafdb.keras", compile=False)
print("✅ Modelo cargado: MiniXception — RAF-DB 4 clases (88.12%)")

CLASS_NAMES = ["angry", "happy", "neutral", "surprise"]

# CLAHE — mismos parámetros que en entrenamiento
clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))

# Suavizado — buffer de últimas 5 predicciones
BUFFER_SIZE = 5
prediction_buffer = deque(maxlen=BUFFER_SIZE)

# Estado global — última emoción detectada
current_emotion = {
    "emotion":    "neutral",
    "confidence": 0.0,
    "probs":      {"angry": 0.0, "happy": 0.0, "neutral": 0.0, "surprise": 0.0}
}

# ==============================
# PREPROCESAMIENTO
# Pipeline idéntico al entrenamiento:
# BGR → gris → CLAHE → 64x64 → /255.0 → (1,64,64,1)
# ==============================

def preprocess_face(face_bgr):
    gray = cv2.cvtColor(face_bgr, cv2.COLOR_BGR2GRAY)
    gray = clahe.apply(gray)
    gray = cv2.resize(gray, (64, 64), interpolation=cv2.INTER_CUBIC)
    gray = gray.astype(np.float32) / 255.0
    return np.expand_dims(gray, axis=(0, -1))

# Detector de rostro Haar Cascade
face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)

# ==============================
# CSV
# ==============================

CSV_FILE = "registro_emociones.csv"
if not os.path.exists(CSV_FILE):
    with open(CSV_FILE, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([
            "timestamp", "zona",
            "angry", "happy", "neutral", "surprise",
            "emocion_dominante", "confianza"
        ])

# ==============================
# RUTAS
# ==============================

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/process_frame', methods=['POST'])
def process_frame():
    """
    Recibe un frame del navegador en base64,
    detecta rostro, predice emoción y devuelve JSON.
    El navegador manda: { "frame": "data:image/jpeg;base64,..." }
    """
    global current_emotion

    try:
        data     = request.get_json()
        img_data = data['frame'].split(',')[1]  # quitar "data:image/jpeg;base64,"
        img_bytes = base64.b64decode(img_data)
        img_array = np.frombuffer(img_bytes, dtype=np.uint8)
        frame     = cv2.imdecode(img_array, cv2.IMREAD_COLOR)

        if frame is None:
            return jsonify(current_emotion)

        # Detectar rostro
        gray  = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5)

        if len(faces) == 0:
            return jsonify(current_emotion)

        # Tomar el rostro más grande
        x, y, w, h = max(faces, key=lambda f: f[2] * f[3])
        face_bgr    = frame[y:y+h, x:x+w]
        face_input  = preprocess_face(face_bgr)

        # Predicción
        raw_pred = model.predict(face_input, verbose=0)[0]
        prediction_buffer.append(raw_pred)
        smooth_pred = np.mean(prediction_buffer, axis=0)

        emotion_idx = int(np.argmax(smooth_pred))
        confidence  = float(np.max(smooth_pred))
        emotion     = CLASS_NAMES[emotion_idx] if confidence >= 0.40 else "neutral"

        # Normalizar coordenadas del rostro respecto al frame recibido (320x240)
        # El navegador las escalará al canvas real
        current_emotion = {
            "emotion":    emotion,
            "confidence": round(confidence * 100, 1),
            "probs": {
                name: round(float(smooth_pred[i]) * 100, 1)
                for i, name in enumerate(CLASS_NAMES)
            },
            "face": {
                "x": round(x / frame.shape[1], 4),
                "y": round(y / frame.shape[0], 4),
                "w": round(w / frame.shape[1], 4),
                "h": round(h / frame.shape[0], 4)
            }
        }

        return jsonify(current_emotion)

    except Exception as e:
        print(f"Error procesando frame: {e}")
        return jsonify(current_emotion)


@app.route('/emotion')
def emotion():
    """Devuelve la última emoción detectada (para polling rápido)"""
    return jsonify(current_emotion)


@app.route('/save_record', methods=['POST'])
def save_record():
    """Guarda un registro en el CSV cuando el eyetracking detecta una zona"""
    try:
        data      = request.get_json()
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        zona      = data.get('zona', 'N/A')
        probs     = current_emotion.get('probs', {})

        with open(CSV_FILE, "a", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow([
                timestamp, zona,
                probs.get('angry',   0),
                probs.get('happy',   0),
                probs.get('neutral', 0),
                probs.get('surprise',0),
                current_emotion.get('emotion',    'neutral'),
                current_emotion.get('confidence', 0)
            ])

        return jsonify({"ok": True})
    except Exception as e:
        return jsonify({"ok": False, "error": str(e)})


# ==============================
# ARRANCAR SERVIDOR
# ==============================

if __name__ == '__main__':
    print("\n🚀 Servidor iniciado — la cámara la maneja el navegador")
    print("📱 Abre: http://localhost:5001")
    print("Presiona Ctrl+C para detener\n")
    app.run(host='0.0.0.0', port=5001, debug=False)
