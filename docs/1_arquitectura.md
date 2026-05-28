# 1. Arquitectura del Sistema

**CIMAT Zacatecas · Dr. Hugo Mitre Hernández**  
**Repositorio:** josedeavila1/visual-emotion-analysis-cimat

---

## 1.1 Visión general

El sistema integra dos subsistemas que comparten la misma cámara web y producen un único archivo CSV de salida:

- **Subsistema A — Detección de emociones:** modelo MiniXception corriendo en Python/Flask que recibe frames del navegador, detecta el rostro y predice la emoción.
- **Subsistema B — Seguimiento ocular:** WebGazer.js corriendo en el navegador que estima hacia dónde mira el usuario en cada momento.

Ambos subsistemas se comunican mediante HTTP local. El resultado es un registro que cruza zona visual observada con emoción detectada en cada instante de tiempo.

```
Pregunta que responde el sistema:
¿Qué emoción experimenta el usuario mientras mira cada tipo de contenido?
```

---

## 1.2 Diagrama de arquitectura completa

![Arquitectura del Sistema](docs/Diagrama1.png)

---

## 1.3 Decisión de diseño — una sola cámara

### 1.3.1 El problema

El sistema original de Mitre tenía dos procesos separados:
- Flask capturaba la cámara con OpenCV en Python → puerto 5001
- WebGazer capturaba la cámara desde el navegador → puerto 5500

Cuando ambos corrían simultáneamente, el sistema operativo rechazaba el segundo intento de acceso a la cámara porque el hardware de video solo puede ser usado por un proceso a la vez.

### 1.3.2 La solución

Se invirtió el control de la cámara:

**Antes:**
```
Flask → OpenCV → cámara (bloqueada para el navegador)
WebGazer → cámara (error: recurso ocupado)
```

**Después:**
```
Navegador → getUserMedia() → cámara (única captura)
    │
    ├── stream completo → WebGazer (seguimiento ocular)
    └── frames 320×240 JPEG cada 500ms → Flask (detección emocional)
```

Flask ya no accede a la cámara directamente. Recibe frames del navegador mediante peticiones HTTP POST, los procesa con el modelo y devuelve el resultado como JSON.

---

## 1.4 Componentes del sistema

### 1.4.1 Backend — app.py

**Tecnología:** Python 3.13 · Flask 3.1 · TensorFlow 2.21 · OpenCV

Flask actúa como servidor HTTP y motor de inferencia. Se ejecuta con `python3 app.py` y queda escuchando en `localhost:5001`.

**A. Carga del modelo**

Al iniciar, Flask carga el modelo en memoria:

```python
model = tf.keras.models.load_model(
    "minixception_4clases_rafdb.keras",
    compile=False  # no necesita recompilar para inferencia
)
```

El modelo permanece en memoria durante toda la sesión. La carga tarda ~2 segundos en MacBook Air M2.

**B. Detector de rostro**

Se inicializa Haar Cascade una sola vez al arrancar:

```python
face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)
```

**C. Buffer de suavizado**

Se mantiene un buffer deslizante con las últimas 5 predicciones:

```python
from collections import deque
prediction_buffer = deque(maxlen=5)
```

**D. Endpoints HTTP**

| Endpoint | Método | Descripción |
|---|---|---|
| `/` | GET | Sirve index.html al navegador |
| `/process_frame` | POST | Recibe frame, devuelve emoción + coordenadas rostro |
| `/emotion` | GET | Devuelve última emoción detectada (para verificar conexión) |
| `/save_record` | POST | Guarda resumen cada 30 puntos en registro_emociones.csv (CSV secundario del servidor) |

**E. Respuesta JSON de `/process_frame`**

```json
{
  "emotion":    "happy",
  "confidence": 88.1,
  "probs": {
    "angry":    4.5,
    "happy":    88.1,
    "neutral":  5.8,
    "surprise": 1.6
  },
  "face": {
    "x": 0.28,
    "y": 0.05,
    "w": 0.44,
    "h": 0.68
  }
}
```

Las coordenadas en `face` están normalizadas en rango `[0.0, 1.0]` respecto al frame recibido (320×240 px). El navegador las multiplica por las dimensiones reales del canvas para dibujar el rectángulo en la posición correcta.

**F. CORS**

Se habilita CORS para permitir peticiones entre el frontend y el backend aunque corran en el mismo host:

```python
from flask_cors import CORS
CORS(app)
```

Sin CORS, el navegador bloquea las peticiones por política de seguridad de origen cruzado.

---

### 1.4.2 Frontend — index.html

**Tecnología:** HTML5 · CSS3 · JavaScript ES6 · WebGazer.js 3.3.0

Una sola página servida por Flask en `localhost:5001`. No depende de ningún framework frontend (React, Vue, etc.) — JavaScript puro.

**A. Acceso a la cámara**

```javascript
const stream = await navigator.mediaDevices.getUserMedia({
    video: { width: 640, height: 480, facingMode: 'user' },
    audio: false
});
```

`getUserMedia()` es una API nativa del navegador que solicita acceso al hardware de cámara. El navegador muestra un diálogo de permiso al usuario. Una vez concedido, `stream` contiene el flujo de video.

**B. Distribución del stream**

El mismo stream se pasa a dos consumidores:

```javascript
// Consumidor 1: WebGazer para seguimiento ocular
await webgazer.setGazeListener(...).begin();

// Consumidor 2: video element para captura de frames
this.videoEl = document.createElement('video');
this.videoEl.srcObject = stream;
```

**C. Envío de frames a Flask**

Cada 500ms se captura un frame del video y se envía a Flask:

```javascript
setInterval(async () => {
    // Dibujar frame en canvas auxiliar 320×240
    ctx.drawImage(video, 0, 0, 320, 240);
    // Codificar como JPEG base64
    const frameData = canvas.toDataURL('image/jpeg', 0.7);
    // Enviar a Flask
    const res  = await fetch('http://localhost:5001/process_frame', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ frame: frameData })
    });
    const data = await res.json();
    // Actualizar UI con la respuesta
    this.currentEmotion = data;
    this.updateEmotionUI(data);
}, 500);
```

El frame se reduce a 320×240 antes de enviarlo para reducir el tamaño del payload. `toDataURL('image/jpeg', 0.7)` comprime con calidad 70% — suficiente para detectar rostros sin desperdiciar ancho de banda.

**D. Visualización del rostro**

El rectángulo de detección se dibuja en un canvas HTML usando las coordenadas recibidas de Flask:

```javascript
drawFrame(ctx, canvas) {
    // 1. Dibujar el frame de video
    ctx.drawImage(this.videoEl, 0, 0, canvas.width, canvas.height);

    // 2. Dibujar puntos faciales de WebGazer
    const tracker = webgazer.getTracker();
    if (tracker?.getPositions) {
        const positions = tracker.getPositions();
        positions?.forEach(p => {
            ctx.beginPath();
            ctx.arc(p[0] * scaleX, p[1] * scaleY, 2, 0, Math.PI * 2);
            ctx.fill();
        });
    }

    // 3. Dibujar rectángulo de detección con color por emoción
    if (conf > 35 && this.currentEmotion.face) {
        const f = this.currentEmotion.face;
        // Convertir coordenadas normalizadas [0,1] a píxeles del canvas
        const x = f.x * canvas.width;
        const y = f.y * canvas.height;
        const w = f.w * canvas.width;
        const h = f.h * canvas.height;
        ctx.strokeRect(x, y, w, h);
    }
}
```

**E. Seguimiento ocular — WebGazer**

WebGazer estima las coordenadas de la mirada en cada frame. Las coordenadas brutas se suavizan con media móvil de 7 muestras antes de usarse:

```javascript
processGaze(rawX, rawY) {
    const { x, y } = this.smoothGaze(rawX, rawY);
    // Detectar qué celda está bajo la mirada
    const el   = document.elementFromPoint(x, y);
    const cell = el?.closest('.est-cell');
    if (cell) {
        this.currentZona = cell.getAttribute('data-zona');
    }
}
```

**F. Generación del CSV**

Al finalizar la sesión, el CSV se genera en el cliente con JavaScript y se descarga directamente sin pasar por el servidor:

```javascript
downloadCSV() {
    let csv = "timestamp,x,y,rawX,rawY,zona,emocion,confianza\n";
    this.gazeData.forEach(d => {
        csv += `${d.t},${d.x},${d.y},${d.rawX},${d.rawY},` +
               `${d.zona},${d.emocion},${d.confianza}\n`;
    });
    const blob = new Blob([csv], { type: 'text/csv' });
    const a    = document.createElement('a');
    a.href     = URL.createObjectURL(blob);
    a.download = `analisis_visual_emocional_${Date.now()}.csv`;
    a.click();
}
```

---

## 1.5 Flujo de datos completo

```
A. Usuario abre localhost:5001 en Chrome
   └── Flask sirve index.html

B. Usuario hace clic en "INICIAR CÁMARA"
   └── getUserMedia() → acceso a cámara concedido
       ├── stream → WebGazer (seguimiento ocular)
       └── stream → videoEl (captura de frames)

C. Cada 500ms:
   ├── canvas.drawImage(videoEl, 0, 0, 320, 240)
   ├── frameData = canvas.toDataURL('image/jpeg', 0.7)
   ├── POST /process_frame { frame: frameData }
   │       └── Flask recibe frame
   │           ├── base64 decode → array numpy (240, 320, 3)
   │           ├── Haar Cascade → coordenadas del rostro (x, y, w, h)
   │           ├── Recorte → face_bgr (h, w, 3)
   │           ├── BGR→Gris → (h, w)
   │           ├── CLAHE clipLimit=2.0 tileGridSize=(8,8) → (h, w)
   │           ├── resize 64×64 INTER_CUBIC → (64, 64)
   │           ├── ÷255.0 → float32 [0,1]
   │           ├── reshape → (1, 64, 64, 1)
   │           ├── MiniXception.predict() → (4,)
   │           ├── prediction_buffer.append() → buffer 5 frames
   │           ├── np.mean(buffer) → smooth_pred (4,)
   │           └── JSON { emotion, confidence, probs, face }
   │
   └── Navegador actualiza UI con JSON recibido
       ├── Barra de probabilidades por emoción
       ├── Rectángulo de detección sobre el canvas
       └── Etiqueta de emoción + confianza

D. WebGazer estima coordenadas de mirada en paralelo:
   ├── rawX, rawY → smoothGaze() → media móvil 7 muestras → x, y
   ├── elementFromPoint(x, y) → celda de la galería → zona
   └── gazeData.push({ t, x, y, rawX, rawY, zona, emocion, confianza })

E. Cada 30 puntos registrados (en paralelo):
   └── POST /save_record → Flask guarda resumen en registro_emociones.csv
       Formato: timestamp · zona · angry · happy · neutral · surprise · emocion · confianza

F. Usuario hace clic en "FINALIZAR Y DESCARGAR CSV"
   └── gazeData → string CSV → Blob → descarga automática en el navegador
       Este es el CSV principal — contiene TODOS los puntos con coordenadas completas

Nota — dos CSVs en el sistema:
│
├── CSV del navegador (principal)
│   analisis_visual_emocional_{timestamp}.csv
│   8 columnas · un registro por cada estimación de mirada
│   Generado por JavaScript · descargado por el usuario
│
└── CSV del servidor (secundario)
    registro_emociones.csv
    8 columnas · un registro cada 30 puntos de mirada
    Generado por Flask · guardado en la carpeta del proyecto
    Útil como respaldo si el usuario cierra el navegador sin descargar
```

---

## 1.6 Diagrama de flujo de uso

![Flujo de Uso](docs/Diagrama3.png)

---

## 1.7 Estructura de archivos

```
visual-emotion-analysis-cimat/
│
├── app.py                               # A. Servidor Flask + inferencia
├── minixception_4clases_rafdb.keras     # B. Modelo entrenado (198 KB)
├── registro_emociones.csv              # C. CSV servidor — generado automáticamente
│                                        #    en ejecución, NO incluido en el repo
│                                        #    Flask lo crea al iniciar si no existe
│                                        #    Guarda un resumen cada 30 puntos vía /save_record
│                                        #    Formato: timestamp · zona · probs · emoción · confianza
├── README.md                           # D. Descripción general del proyecto
│
├── templates/
│   └── index.html                      # E. Frontend — sistema completo integrado
│
└── docs/
    ├── 1_arquitectura.md               # F. Este documento
    ├── 2_modelo.md                     # G. Modelo y preprocesamiento
    ├── 3_metodologia.md                # H. Decisiones de diseño
    ├── 4_uso_del_sistema.md            # I. Instalación, uso y replicabilidad
    ├── Diagrama1.png                   # J. Arquitectura del sistema
    ├── Diagrama2.png                   # K. Pipeline de preprocesamiento
    ├── Diagrama3.png                   # L. Flujo de uso
    ├── Diagrama4.png                   # M. Arquitectura MiniXception
    ├── training_curves_4clases.png     # N. Curvas de entrenamiento
    └── confusion_matrix_4clases.png    # O. Matriz de confusión
```

---

## 1.8 Tecnologías utilizadas

| Tecnología | Versión | Rol en el sistema |
|---|---|---|
| Python | 3.13 | Lenguaje del backend |
| TensorFlow / Keras | 2.21 | Carga e inferencia del modelo |
| Flask | 3.1 | Servidor HTTP local |
| Flask-CORS | 5.0 | Permite peticiones cross-origin |
| OpenCV | 4.x | Decodificación de frames y Haar Cascade |
| NumPy | 2.x | Preprocesamiento y suavizado de predicciones |
| WebGazer.js | 3.3.0 | Seguimiento ocular en el navegador |
| JavaScript ES6 | — | Lógica del frontend |
| HTML5 Canvas API | — | Visualización de video y detección |
| Google Colab GPU T4 | — | Entrenamiento del modelo |
| RAF-DB | — | Dataset de entrenamiento |
