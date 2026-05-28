# 4. Uso del Sistema

**CIMAT Zacatecas · Dr. Hugo Mitre Hernández**  
**Repositorio:** josedeavila1/visual-emotion-analysis-cimat

---

## 4.1 Requisitos del sistema

### 4.1.1 Hardware

| Componente | Mínimo | Recomendado |
|---|---|---|
| Procesador | Intel Core i5 / Apple M1 | Intel Core i7 / Apple M2 |
| RAM | 4 GB | 8 GB |
| Cámara web | 720p | 1080p |
| Conexión a internet | Requerida al inicio | — |

La conexión a internet solo se necesita al abrir la aplicación para cargar WebGazer.js y las imágenes de la galería desde URLs externas. Una vez cargada, el sistema funciona localmente.

### 4.1.2 Software

| Paquete | Versión utilizada | Instalación |
|---|---|---|
| Python | 3.13 | python.org |
| tensorflow | 2.21.0 | pip3 install tensorflow |
| flask | 3.1.3 | pip3 install flask |
| flask-cors | 5.0.1 | pip3 install flask-cors |
| opencv-python | 4.x | pip3 install opencv-python |
| numpy | 2.x | pip3 install numpy |
| Google Chrome | Cualquier versión reciente | chrome.google.com |

**¿Por qué Chrome?** WebGazer.js tiene mejor compatibilidad con Chrome que con otros navegadores. En Safari el acceso a la cámara tiene restricciones adicionales que pueden interferir con WebGazer.

---

## 4.2 Instalación

### 4.2.1 Clonar el repositorio

```bash
# A. Abrir la terminal
# B. Navegar a la carpeta donde se quiere instalar el proyecto
cd ~/Desktop

# C. Clonar el repositorio
git clone https://github.com/josedeavila1/visual-emotion-analysis-cimat.git

# D. Entrar a la carpeta del proyecto
cd visual-emotion-analysis-cimat
```

Si no tienes Git instalado:
```bash
# En macOS (instala Xcode Command Line Tools que incluye Git)
xcode-select --install

# Verificar instalación
git --version
```

### 4.2.2 Instalar dependencias

```bash
# Instalar todos los paquetes necesarios
pip3 install tensorflow flask flask-cors opencv-python numpy
```

La instalación de TensorFlow puede tardar varios minutos — descarga aproximadamente 500 MB.

### 4.2.3 Verificar la estructura del repositorio

Después de clonar, la carpeta debe verse así:

```
visual-emotion-analysis-cimat/
├── app.py                               ← servidor Flask
├── minixception_4clases_rafdb.keras     ← modelo entrenado (198 KB)
├── README.md
├── templates/
│   └── index.html                       ← frontend del sistema
└── docs/
    ├── Diagrama1.png
    ├── Diagrama2.png
    ├── Diagrama3.png
    ├── Diagrama4.png
    ├── training_curves_4clases.png
    └── confusion_matrix_4clases.png
```

Si `minixception_4clases_rafdb.keras` no está presente, el servidor no iniciará.

---

## 4.3 Ejecución del sistema

### 4.3.1 Iniciar el servidor

```bash
# A. Abrir la terminal
# B. Navegar a la carpeta del proyecto
cd ~/Desktop/visual-emotion-analysis-cimat

# C. Iniciar el servidor Flask
python3 app.py
```

La terminal debe mostrar exactamente esto:

```
✅ Modelo cargado: MiniXception — RAF-DB 4 clases (88.12%)
🚀 Servidor iniciado — la cámara la maneja el navegador
📱 Abre: http://localhost:5001
Presiona Ctrl+C para detener

 * Serving Flask app 'app'
 * Running on http://127.0.0.1:5001
```

### 4.3.2 Problema: puerto ocupado

En macOS, el puerto 5001 puede estar ocupado por AirPlay Receiver. Si aparece el error `Address already in use`:

**Solución A — Desactivar AirPlay Receiver:**
```
Configuración del sistema → General → AirDrop y Handoff
→ Desactivar "Receptor AirPlay"
```

**Solución B — Cambiar el puerto en app.py:**
Abrir `app.py` y modificar la última línea:
```python
# Cambiar 5001 por cualquier otro puerto disponible, ej. 5002
app.run(host='0.0.0.0', port=5002, debug=False)
```
Luego abrir Chrome en `http://localhost:5002`

### 4.3.3 Abrir la aplicación

```
Abrir Google Chrome
Navegar a: http://localhost:5001
```

El indicador en el header debe mostrar un **punto verde** con "Modelo activo · MiniXception 88%". Si el punto es gris, el servidor no está corriendo.

### 4.3.4 Detener el sistema

```bash
# En la terminal donde corre app.py
Ctrl + C
```

Esto detiene el servidor Flask, libera el puerto y cierra la conexión con el modelo. La cámara se libera automáticamente cuando se cierra el navegador o se recarga la página.

---

## 4.4 Flujo de uso detallado

### 4.4.1 Iniciar la cámara

A. Hacer clic en el botón **"1. INICIAR CÁMARA"** en la parte inferior del panel izquierdo.

B. El navegador mostrará un diálogo solicitando permiso para acceder a la cámara. Hacer clic en **"Permitir"**.

C. El video de la cámara aparecerá en el panel izquierdo. Simultáneamente:
   - Flask comenzará a recibir frames cada 500ms vía POST a `/process_frame`
   - El modelo comenzará a predecir la emoción en cada frame
   - Las barras de distribución emocional se actualizarán en tiempo real
   - Un rectángulo de color aparecerá sobre el rostro detectado

Los colores del rectángulo indican la emoción dominante:
- 🔴 Rojo `#ff4444` → Enojo
- 🟢 Verde `#00cc44` → Felicidad
- ⬜ Plateado `#b0b8c0` → Neutral
- 🟠 Naranja `#ff8c00` → Sorpresa

### 4.4.2 Calibración del seguimiento ocular

La calibración es necesaria para que WebGazer aprenda la relación entre la posición de los ojos y el punto de la pantalla que se está mirando.

A. Hacer clic en **"2. COMENZAR CALIBRACIÓN"**.

B. Aparecerán 9 puntos guinda distribuidos en una cuadrícula 3×3 sobre la pantalla:
```
[1] [2] [3]
[4] [5] [6]
[7] [8] [9]
```

C. Para cada punto:
   1. Mirar fijamente el punto
   2. Hacer clic sobre él **5 veces** sin apartar la mirada
   3. El punto se oscurece gradualmente con cada clic
   4. Al completar 5 clics, el punto se vuelve gris y se avanza al siguiente

D. El progreso se muestra en el centro de la pantalla: "N / 9 puntos"

E. Al completar los 9 puntos, la calibración termina automáticamente y la galería de estímulos aparece.

**Recomendaciones para mejor calibración:**
- Buena iluminación frontal en el rostro
- Mantener la cabeza relativamente estática
- Mirar cada punto antes de hacer clic, no el cursor
- Sentarse a una distancia de 50-70 cm de la pantalla

### 4.4.3 Evaluación visual

La galería muestra 6 celdas en formato 3×2. El sistema registra automáticamente la zona observada y la emoción detectada en cada momento.

| Posición | Contenido | Zona registrada en CSV |
|---|---|---|
| Fila 1, Col 1 | Imagen estática — perro | `Imagen_Perro` |
| Fila 1, Col 2 | Texto descriptivo | `Texto_Cerebro` |
| Fila 1, Col 3 | Imagen estática — paisaje | `Imagen_Ciudad` |
| Fila 2, Col 1 | GIF animado — gato | `GIF_Animado` |
| Fila 2, Col 2 | Imagen estática — naturaleza | `Imagen_Naturaleza` |
| Fila 2, Col 3 | Imagen estática — tecnología | `Imagen_Tecno` |

La celda que se está mirando se resalta con un borde guinda de 3px.

### 4.4.4 Descargar el CSV

A. Cuando se termine la observación, hacer clic en **"FINALIZAR Y DESCARGAR CSV"** en la barra superior de la galería.

B. Se descarga automáticamente un archivo con nombre:
```
analisis_visual_emocional_{timestamp}.csv
```

C. El archivo contiene todos los puntos registrados durante la sesión con sus zonas y emociones correspondientes.

---

## 4.5 Formato del CSV de salida

```csv
timestamp,x,y,rawX,rawY,zona,emocion,confianza
1779756444742,1330,92,1330,92,Imagen_Perro,neutral,92.3
1779756444783,1322,95,1315,97,Imagen_Perro,neutral,92.3
1779756508246,1490,127,1447,125,Imagen_Ciudad,neutral,80.7
```

| Campo | Tipo | Descripción |
|---|---|---|
| `timestamp` | entero (ms) | Marca de tiempo Unix en milisegundos |
| `x` | entero (px) | Coordenada horizontal suavizada — media móvil 7 muestras |
| `y` | entero (px) | Coordenada vertical suavizada |
| `rawX` | entero (px) | Coordenada horizontal cruda de WebGazer sin suavizar |
| `rawY` | entero (px) | Coordenada vertical cruda de WebGazer sin suavizar |
| `zona` | string | Celda visual observada en ese instante |
| `emocion` | string | Emoción dominante: `angry`, `happy`, `neutral`, `surprise` |
| `confianza` | float (%) | Porcentaje de confianza de la predicción (0.0 - 100.0) |

Los primeros registros tendrán `zona = N/A` — corresponden al período entre que WebGazer inicia y la calibración se completa. Estos se filtran en análisis posteriores.

---

## 4.6 Preparar el dataset desde cero

Esta sección permite reproducir el preprocesamiento de RAF-DB exactamente como se hizo para el entrenamiento.

### 4.6.1 Obtener RAF-DB

RAF-DB está disponible en Kaggle. Descargar el archivo `archive.zip` que contiene la estructura:

```
DATASET/
├── train/
│   ├── 1/  (surprise: 1290 imágenes)
│   ├── 2/  (fear: 281 imágenes)      ← no se usa
│   ├── 3/  (disgust: 717 imágenes)   ← no se usa
│   ├── 4/  (happy: 4772 imágenes)
│   ├── 5/  (sad: 1982 imágenes)      ← no se usa
│   ├── 6/  (angry: 705 imágenes)
│   └── 7/  (neutral: 2524 imágenes)
└── test/
    └── (misma estructura)
```

### 4.6.2 Ejecutar el preprocesamiento en Google Colab

A. Abrir Google Colab: [colab.research.google.com](https://colab.research.google.com)

B. Crear un nuevo notebook y ejecutar las siguientes celdas:

**Celda 1 — Subir el ZIP:**
```python
from google.colab import files
uploaded = files.upload()  # seleccionar archive.zip
```

**Celda 2 — Descomprimir:**
```python
import zipfile
with zipfile.ZipFile('archive.zip', 'r') as z:
    z.extractall('raw_rafdb')
```

**Celda 3 — Preprocesar solo las 4 clases:**
```python
import cv2, os
from PIL import Image

# Mapeo oficial RAF-DB: número → emoción
# Solo se procesan las 4 clases seleccionadas
CLASES = {
    '1': 'surprise',
    '4': 'happy',
    '6': 'angry',
    '7': 'neutral'
}

IMG_SIZE   = 64
INPUT_DIR  = 'raw_rafdb/DATASET'
OUTPUT_DIR = 'dataset_4clases'

# CLAHE con los mismos parámetros que en inferencia
clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))

for split in ['train', 'test']:
    for num, nombre in CLASES.items():
        os.makedirs(f'{OUTPUT_DIR}/{split}/{nombre}', exist_ok=True)
        carpeta = f'{INPUT_DIR}/{split}/{num}'
        for archivo in os.listdir(carpeta):
            img  = cv2.imread(f'{carpeta}/{archivo}')
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            gray = clahe.apply(gray)
            gray = cv2.resize(gray, (IMG_SIZE, IMG_SIZE),
                              interpolation=cv2.INTER_CUBIC)
            Image.fromarray(gray).save(
                f'{OUTPUT_DIR}/{split}/{nombre}/{archivo.replace(".jpg",".png")}',
                format='PNG'
            )
        print(f'{split}/{nombre}: listo')
```

**Celda 4 — Comprimir y descargar:**
```python
import shutil
from google.colab import files
shutil.make_archive('dataset_4clases', 'zip', '.', 'dataset_4clases')
files.download('dataset_4clases.zip')
```

---

## 4.7 Entrenar el modelo

### 4.7.1 Entorno de entrenamiento

El entrenamiento se realizó en **Google Colab con GPU T4**. Para reproducirlo:

A. Abrir Colab y cambiar el tipo de entorno de ejecución:
```
Entorno de ejecución → Cambiar tipo de entorno → GPU (T4)
```

B. Subir `dataset_4clases.zip` al entorno de Colab.

### 4.7.2 Código completo de entrenamiento

```python
import tensorflow as tf
import numpy as np
from tensorflow.keras import layers, Model, Input
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau
from sklearn.utils.class_weight import compute_class_weight
import zipfile, os

# ── 1. DESCOMPRIMIR DATASET ──────────────────────────────────────────────────
with zipfile.ZipFile('dataset_4clases.zip', 'r') as z:
    z.extractall('.')

# ── 2. GENERADORES DE DATOS ──────────────────────────────────────────────────
IMG_SIZE   = 64
BATCH_SIZE = 32

train_datagen = ImageDataGenerator(
    rescale=1./255,
    rotation_range=15,
    width_shift_range=0.1,
    height_shift_range=0.1,
    horizontal_flip=True,
    brightness_range=[0.8, 1.2],
    zoom_range=0.1
)
val_datagen = ImageDataGenerator(rescale=1./255)

train_gen = train_datagen.flow_from_directory(
    'dataset_4clases/train',
    target_size=(IMG_SIZE, IMG_SIZE),
    color_mode='grayscale',
    batch_size=BATCH_SIZE,
    class_mode='categorical',
    shuffle=True
)
val_gen = val_datagen.flow_from_directory(
    'dataset_4clases/test',
    target_size=(IMG_SIZE, IMG_SIZE),
    color_mode='grayscale',
    batch_size=BATCH_SIZE,
    class_mode='categorical',
    shuffle=False
)

CLASS_NAMES = list(train_gen.class_indices.keys())
print('Clases:', CLASS_NAMES)
# Esperado: ['angry', 'happy', 'neutral', 'surprise']

# ── 3. CLASS WEIGHTS ─────────────────────────────────────────────────────────
labels      = train_gen.classes
weights_raw = compute_class_weight('balanced',
                                    classes=np.unique(labels), y=labels)
class_weights = {i: min(float(w), 2.0) for i, w in enumerate(weights_raw)}
print('Class weights:', class_weights)

# ── 4. ARQUITECTURA MINIXCEPTION ─────────────────────────────────────────────
def bloque_residual(x, filtros):
    residual = layers.Conv2D(filtros, 1, strides=2,
                              padding='same', use_bias=False)(x)
    residual = layers.BatchNormalization()(residual)

    x = layers.SeparableConv2D(filtros, 3, padding='same', use_bias=False)(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation('relu')(x)
    x = layers.SeparableConv2D(filtros, 3, padding='same', use_bias=False)(x)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPooling2D(3, strides=2, padding='same')(x)
    x = layers.add([x, residual])
    return x

def build_minixception(input_shape=(64, 64, 1), num_classes=4):
    inputs = Input(shape=input_shape)

    x = layers.Conv2D(8, 3, padding='same', use_bias=False)(inputs)
    x = layers.BatchNormalization()(x)
    x = layers.Activation('relu')(x)
    x = layers.Conv2D(8, 3, padding='same', use_bias=False)(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation('relu')(x)

    for filtros in [16, 32, 64, 128]:
        x = bloque_residual(x, filtros)

    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.6)(x)
    outputs = layers.Dense(num_classes, activation='softmax')(x)

    return Model(inputs, outputs, name='MiniXception_4clases')

model = build_minixception()
model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
    loss='categorical_crossentropy',
    metrics=['accuracy']
)
print(f'Parámetros: {model.count_params():,}')

# ── 5. CALLBACKS ─────────────────────────────────────────────────────────────
callbacks = [
    EarlyStopping(monitor='val_accuracy', patience=10,
                   restore_best_weights=True, verbose=1),
    ModelCheckpoint('minixception_4clases_rafdb.keras',
                     monitor='val_accuracy', save_best_only=True, verbose=1),
    ReduceLROnPlateau(monitor='val_accuracy', factor=0.5,
                       patience=5, min_lr=1e-6, verbose=1)
]

# ── 6. ENTRENAR ──────────────────────────────────────────────────────────────
history = model.fit(
    train_gen,
    epochs=100,
    validation_data=val_gen,
    class_weight=class_weights,
    callbacks=callbacks,
    verbose=1
)

best_acc = max(history.history['val_accuracy'])
print(f'\nMejor val_accuracy: {best_acc:.4f} ({best_acc*100:.2f}%)')

# ── 7. DESCARGAR MODELO ──────────────────────────────────────────────────────
from google.colab import files
files.download('minixception_4clases_rafdb.keras')
```

### 4.7.3 Tiempo esperado de entrenamiento

| Entorno | Tiempo aproximado |
|---|---|
| Google Colab GPU T4 | 2 - 3 horas |
| MacBook Air M2 | 8 - 12 horas |
| CPU sin GPU | 15+ horas |

---

## 4.8 Limitaciones del sistema

### 4.8.1 Limitaciones del modelo de emociones

**A. Dependencia de la iluminación**
A pesar de CLAHE, iluminación muy deficiente o luz directa muy intensa puede degradar la detección del rostro con Haar Cascade. Si Haar Cascade no detecta el rostro, el modelo no produce predicción.

**B. Ángulo frontal requerido**
Haar Cascade `haarcascade_frontalface_default.xml` fue entrenado para rostros frontales. Rostros de perfil o con inclinación mayor a ~30° no se detectan correctamente.

**C. Un solo rostro por frame**
El sistema toma el rostro de mayor área cuando hay múltiples personas. No está diseñado para análisis multi-persona simultáneo.

**D. Latencia de 500ms**
Los frames se envían a Flask cada 500ms. La emoción mostrada tiene un retraso máximo de 500ms respecto al momento real. Expresiones muy breves pueden no ser capturadas.

**E. Clases limitadas**
El modelo detecta solo 4 emociones: angry, happy, neutral, surprise. Emociones como tristeza, miedo o asco no son detectadas — se reportan como la clase más cercana.

### 4.8.2 Limitaciones del seguimiento ocular

**F. Precisión de WebGazer**
WebGazer tiene un error de estimación típico de 50-150 píxeles dependiendo de las condiciones de calibración. No es comparable con hardware especializado de eyetracking.

**G. Recalibración necesaria**
Si el usuario mueve la cabeza significativamente o cambia la distancia a la pantalla después de calibrar, la precisión del seguimiento ocular se degrada. Se recomienda recalibrar.

**H. Conflicto de cámara**
El sistema requiere que ninguna otra aplicación esté usando la cámara al momento de iniciar. Zoom, Teams, FaceTime u otras aplicaciones deben estar cerradas.

**I. Dependencia de conexión a internet**
WebGazer.js se carga desde CDN al abrir la aplicación. Sin conexión a internet, el sistema no funciona. Las imágenes de la galería también se cargan desde URLs externas.

### 4.8.3 Limitaciones de integración

**J. Puerto fijo**
El sistema corre en `localhost:5001` por defecto. En macOS puede haber conflicto con AirPlay Receiver. Ver sección 4.3.2 para la solución.

**K. Plataforma**
Probado en macOS con Chrome. El comportamiento en Windows o Linux puede variar, especialmente en el acceso a la cámara desde el navegador.
