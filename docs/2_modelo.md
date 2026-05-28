# 2. Modelo de Detección de Emociones

**CIMAT Zacatecas · Dr. Hugo Mitre Hernández**  
**Repositorio:** josedeavila1/visual-emotion-analysis-cimat

---

## 2.1 Decisiones de diseño

### 2.1.1 Por qué se abandonó LightCNN-9

El sistema original del Dr. Mitre usaba LightCNN-9 entrenado con FER2013. LightCNN-9 fue diseñado para reconocimiento de **identidad** de personas, no para reconocimiento de **emociones**. La diferencia es fundamental: reconocer identidad requiere capturar características únicas de un rostro específico, mientras que reconocer emociones requiere capturar patrones de movimiento muscular que son comunes entre personas distintas.

El accuracy con LightCNN-9 + FER2013 rondaba el 60-65% y en tiempo real el modelo mostraba inestabilidad en las predicciones.

### 2.1.2 Por qué se abandonó ResNet-50

Se intentó ResNet-50 con RAF-DB obteniendo 78% de accuracy en validación. Sin embargo en webcam el modelo colapsaba — detectaba casi exclusivamente fear y surprise, nunca happy ni neutral.

El problema es de escala. ResNet-50 tiene **24 millones de parámetros** y fue diseñado para aprender de millones de imágenes. Con 15,000 imágenes de RAF-DB el modelo memorizó los patrones del dataset pero no generalizó a condiciones reales de cámara — diferente iluminación, fondo, calidad de video, compresión JPEG.

Fear y surprise tienen expresiones faciales muy marcadas visualmente — cejas levantadas, boca abierta — que el modelo aprendió a detectar con alta confianza incluso en condiciones subóptimas. Happy y neutral son más sutiles y el modelo no las reconocía fuera del dataset. Esto es overfitting severo: train accuracy llegó al 95% mientras val accuracy se quedó en 78%.

### 2.1.3 Por qué MiniXception

MiniXception fue diseñado específicamente para detección de emociones faciales en tiempo real con recursos limitados. Su arquitectura usa **depthwise separable convolutions** que reducen el costo computacional en un factor de 8-9x respecto a convoluciones estándar, sin pérdida significativa de precisión.

Con datos limitados como RAF-DB (15,000 imágenes), un modelo pequeño (~50,000 parámetros) generaliza mejor que uno grande porque tiene menos capacidad para memorizar el dataset de entrenamiento.

---

## 2.2 Arquitectura MiniXception modificada

### 2.2.1 Entradas

El modelo recibe un tensor de forma exacta `(1, 64, 64, 1)`:

| Dimensión | Valor | Descripción |
|---|---|---|
| 0 | 1 | Batch size — una imagen por inferencia |
| 1 | 64 | Alto de la imagen en píxeles |
| 2 | 64 | Ancho de la imagen en píxeles |
| 3 | 1 | Canales — escala de grises (no RGB) |

Los valores de cada píxel están en el rango `[0.0, 1.0]` — se dividió entre 255.0 durante el preprocesamiento. Si los valores estuvieran en rango `[0, 255]`, los gradientes durante el entrenamiento serían inestables y el modelo convergiría mucho más lento.

### 2.2.2 Capas y dimensiones

El siguiente diagrama muestra cada capa con sus dimensiones de entrada y salida:

![Arquitectura MiniXception](docs/Diagrama4.png)

```
Capa                          Entrada              Salida
─────────────────────────────────────────────────────────────
Input                         —                    (1, 64, 64, 1)
Conv2D(8, 3×3) + BN + ReLU   (1, 64, 64, 1)       (1, 64, 64, 8)
Conv2D(8, 3×3) + BN + ReLU   (1, 64, 64, 8)       (1, 64, 64, 8)
Bloque Residual 1 (16 filtros)(1, 64, 64, 8)       (1, 32, 32, 16)
Bloque Residual 2 (32 filtros)(1, 32, 32, 16)      (1, 16, 16, 32)
Bloque Residual 3 (64 filtros)(1, 16, 16, 32)      (1, 8,  8,  64)
Bloque Residual 4 (128 filtros)(1, 8, 8, 64)       (1, 4,  4,  128)
GlobalAveragePooling2D        (1, 4,  4,  128)      (1, 128)
Dropout(0.6)                  (1, 128)              (1, 128)
Dense(4) + Softmax            (1, 128)              (1, 4)
─────────────────────────────────────────────────────────────
```

En cada bloque residual, el MaxPooling2D con stride=2 reduce las dimensiones espaciales a la mitad. Los filtros se duplican en cada bloque (16→32→64→128) para capturar características cada vez más abstractas.

### 2.2.3 Bloque residual — estructura interna

Cada uno de los 4 bloques residuales tiene la siguiente estructura:

```
Entrada (H, W, C_in)
    │
    ├─── Rama principal ─────────────────────────────────┐
    │    SeparableConv2D(C_out, 3×3, padding='same')     │
    │    BatchNormalization                               │
    │    ReLU                                            │
    │    SeparableConv2D(C_out, 3×3, padding='same')     │
    │    BatchNormalization                               │
    │    MaxPooling2D(3×3, strides=2, padding='same')    │
    │                                                    │
    └─── Conexión residual (shortcut) ──────────────────┐│
         Conv2D(C_out, 1×1, strides=2, padding='same')  ││
         BatchNormalization                              ││
                                                        ││
                            Add(rama_principal, shortcut)┘│
                                                          │
                        Salida (H/2, W/2, C_out) ─────────┘
```

**Depthwise Separable Convolution — detalle matemático:**

Una convolución estándar 3×3 con C_in canales de entrada y C_out canales de salida requiere:
```
operaciones = 3 × 3 × C_in × C_out × H × W
```

Una SeparableConv2D realiza la operación en dos pasos:

**Paso 1 — Depthwise:** aplica un filtro 3×3 separadamente a cada canal de entrada:
```
operaciones = 3 × 3 × C_in × H × W
```

**Paso 2 — Pointwise:** aplica filtros 1×1 para combinar los canales:
```
operaciones = C_in × C_out × H × W
```

**Reducción de operaciones:**
```
factor = (3×3×C_in×C_out) / (3×3×C_in + C_in×C_out)
       = 1/C_out + 1/9
       ≈ 1/9  (para C_out grande)
```

Para el bloque 4 (C_in=64, C_out=128): la reducción es aproximadamente 8.9x menos operaciones.

**Conexión residual:**
La conexión residual (shortcut) suma la entrada del bloque a su salida. Esto resuelve el problema de gradientes que desaparecen en redes profundas — el gradiente puede fluir directamente hacia atrás a través de la suma sin pasar por todas las capas convolucionales.

### 2.2.4 GlobalAveragePooling2D

Después del bloque 4, el tensor tiene forma `(1, 4, 4, 128)`. GlobalAveragePooling2D calcula el promedio de cada uno de los 128 mapas de características sobre sus 4×4=16 valores espaciales:

```
output[i] = mean(feature_map[i])  para i en 0..127
```

Resultado: vector `(1, 128)`. Esto elimina las dimensiones espaciales y produce una representación compacta de las características del rostro. A diferencia de Flatten (que produciría un vector de 4×4×128=2048 valores), GlobalAveragePooling reduce drásticamente el número de parámetros en la capa Dense siguiente.

### 2.2.5 Dropout

```python
x = layers.Dropout(0.6)(x)
```

Durante el entrenamiento, en cada iteración se desactivan aleatoriamente el 60% de las 128 neuronas. Las neuronas desactivadas no contribuyen al forward pass ni reciben gradientes en el backward pass.

En inferencia, todas las neuronas están activas y sus salidas se escalan por `(1 - 0.6) = 0.4` para mantener la misma magnitud esperada.

Se aumentó de 0.5 (original) a 0.6 porque con el dataset desbalanceado el modelo tendía a memorizar los patrones de las clases más frecuentes. Con 0.6 el modelo debe aprender representaciones más distribuidas y robustas.

### 2.2.6 Capa de clasificación y salida

```python
outputs = layers.Dense(4, activation='softmax')(x)
```

La capa Dense tiene 4 neuronas — una por clase. Softmax convierte los logits en probabilidades:

```
softmax(z_i) = exp(z_i) / Σ exp(z_j)  para j en {0,1,2,3}
```

La propiedad de Softmax garantiza que la suma de las 4 probabilidades sea exactamente 1.0.

**Salidas:**

El modelo produce un vector `(4,)` con las probabilidades de cada clase:

```python
CLASS_NAMES = ["angry", "happy", "neutral", "surprise"]
# Índices:       0        1        2           3
```

Ejemplo de salida:
```
[0.045, 0.881, 0.058, 0.016]
  angry  happy  neutral  surprise
```

La clase predicha es `argmax` del vector. Sin embargo, si ninguna probabilidad supera el umbral de 0.40, se reporta neutral por defecto:

```python
emotion_idx = int(np.argmax(smooth_prediction))
confidence  = float(np.max(smooth_prediction))
emotion     = CLASS_NAMES[emotion_idx] if confidence >= 0.40 else "neutral"
```

---

## 2.3 Pipeline de preprocesamiento

El mismo pipeline se aplica tanto en entrenamiento (sobre las imágenes de RAF-DB) como en inferencia (sobre frames de webcam). Esta consistencia es crítica — cualquier diferencia entre el preprocesamiento de entrenamiento e inferencia degrada el accuracy en producción.

![Pipeline de Preprocesamiento](docs/Diagrama2.png)

### 2.3.1 Recepción del frame

En inferencia, el navegador envía un frame cada 500ms como string base64 de una imagen JPEG 320×240 px:

```python
img_data  = data['frame'].split(',')[1]  # eliminar "data:image/jpeg;base64,"
img_bytes = base64.b64decode(img_data)
img_array = np.frombuffer(img_bytes, dtype=np.uint8)
frame     = cv2.imdecode(img_array, cv2.IMREAD_COLOR)
# frame: array numpy (240, 320, 3), dtype=uint8, formato BGR
```

La resolución 320×240 fue elegida para reducir el tamaño del payload HTTP sin perder suficiente detalle facial para la detección con Haar Cascade.

### 2.3.2 Detección de rostro — Haar Cascade

```python
face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)
gray  = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
faces = face_cascade.detectMultiScale(
    gray,
    scaleFactor=1.1,
    minNeighbors=5
)
```

**`scaleFactor=1.1`:** en cada nivel de la pirámide de escala, la imagen se reduce un 10%. Valores menores (ej. 1.05) son más precisos pero más lentos. Valores mayores (ej. 1.3) son más rápidos pero pueden perderse rostros en algunas escalas.

**`minNeighbors=5`:** un rostro candidato debe ser detectado por al menos 5 ventanas vecinas para ser confirmado. Reduce falsos positivos. Con valores menores (1-2) el detector es más sensible pero genera más detecciones falsas.

Si hay múltiples rostros detectados, se toma el de mayor área:
```python
x, y, w, h = max(faces, key=lambda f: f[2] * f[3])
face_bgr    = frame[y:y+h, x:x+w]
```

Las coordenadas normalizadas del rostro se incluyen en la respuesta JSON para que el navegador dibuje el rectángulo dinámico:
```python
"face": {
    "x": round(x / frame.shape[1], 4),  # normalizado [0,1]
    "y": round(y / frame.shape[0], 4),
    "w": round(w / frame.shape[1], 4),
    "h": round(h / frame.shape[0], 4)
}
```

### 2.3.3 Conversión a escala de grises

```python
gray = cv2.cvtColor(face_bgr, cv2.COLOR_BGR2GRAY)
# resultado: array (h, w), dtype=uint8, valores 0-255
```

OpenCV usa el formato BGR internamente. La conversión a gris aplica la fórmula estándar luminance-weighted:
```
gray = 0.114×B + 0.587×G + 0.299×R
```

Los coeficientes reflejan la sensibilidad del ojo humano a cada canal de color — el verde contribuye más porque el ojo es más sensible a esa longitud de onda.

### 2.3.4 CLAHE — Normalización de iluminación

```python
clahe = cv2.createCLAHE(
    clipLimit=2.0,
    tileGridSize=(8, 8)
)
gray = clahe.apply(gray)
```

CLAHE (Contrast Limited Adaptive Histogram Equalization) normaliza el histograma de intensidades de forma **local** en lugar de global. Esto compensa variaciones de iluminación dentro de la misma imagen.

**Funcionamiento:**

1. La imagen se divide en bloques de `tileGridSize=(8,8)` píxeles. Con una imagen de 64×64, esto produce 64 bloques independientes.

2. Para cada bloque se calcula su histograma de intensidades local.

3. Se aplica ecualización de histograma a cada bloque por separado. La ecualización redistribuye las intensidades para maximizar el contraste local.

4. El parámetro `clipLimit=2.0` limita la amplificación del contraste. Si la altura de cualquier barra del histograma supera `clipLimit × (número de píxeles / 256)`, esa barra se recorta y los píxeles excedentes se redistribuyen uniformemente. Esto evita amplificar el ruido en zonas de intensidad uniforme.

5. Se aplica interpolación bilineal en los bordes de los bloques para evitar artefactos de discontinuidad.

**Por qué es necesario:** el modelo se entrenó con imágenes de RAF-DB tomadas en condiciones diversas de iluminación. Sin normalización, un rostro con luz directa lateral produciría una distribución de intensidades muy diferente a la que vio el modelo durante el entrenamiento, degradando el accuracy.

### 2.3.5 Redimensión

```python
gray = cv2.resize(
    gray,
    (64, 64),
    interpolation=cv2.INTER_CUBIC
)
# resultado: array (64, 64), dtype=uint8
```

`INTER_CUBIC` usa interpolación bicúbica — considera los 16 píxeles vecinos más cercanos para calcular cada píxel nuevo. Produce mejores resultados que `INTER_LINEAR` (4 vecinos) al reducir imágenes, con un costo computacional moderadamente mayor.

### 2.3.6 Normalización

```python
gray      = gray.astype(np.float32) / 255.0
face_input = np.expand_dims(gray, axis=(0, -1))
# resultado: array (1, 64, 64, 1), dtype=float32, valores en [0.0, 1.0]
```

La división entre 255.0 mapea el rango de enteros `[0, 255]` al rango de flotantes `[0.0, 1.0]`. Esto es necesario porque:
- Las funciones de activación (ReLU, Softmax) operan mejor con valores pequeños
- Los gradientes son más estables con entradas normalizadas
- Es el mismo rango usado por el generador de datos durante el entrenamiento (`rescale=1./255`)

---

## 2.4 Suavizado de predicciones

El modelo produce un nuevo vector de probabilidades en cada frame (cada ~500ms). Sin suavizado, la emoción reportada puede cambiar bruscamente entre frames consecutivos aunque el gesto facial no haya cambiado — esto es ruido de estimación del modelo.

Se aplica un **filtro de media móvil** con ventana deslizante de 5 frames:

```python
from collections import deque
import numpy as np

BUFFER_SIZE      = 5
prediction_buffer = deque(maxlen=BUFFER_SIZE)

# En cada inferencia:
raw_prediction = model.predict(face_input, verbose=0)[0]
# raw_prediction: array (4,) con probabilidades del frame actual

prediction_buffer.append(raw_prediction)
# deque con maxlen=5: descarta automáticamente el elemento más antiguo

smooth_prediction = np.mean(prediction_buffer, axis=0)
# smooth_prediction: promedio elemento a elemento de los últimos 5 vectores
# shape: (4,), dtype=float32
```

**Por qué sobre vectores y no sobre clases:**

El suavizado se aplica sobre los vectores de probabilidad completos, no sobre la clase final. Ejemplo:

```
Frame t-4: [0.10, 0.75, 0.10, 0.05]  → happy
Frame t-3: [0.08, 0.80, 0.08, 0.04]  → happy
Frame t-2: [0.15, 0.60, 0.20, 0.05]  → happy
Frame t-1: [0.20, 0.45, 0.30, 0.05]  → happy
Frame t:   [0.25, 0.35, 0.35, 0.05]  → neutral (empate → neutral)

Promedio:  [0.156, 0.59, 0.206, 0.048] → happy con 59%
```

Si se hubiera votado sobre las clases (4 happy + 1 neutral → happy), el resultado sería el mismo. Pero el promedio de vectores aporta información sobre la confianza real — 59% es más informativo que solo "happy".

---

## 2.5 Dataset: RAF-DB

### 2.5.1 Justificación

RAF-DB fue elegido sobre FER2013 por la calidad de sus etiquetas. FER2013 fue construido con búsquedas automáticas por palabras clave ("happy face", "angry person") produciendo errores de etiquetado significativos. La precisión humana sobre FER2013 es del 65% ± 5%, lo que establece un techo práctico para cualquier modelo.

RAF-DB fue etiquetado manualmente con verificación por múltiples anotadores independientes.

### 2.5.2 Distribución de clases utilizadas

De las 7 clases originales de RAF-DB se usaron 4:

| Emoción | Train | Test | Total | % del train |
|---|---|---|---|---|
| Surprise | 1,290 | 329 | 1,619 | 13.9% |
| Happy | 4,772 | 1,185 | 5,957 | 51.4% |
| Angry | 705 | 162 | 867 | 7.6% |
| Neutral | 2,524 | 680 | 3,204 | 27.2% |
| **Total** | **9,291** | **2,356** | **11,647** | 100% |

El desbalance entre happy (51.4%) y angry (7.6%) requirió compensación mediante class weights.

### 2.5.3 Preprocesamiento del dataset para entrenamiento

Las imágenes originales de RAF-DB son JPEG de ~100×100 px en color. El preprocesamiento las convierte al formato que espera el modelo:

```python
# Para cada imagen del dataset:
img  = cv2.imread(ruta_imagen)           # BGR, ~100×100
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
gray = clahe.apply(gray)                 # CLAHE clipLimit=2.0, tileGridSize=(8,8)
gray = cv2.resize(gray, (64, 64),
                  interpolation=cv2.INTER_CUBIC)
Image.fromarray(gray).save(ruta_salida, format='PNG')
```

El resultado son imágenes PNG 64×64 en escala de grises con CLAHE aplicado, organizadas en carpetas por clase:

```
dataset_4clases/
├── train/
│   ├── angry/      (705 imágenes)
│   ├── happy/      (4772 imágenes)
│   ├── neutral/    (2524 imágenes)
│   └── surprise/   (1290 imágenes)
└── test/
    ├── angry/      (162 imágenes)
    ├── happy/      (1185 imágenes)
    ├── neutral/    (680 imágenes)
    └── surprise/   (329 imágenes)
```

---

## 2.6 Configuración del entrenamiento

### 2.6.1 Generadores de datos

```python
from tensorflow.keras.preprocessing.image import ImageDataGenerator

# Entrenamiento: normalización + data augmentation
train_datagen = ImageDataGenerator(
    rescale=1./255,
    rotation_range=15,           # rotaciones aleatorias en [-15°, +15°]
    width_shift_range=0.1,       # desplazamiento horizontal ±10% del ancho
    height_shift_range=0.1,      # desplazamiento vertical ±10% del alto
    horizontal_flip=True,        # espejo horizontal con probabilidad 0.5
    brightness_range=[0.8, 1.2], # multiplicador de brillo en [0.8, 1.2]
    zoom_range=0.1               # zoom aleatorio en [0.9, 1.1]
)

# Validación: SOLO normalización, sin augmentation
val_datagen = ImageDataGenerator(rescale=1./255)

train_gen = train_datagen.flow_from_directory(
    'dataset_4clases/train',
    target_size=(64, 64),
    color_mode='grayscale',      # imágenes en escala de grises
    batch_size=32,
    class_mode='categorical',    # one-hot encoding de las clases
    shuffle=True
)
# Orden alfabético de clases: angry=0, happy=1, neutral=2, surprise=3
```

### 2.6.2 Class weights

```python
from sklearn.utils.class_weight import compute_class_weight

labels       = train_gen.classes
weights_raw  = compute_class_weight(
    class_weight='balanced',
    classes=np.unique(labels),
    y=labels
)
# Cap en 2.0 para evitar desestabilización del entrenamiento
class_weights = {i: min(float(w), 2.0) for i, w in enumerate(weights_raw)}

# Valores resultantes:
# angry:    2.0000  (original: 3.2947 — limitado)
# happy:    0.4867
# neutral:  0.9203
# surprise: 1.8006
```

El peso de cada clase es inversamente proporcional a su frecuencia. Durante el entrenamiento, el error en clases minoritarias (angry) se multiplica por su peso, forzando al modelo a prestarles más atención. El límite de 2.0 evita que pesos extremos desestabilicen el entrenamiento — en intentos anteriores sin límite, fear alcanzó peso 6.23 y el entrenamiento colapsó.

### 2.6.3 Callbacks

```python
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau

callbacks = [
    EarlyStopping(
        monitor='val_accuracy',
        patience=10,              # detiene si val_accuracy no mejora en 10 épocas
        restore_best_weights=True # al terminar, restaura pesos de la mejor época
    ),
    ModelCheckpoint(
        'minixception_4clases_best.keras',
        monitor='val_accuracy',
        save_best_only=True       # solo guarda cuando mejora
    ),
    ReduceLROnPlateau(
        monitor='val_accuracy',
        factor=0.5,               # nuevo_lr = lr_actual × 0.5
        patience=5,               # reduce si no mejora en 5 épocas
        min_lr=1e-6               # lr mínimo absoluto
    )
]
```

### 2.6.4 Compilación y entrenamiento

```python
model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

history = model.fit(
    train_gen,
    epochs=100,              # máximo — EarlyStopping decide cuándo parar
    validation_data=val_gen,
    class_weight=class_weights,
    callbacks=callbacks
)
```

---

## 2.7 Resultados del entrenamiento

| Métrica | Valor |
|---|---|
| Accuracy en validación | 88.12% |
| Mejor época | 51 de 61 |
| EarlyStopping activado en | época 61 (patience=10 desde época 51) |
| Parámetros totales | 50,868 |
| Parámetros entrenables | 49,396 |
| Parámetros no entrenables (BatchNorm) | 1,472 |
| Tamaño del archivo .keras | ~198 KB |
| Tiempo de entrenamiento | ~2.5 horas en Colab GPU T4 |

### 2.7.1 Por clase

| Emoción | Precisión | Recall | F1-Score | Soporte (test) |
|---|---|---|---|---|
| Angry | 0.85 | 0.85 | 0.85 | 162 |
| Happy | 0.90 | 0.90 | 0.90 | 1,185 |
| Neutral | 0.88 | 0.88 | 0.88 | 680 |
| Surprise | 0.84 | 0.84 | 0.84 | 329 |
| **Promedio ponderado** | **0.88** | **0.88** | **0.88** | **2,356** |

### 2.7.2 Curvas de entrenamiento

![Curvas de entrenamiento](docs/training_curves_4clases.png)

### 2.7.3 Matriz de confusión

![Matriz de confusión](docs/confusion_matrix_4clases.png)

La principal fuente de error es la confusión entre surprise y neutral — en expresiones sutiles, las cejas ligeramente levantadas de surprise se parecen a neutral. Angry también se confunde ocasionalmente con neutral cuando la expresión de enojo es leve.
