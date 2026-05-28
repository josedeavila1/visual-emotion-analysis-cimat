# 3. Metodología

**CIMAT Zacatecas · Dr. Hugo Mitre Hernández**  
**Repositorio:** josedeavila1/visual-emotion-analysis-cimat

---

## 3.1 Punto de partida

El proyecto partió del código base del Dr. Mitre, que incluía:

- Un detector de emociones con **LightCNN-9** entrenado con **FER2013**
- Un sistema de eyetracking con **WebGazer.js** corriendo en HTML puro
- Ambos sistemas corriendo en puertos separados — 5001 y 5500

El objetivo fue mejorar el detector de emociones, resolver el conflicto de cámara e integrar ambos sistemas en uno solo.

---

## 3.2 Selección de herramientas

### 3.2.1 Python y Flask para el backend

El sistema de emociones ya estaba en Python con TensorFlow. Mantener Python como lenguaje del backend fue la decisión natural por dos razones:

**A.** Cambiar de lenguaje habría requerido reescribir todo el pipeline de preprocesamiento (CLAHE, Haar Cascade, normalización) y la lógica de inferencia sin ninguna ganancia técnica real.

**B.** TensorFlow tiene soporte oficial y maduro en Python. En JavaScript, TensorFlow.js existe pero tiene menor compatibilidad con modelos `.keras` y requiere una conversión adicional que en este caso presentó problemas de compatibilidad con NumPy moderno.

Flask fue elegido sobre otras opciones (FastAPI, Django) porque:
- Es mínimo — no requiere configuración de base de datos ni templates complejos
- Permite definir un endpoint con 3 líneas de código
- El objetivo era servir una sola página y procesar frames, no construir una aplicación web compleja

### 3.2.2 WebGazer.js para el seguimiento ocular

WebGazer.js ya estaba en el proyecto base de Mitre. Es una librería de código abierto desarrollada en Brown University que estima la posición de la mirada usando únicamente la cámara web del navegador, sin hardware especializado.

Se mantuvo WebGazer por:
- Compatibilidad con el trabajo previo de Mitre
- No requiere instalación adicional — se carga desde CDN
- Corre completamente en el navegador sin servidor adicional
- La calibración de 9 puntos es suficiente para distinguir entre 6 celdas de tamaño considerable

### 3.2.3 TensorFlow / Keras para el modelo

TensorFlow fue la elección por compatibilidad con el entorno existente. El modelo se entrenó en Google Colab con GPU T4 — Colab tiene TensorFlow preinstalado y la GPU T4 reduce el tiempo de entrenamiento de ~12 horas (CPU) a ~2.5 horas.

El formato `.keras` es el formato nativo de Keras 3 — más portable y estable que el formato `.h5` de versiones anteriores.

### 3.2.4 Google Colab para el entrenamiento

El entrenamiento se realizó en Google Colab en lugar de localmente por:

**A.** La MacBook Air M2 tiene GPU Apple Silicon que TensorFlow no soporta de forma estable para entrenamiento de modelos convolucionales.

**B.** Colab ofrece GPU T4 gratuita con suficiente VRAM para el modelo y el dataset.

**C.** El entorno de Colab tiene TensorFlow, NumPy, OpenCV y sklearn preinstalados — no requiere configuración.

---

## 3.3 Selección del dataset

### 3.3.1 Por qué RAF-DB sobre FER2013

FER2013 tiene ~35,000 imágenes pero fue construido con búsquedas automáticas por palabras clave ("happy face", "angry person") en motores de búsqueda. Esto produjo:
- Imágenes mal etiquetadas — caricaturas clasificadas como "angry", objetos clasificados como "neutral"
- Distribución artificial — las búsquedas sobrerepresentan expresiones exageradas
- Precisión humana del 65% ± 5% — establece un techo práctico para cualquier modelo

RAF-DB (Real-world Affective Faces Database) tiene ~15,000 imágenes tomadas de internet en condiciones reales y etiquetadas manualmente con verificación por múltiples anotadores. Aunque tiene menos imágenes, la calidad del etiquetado es notablemente mayor.

En la práctica, el modelo entrenado con RAF-DB funcionó mejor en webcam que el entrenado con FER2013, a pesar de tener menos datos de entrenamiento.

### 3.3.2 Selección de las 4 clases

De las 7 emociones de RAF-DB se seleccionaron 4: **angry, happy, neutral, surprise**.

Esta decisión fue tomada a petición del Dr. Mitre con base en el contexto de aplicación — el sistema está diseñado para evaluar la respuesta emocional de usuarios navegando páginas web.

**Emociones incluidas y su justificación:**

| Emoción | Cuándo aparece en contexto web | Qué indica |
|---|---|---|
| neutral | Lectura, browsing pasivo | El usuario procesa contenido sin reacción emocional notable |
| happy | Contenido satisfactorio, buen diseño | El diseño o contenido genera una respuesta positiva |
| angry | Errores, carga lenta, UI confusa | Problema de usabilidad que requiere atención |
| surprise | Animaciones, cambios inesperados, popups | Elemento de diseño que no cumple la expectativa del usuario |

**Emociones excluidas y su justificación:**

| Emoción | Por qué se excluyó |
|---|---|
| fear | Requiere contenido de alto impacto (videos de terror). Casi nunca aparece en navegación web normal |
| disgust | Requiere contenido visualmente perturbador. Raro en contextos de evaluación UX |
| sad | Puede aparecer ante contenido negativo, pero no genera retroalimentación accionable para un diseñador web |

**Importante:** eliminar estas clases no mejora el accuracy del modelo — lo que mejora es la **utilidad diagnóstica** del sistema para su propósito específico.

---

## 3.4 Evolución del sistema

### 3.4.1 Versión 1 — LightCNN-9 + FER2013

**Estado:** sistema original de Mitre  
**Accuracy:** ~60-65%  
**Problema:** LightCNN-9 fue diseñado para reconocimiento de identidad, no de emociones. FER2013 tiene etiquetado ruidoso.

### 3.4.2 Versión 2 — ResNet-50 + RAF-DB

**Accuracy en validación:** 78%  
**Problema en producción:** en webcam solo detectaba fear y surprise. Happy y neutral nunca aparecían.

**Diagnóstico:** ResNet-50 tiene 24 millones de parámetros. Con 15,000 imágenes el modelo memorizó el dataset (train accuracy 95%) pero no generalizó a condiciones reales de cámara (overfitting). Fear y surprise tienen expresiones faciales muy marcadas que el modelo reconocía incluso en condiciones subóptimas. Happy y neutral son más sutiles.

**Error técnico detectado en v2:** se usó `rescale=1./255` para normalizar las imágenes en lugar de `preprocess_input` de ResNet-50. ResNet-50 fue pre-entrenado con ImageNet usando normalización por canal (media=[103.939, 116.779, 123.68]), no división entre 255. Esto degradó significativamente el aprovechamiento del transfer learning — el modelo recibía valores fuera de su distribución esperada.

Al corregir este error en la v2.1, el accuracy subió de 54% a 78%. Sin embargo el problema de generalización en webcam persistió.

### 3.4.3 Versión 3 — MiniXception modificado + RAF-DB 4 clases

**Accuracy en validación:** 88.12%  
**Estado:** versión final  

Modificaciones aplicadas sobre MiniXception original:

| Modificación | Original | Versión 3 | Justificación |
|---|---|---|---|
| Clases de salida | 7 | 4 | Solo clases con valor diagnóstico en contexto web |
| BatchNormalization | No | Sí, en cada bloque | Estabiliza el entrenamiento, reduce oscilaciones entre épocas |
| Dropout | 0.5 | 0.6 | Mayor regularización con dataset pequeño y desbalanceado |
| Dataset | FER2013 | RAF-DB | Mejor calidad de etiquetado |
| Class weights | No | Sí, cap=2.0 | Compensar desbalance happy(51%) vs angry(8%) |

---

## 3.5 Integración de los sistemas

### 3.5.1 El problema del conflicto de cámara

El sistema original tenía dos procesos separados:
- Flask en `localhost:5001` — capturaba la cámara con OpenCV
- Five Server en `localhost:5500` — WebGazer intentaba capturar la misma cámara

El sistema operativo no permite que dos procesos accedan al hardware de cámara simultáneamente. El segundo proceso en intentar acceder recibía un error de recurso ocupado.

### 3.5.2 La solución — inversión del control

En lugar de que Flask capture la cámara y la transmita al navegador, el navegador captura la cámara y envía frames a Flask.

**Flujo anterior (dos sistemas separados):**
```
Flask → OpenCV → cámara → stream MJPEG → navegador
WebGazer → cámara (error)
```

**Flujo actual (sistema unificado):**
```
Navegador → getUserMedia() → cámara
    ├── stream → WebGazer
    └── frames JPEG 320×240 cada 500ms → POST /process_frame → Flask
```

Esto requirió:

**A.** Eliminar toda la lógica de captura de video en Flask (OpenCV `VideoCapture`, `generate_frames`, stream MJPEG).

**B.** Añadir el endpoint `/process_frame` que recibe frames en base64:
```python
@app.route('/process_frame', methods=['POST'])
def process_frame():
    data      = request.get_json()
    img_data  = data['frame'].split(',')[1]
    img_bytes = base64.b64decode(img_data)
    img_array = np.frombuffer(img_bytes, dtype=np.uint8)
    frame     = cv2.imdecode(img_array, cv2.IMREAD_COLOR)
    # ... detección y predicción ...
    return jsonify(current_emotion)
```

**C.** Añadir CORS para permitir peticiones del frontend al backend:
```python
from flask_cors import CORS
CORS(app)
```

**D.** Reescribir el frontend para capturar la cámara con `getUserMedia()`, distribuir el stream a WebGazer y enviar frames a Flask periódicamente.

### 3.5.3 Frecuencia de envío de frames

Se eligió enviar frames cada **500ms** (2 frames por segundo) como balance entre:
- **Latencia de detección:** a 500ms el usuario percibe la emoción casi en tiempo real para expresiones sostenidas
- **Carga del servidor:** Flask procesa cada frame con Haar Cascade + MiniXception, lo que toma ~100-200ms en MacBook Air M2
- **Ancho de banda local:** cada frame JPEG 320×240 a calidad 0.7 pesa aproximadamente 8-15 KB

Con frames cada 100ms (10 fps), el servidor no tendría tiempo suficiente para procesar cada frame antes de recibir el siguiente, produciendo una cola de peticiones.

---

## 3.6 Suavizado — diseño de los filtros

### 3.6.1 Suavizado de predicciones emocionales

**Tipo de filtro:** media móvil con ventana deslizante  
**Tamaño de ventana:** 5 muestras  
**Aplicado sobre:** vectores de probabilidad completos, no sobre la clase predicha

```python
prediction_buffer = deque(maxlen=5)
prediction_buffer.append(raw_prediction)      # array (4,)
smooth_prediction = np.mean(prediction_buffer, axis=0)  # promedio elemento a elemento
```

Se eligió ventana de 5 porque:
- Con ventana de 1 (sin suavizado): la emoción cambia frame a frame produciendo parpadeo visual
- Con ventana de 3: suavizado insuficiente para expresiones breves que duran 1-2 frames
- Con ventana de 5: elimina el ruido de estimación manteniendo respuesta rápida (~2.5 segundos de historia a 500ms/frame)
- Con ventana de 10+: el sistema reacciona demasiado lento a cambios reales de expresión

### 3.6.2 Suavizado de coordenadas de mirada

**Tipo de filtro:** media móvil con ventana deslizante  
**Tamaño de ventana:** 7 muestras  
**Aplicado sobre:** coordenadas x, y independientemente

```javascript
smoothGaze(x, y) {
    this.gazeBuffer.push({ x, y });
    if (this.gazeBuffer.length > 7) this.gazeBuffer.shift();
    const sum = this.gazeBuffer.reduce(
        (a, p) => ({ x: a.x + p.x, y: a.y + p.y }),
        { x: 0, y: 0 }
    );
    return {
        x: Math.round(sum.x / this.gazeBuffer.length),
        y: Math.round(sum.y / this.gazeBuffer.length)
    };
}
```

Se eligió ventana de 7 (mayor que la de predicciones) porque:
- Las coordenadas de mirada tienen más ruido intrínseco que las predicciones del modelo — los ojos tienen micromovimientos naturales incluso cuando se mira un punto fijo
- Con ventana de 5: el punto de mirada todavía temblaba ~30-50 píxeles alrededor del punto real
- Con ventana de 7: el movimiento es estable y fluido manteniendo reactividad al cambio de fijación
- Con ventana de 10+: el punto reacciona con demasiado retraso al cambio de mirada entre celdas

### 3.6.3 Por qué filtro de media móvil y no otro

Se consideraron tres opciones:

| Filtro | Ventaja | Desventaja |
|---|---|---|
| Media móvil | Simple, predecible, sin parámetros adicionales | Igual peso a todos los frames del buffer |
| Media exponencial (EMA) | Más peso a frames recientes | Requiere ajustar factor de decaimiento α |
| Mediana móvil | Robusto ante outliers extremos | Más costoso computacionalmente |

Se eligió media móvil por simplicidad y predictibilidad. Con predicciones del modelo que ya son probabilidades suavizadas por Softmax, los outliers extremos son raros y no justifican la complejidad de mediana o EMA.

---

## 3.7 Detección de zona de atención

La zona observada se detecta con `document.elementFromPoint(x, y)`, una API nativa del navegador:

```javascript
// Ocultar punto de mirada temporalmente para que no interfiera
gp.style.display = 'none';
const el = document.elementFromPoint(x, y);
gp.style.display = 'block';

const cell = el?.closest('.est-cell');
if (cell) {
    this.currentZona = cell.getAttribute('data-zona');
}
```

El punto de mirada visual (elemento DOM) se oculta momentáneamente porque `elementFromPoint` devuelve el elemento más al frente en las coordenadas dadas. Si el punto rojo está visible, la función siempre devolvería el punto en lugar de la celda debajo de él.

Cada celda de la galería tiene un atributo `data-zona` que identifica el tipo de contenido:

```html
<div class="est-cell" data-zona="Imagen_Perro">...</div>
<div class="est-cell" data-zona="GIF_Animado">...</div>
```

Este valor se incluye directamente en cada registro del CSV.

---

## 3.8 Proceso de entrenamiento

### 3.8.1 Data augmentation

Se aplicó augmentation solo al conjunto de entrenamiento para artificialmente aumentar la variedad de las imágenes:

| Técnica | Parámetro | Justificación |
|---|---|---|
| Rotación | ±15° | Las caras en fotos reales no siempre están perfectamente verticales |
| Desplazamiento horizontal | ±10% del ancho | El rostro no siempre está centrado en el frame |
| Desplazamiento vertical | ±10% del alto | Idem |
| Flip horizontal | probabilidad 0.5 | Las emociones son simétricas — una cara enojada mirando a la izquierda es igual que mirando a la derecha |
| Variación de brillo | multiplicador [0.8, 1.2] | Simula diferentes condiciones de iluminación de webcam |
| Zoom | ±10% | El usuario puede estar más o menos lejos de la cámara |

No se aplicó rotación mayor a ±15° ni flip vertical porque faces más inclinadas no son realistas para una cámara frontal.

### 3.8.2 ReduceLROnPlateau

Cuando el modelo se estanca en un mínimo local, reducir el learning rate le permite escapar con pasos más pequeños:

```
Si val_accuracy no mejora en 5 épocas:
    nuevo_lr = lr_actual × 0.5
    (mínimo absoluto: 1e-6)
```

En el entrenamiento final esto ocurrió dos veces:
- Época 50: lr reducido de 1e-3 a 5e-4
- Época 56: lr reducido de 5e-4 a 2.5e-4
- Época 61: EarlyStopping activado, pesos restaurados a época 51

### 3.8.3 EarlyStopping

```
Si val_accuracy no mejora en 10 épocas consecutivas:
    Detener entrenamiento
    Restaurar pesos de la mejor época
```

Esto evita el sobreentrenamiento y el desperdicio de tiempo de cómputo. El modelo paró en la época 61 restaurando los pesos de la época 51 — la mejor.

Sin EarlyStopping, el modelo habría continuado hasta la época 100 memorizando cada vez más el dataset de entrenamiento sin mejorar en validación.
