# violence-detection

La revisión de videos con escenas violentas expone a quienes trabajan en el sistema de justicia a contenido que puede generar estrés traumático secundario. En este trabajo se entrenó un clasificador de imágenes que distingue escenas violentas de no violentas, con fotogramas del conjunto Real Life Violence Situations para entrenamiento y validación, y fotogramas del conjunto de Bianculli et al. como prueba. Para evitar data leakage entre subconjuntos, las imágenes se agruparon por la similitud de sus embeddings antes de hacer la partición. A partir de una CNN sencilla con overfitting, el modelo se mejoró en cinco pasos: early stopping, una arquitectura con global average pooling y dropout, data augmentation, transfer learning con MobileNetV2 y fine-tuning. La accuracy en validación pasó de 0.739 a 0.901. Sin embargo, en el conjunto de prueba ningún modelo superó una balanced accuracy de 0.52, lo que muestra que el modelo no generaliza a un dominio distinto al de entrenamiento.



Clasificación de imágenes en **violencia** / **no violencia** con deep learning (Módulo 7).

- **Entrenamiento y validación:** [Real Life Violence Situations – 11K images](https://www.kaggle.com/datasets/abdulmananraja/real-life-violence-situations) (Kaggle).
- **Prueba:** [A Dataset for Automatic Violence Detection in Videos](https://github.com/airtlab/A-Dataset-for-Automatic-Violence-Detection-in-Videos) (Bianculli et al.), del que se extraen fotogramas.

## Librerías

| Librería | Paquete pip | Se usa en |
|---|---|---|
| NumPy | `numpy` | todos |
| pandas | `pandas` | `understanding-preparation.ipynb`, `baseline.py`, `model.py` |
| Matplotlib | `matplotlib` | todos |
| Pillow | `pillow` | todos |
| TensorFlow / Keras | `tensorflow` | todos |
| scikit-learn | `scikit-learn` | `understanding-preparation.ipynb` (k-means, particiones por grupo), `baseline.py` (matriz de confusión), `model.py` (matriz de confusión y métricas de `resultados.csv`) |
| SciPy | `scipy` | `understanding-preparation.ipynb` (componentes conexas) |
| OpenCV | `opencv-python` | `understanding-preparation.ipynb` (extracción de fotogramas de los videos) |
| tqdm | `tqdm` | `understanding-preparation.ipynb` |
| kagglehub | `kagglehub` | `understanding-preparation.ipynb`, `baseline.py`, `model.py` (descarga del dataset) |

Además se necesita `git` (para clonar el dataset de prueba) y, al correr en Colab, `google.colab` para montar Google Drive.

Instalación fuera de Colab:

```bash
pip install numpy pandas matplotlib pillow tensorflow scikit-learn scipy opencv-python tqdm kagglehub
```

En Google Colab casi todo viene instalado; si falta `kagglehub`: `!pip install -q kagglehub`.

## Archivos

| Archivo | Qué hace |
|---|---|
| `understanding-preparation.ipynb` | Comprensión y preparación de los datos. Descarga el dataset de Kaggle, revisa clases y formato, calcula embeddings con MobileNetV2, elimina duplicados y fotogramas oscuros, agrupa imágenes similares (componentes conexas, τ = 0.75) y hace la partición train/val por grupos para evitar fuga de fotogramas del mismo video. También clona el dataset de Bianculli y extrae 8 fotogramas por video para el conjunto de prueba. |
| `baseline.py` | Modelo base: CNN sencilla (1 capa convolucional + densa) con imágenes de 128 × 128. Carga la partición, entrena 20 épocas, grafica loss/accuracy, evalúa en validación y prueba (matriz de confusión y reporte de clasificación) y guarda el modelo. Se conserva sin cambios como referencia. |
| `baseline.ipynb` | Notebook para Colab que clona (o actualiza) este repositorio y ejecuta `baseline.py`. |
| `model.py` | Modelo final, con los pasos de refinamiento acumulados (ver [Refinamiento del modelo](#refinamiento-del-modelo)): MobileNetV2 preentrenada en ImageNet, data augmentation y early stopping. Entrena en dos fases (primero con MobileNetV2 congelada y después con fine-tuning desde la capa 100), evalúa en validación y prueba, guarda el modelo y agrega una fila con las métricas de la corrida a `resultados.csv`. |
| `model.ipynb` | Notebook para Colab que clona (o actualiza) este repositorio y ejecuta `model.py`. |
| `predict.ipynb` | Prueba del modelo (Colab): carga `model.keras` desde Drive, lee las imágenes de `MyDrive/violence-detection/images/` e imprime y muestra la clase predicha con su probabilidad. |
| `predict.py` | Versión en script de la prueba: carga `model.keras` (de la carpeta del repo o, si no está, de Drive) y clasifica las primeras 6 imágenes de `images/`. |
| `images/` | Imágenes propias para probar el modelo con `predict.py`. |
| `Evidencia_modulo07_Kamila.pdf` | Documento de la entrega. |

### Archivos generados (se guardan en Google Drive, `MyDrive/violence-detection/`, no en el repo)

| Archivo | Lo genera | Lo usa |
|---|---|---|
| `emb_mobilenetv2.npy` | `understanding-preparation.ipynb` | el mismo notebook (caché para no recalcular embeddings) |
| `splits.csv` | `understanding-preparation.ipynb` | `baseline.py`, `model.py` |
| `bianculli_frames.csv` | `understanding-preparation.ipynb` | `baseline.py`, `model.py` |
| `bianculli_frames.zip` | `understanding-preparation.ipynb` | `baseline.py`, `model.py` (y el notebook en corridas posteriores) |
| `baseline.keras` | `baseline.py` | — (modelo base de referencia) |
| `baseline_history.csv` | `baseline.py` | — (historial de entrenamiento) |
| `model.keras` | `model.py` | `predict.ipynb`, `predict.py` |
| `model_history.csv` | `model.py` | — (historial de entrenamiento, con una columna `fase`) |
| `resultados.csv` | `model.py` | — (una fila por corrida con las métricas de validación y prueba) |

`baseline.keras`, `model.keras` y los `*_history.csv` se sobrescriben en cada corrida; `resultados.csv` acumula una fila por corrida.

## Dependencia entre archivos

```
understanding-preparation.ipynb
        │  genera splits.csv, bianculli_frames.csv, bianculli_frames.zip  (en Drive)
        ├──────────────────────────────┐
        ▼                              ▼
baseline.py                        model.py
  │  genera baseline.keras,          │  genera model.keras, model_history.csv
  │  baseline_history.csv            │  y agrega una fila a resultados.csv
  ▲                                  ▼
baseline.ipynb                     predict.ipynb / predict.py  ◄── imágenes a probar
(clona el repo y corre               ▲
 baseline.py)                      model.ipynb (clona el repo y corre model.py)
```

`understanding-preparation.ipynb` se corre primero; `baseline.py` y `model.py` son independientes entre sí; `predict` necesita el `model.keras` que genera `model.py`.

## Refinamiento del modelo

Cada paso se agregó a `model.py` sobre el anterior.

| Paso | Cambio | Val accuracy | Test balanced accuracy |
|---|---|---|---|
| Baseline | CNN de 1 capa convolucional + densa (3.6M parámetros) | 0.739 | 0.517 |
| 1 | Early stopping (`val_loss`, paciencia 5) | 0.722 | 0.444 |
| 2 | 3 bloques convolucionales + `GlobalAveragePooling2D` + `Dropout` (110k parámetros) | 0.763 | 0.409 |
| 3 | Data augmentation (flip, rotación, zoom, brillo y contraste) | 0.710 | 0.510 |
| 4 | Transfer learning con MobileNetV2 congelada | 0.890 | 0.492 |
| 5 | Fine-tuning de MobileNetV2 desde la capa 100 (learning rate 1e-5) | 0.901 | 0.501 |

La validación es con Kaggle y la prueba con Bianculli. La balanced accuracy es el promedio del recall de las dos clases; 0.5 equivale a adivinar.

## Cómo correr cada archivo

Todo está pensado para **Google Colab** con Google Drive montado. Conviene activar GPU en *Entorno de ejecución → Cambiar tipo de entorno de ejecución*.

### 1. `understanding-preparation.ipynb`

1. Abrir el notebook en Colab.
2. Ejecutar todas las celdas (*Entorno de ejecución → Ejecutar todas*). Pedirá permiso para montar Drive.
3. Al terminar, en `MyDrive/violence-detection/` quedan `splits.csv`, `bianculli_frames.csv`, `bianculli_frames.zip` y `emb_mobilenetv2.npy`.

Fuera de Colab el notebook guarda los archivos en la carpeta actual (`USAR_DRIVE` se ignora).

### 2. `baseline.py` (opcional, modelo de referencia)

Requiere los archivos del paso 1 en `MyDrive/violence-detection/`. Abrir `baseline.ipynb` en Colab y ejecutarlo, o en una celda de Colab:

```python
!git clone https://github.com/kamimartinez/violence-detection.git /content/violence-detection
%run /content/violence-detection/baseline.py
```

Descarga el dataset de Kaggle, descomprime los fotogramas de prueba, entrena y guarda `baseline.keras` y `baseline_history.csv` en Drive. Este script monta Drive siempre, así que solo corre en Colab.

### 3. `model.py`

Requiere los archivos del paso 1 en `MyDrive/violence-detection/`. Abrir `model.ipynb` en Colab y ejecutarlo, o en una celda de Colab:

```python
!git clone https://github.com/kamimartinez/violence-detection.git /content/violence-detection
%run /content/violence-detection/model.py
```

La primera vez descarga los pesos de MobileNetV2. Guarda `model.keras` y `model_history.csv` en Drive y agrega una fila a `resultados.csv`. Antes de cada corrida, cambiar `CORRIDA` al inicio de `model.py` para identificarla en `resultados.csv`. Este script monta Drive siempre, así que solo corre en Colab.

### 4. `predict.ipynb`

Requiere `model.keras` en `MyDrive/violence-detection/`. Subir las imágenes a probar a `MyDrive/violence-detection/images/` (la carpeta se crea sola la primera vez que se corre el notebook), abrir el notebook en Colab y ejecutar todas las celdas.

Se clasifican todas las imágenes `.jpg`, `.jpeg`, `.png`, `.bmp` o `.webp` de esa carpeta.
