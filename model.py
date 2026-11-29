# CNN sencilla para clasificar violencia / no violencia
# Paso 1 del refinamiento: early stopping
# Paso 2: 3 bloques convolucionales + GlobalAveragePooling2D + Dropout
# Paso 3: data augmentation
# Paso 4: transfer learning con MobileNetV2 (base congelada)
# Paso 5: fine-tuning de las últimas capas de MobileNetV2

import os
import shutil
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from PIL import Image

import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D, Dropout, Rescaling, BatchNormalization
from tensorflow.keras.layers import RandomFlip, RandomRotation, RandomZoom, RandomBrightness, RandomContrast
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint

print("TensorFlow", tf.__version__)

np.random.seed(42)
tf.random.set_seed(42)

IMG = 128          # tamaño de las imágenes (128 x 128)
EPOCHS = 40        # máximo; early stopping decide cuándo parar
EPOCHS_FT = 20     # máximo de épocas del fine-tuning
FINE_TUNE_AT = 100 # las capas de MobileNetV2 antes de esta se quedan congeladas
CORRIDA = "Paso 5: fine-tuning MobileNetV2 (desde la capa 100)"   # nombre de la corrida en resultados.csv


# Rutas
from google.colab import drive
drive.mount("/content/drive")

DRIVE = "/content/drive/MyDrive/violence-detection"
FRAMES_DIR = "/content/bianculli_frames"

import kagglehub
path = kagglehub.dataset_download("abdulmananraja/real-life-violence-situations")
DATA_DIR = os.path.join(path, "new_violence")
print("Kaggle:", DATA_DIR)

if not os.path.exists(FRAMES_DIR):
    print("Descomprimiendo fotogramas de prueba...")
    shutil.unpack_archive(os.path.join(DRIVE, "bianculli_frames.zip"), FRAMES_DIR)
print("Bianculli:", FRAMES_DIR)


# Cargar los datos
labels = ["non_violence", "violence"]

splits = pd.read_csv(os.path.join(DRIVE, "splits.csv"))
prueba = pd.read_csv(os.path.join(DRIVE, "bianculli_frames.csv"))
print("splits.csv:", splits.shape)
print("bianculli_frames.csv:", prueba.shape)


def cargar_imagenes(carpeta, archivos):
    imagenes = np.zeros((len(archivos), IMG, IMG, 3), dtype=np.uint8)
    for i, archivo in enumerate(archivos):
        imagen = Image.open(os.path.join(carpeta, archivo)).convert("RGB").resize((IMG, IMG))
        imagenes[i] = np.array(imagen)
        if (i + 1) % 2000 == 0:
            print(f"  {i + 1} / {len(archivos)}")
    return imagenes


train = splits[splits["split"] == "train"]
val = splits[splits["split"] == "val"]

print("Cargando train...")
train_images = cargar_imagenes(DATA_DIR, train["archivo"])
train_labels = np.array([labels.index(c) for c in train["clase"]])

print("Cargando val...")
val_images = cargar_imagenes(DATA_DIR, val["archivo"])
val_labels = np.array([labels.index(c) for c in val["clase"]])

print("Cargando test...")
test_images = cargar_imagenes(FRAMES_DIR, prueba["archivo"])
test_labels = np.array([labels.index(c) for c in prueba["clase"]])

print("train:", train_images.shape, train_labels.shape)
print("val:  ", val_images.shape, val_labels.shape)
print("test: ", test_images.shape, test_labels.shape)

for nombre, y in [("train", train_labels), ("val", val_labels), ("test", test_labels)]:
    print(nombre, "->", dict(zip(labels, np.bincount(y).tolist())))

# Escalar los valores entre 0 y 1
train_images = train_images.astype("float32") / 255.0
val_images = val_images.astype("float32") / 255.0
test_images = test_images.astype("float32") / 255.0
print("Valores de pixel entre", train_images.min(), "y", train_images.max())

# Mostrar una imagen
plt.imshow(train_images[0])
plt.show()
print(f"label : {labels[train_labels[0]]}")


# MobileNetV2 preentrenada en ImageNet, sin su capa de clasificación
base = tf.keras.applications.MobileNetV2(input_shape=(IMG, IMG, 3),
                                         include_top=False, weights="imagenet")
base.trainable = False   # se congela


# Construir el modelo
model = Sequential([
    tf.keras.Input(shape=(IMG, IMG, 3)),
    # Data augmentation
    RandomFlip("horizontal"),
    RandomRotation(0.05),
    RandomZoom(0.1),
    RandomBrightness(0.2, value_range=(0, 1)),
    RandomContrast(0.2),
    # MobileNetV2 espera valores entre -1 y 1
    Rescaling(2.0, offset=-1.0),
    base,
    GlobalAveragePooling2D(),
    Dense(128, activation="relu"),
    Dropout(0.5),
    Dense(2)
])

model.summary()


# Compilar
model.compile(optimizer="adam",
              loss=tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True),
              metrics=["accuracy"])

print("loss:", model.loss.name)
print("optimizer:", model.optimizer.name)
print("learning rate:", float(model.optimizer.learning_rate.numpy()))


# Early stopping: se detiene cuando val_loss deja de bajar y regresa a los mejores pesos
early_stopping = EarlyStopping(monitor="val_loss", patience=5,
                               restore_best_weights=True, verbose=1)


# Guarda los pesos con el menor val_loss de las dos fases
ruta_pesos = "/content/mejores_pesos.weights.h5"
checkpoint = ModelCheckpoint(ruta_pesos, monitor="val_loss",
                             save_best_only=True, save_weights_only=True)


# Fase 1: entrenar solo las capas nuevas (base congelada)
print("Entrenando...")
history = model.fit(train_images, train_labels, epochs=EPOCHS,
                    validation_data=(val_images, val_labels),
                    callbacks=[early_stopping, checkpoint])
epocas_fase1 = len(history.history["loss"])


# Fase 2: fine-tuning de las últimas capas de MobileNetV2
base.trainable = True
for capa in base.layers[:FINE_TUNE_AT]:
    capa.trainable = False
# Las capas BatchNormalization se quedan congeladas para no cambiar sus estadísticas
for capa in base.layers:
    if isinstance(capa, BatchNormalization):
        capa.trainable = False

print("Capas de MobileNetV2 entrenables:", sum(c.trainable for c in base.layers), "de", len(base.layers))
print("Parámetros entrenables:", int(sum(np.prod(w.shape) for w in model.trainable_weights)))

# Learning rate más bajo para no deshacer lo que ya aprendió MobileNetV2
model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=1e-5),
              loss=tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True),
              metrics=["accuracy"])

print("Fine-tuning...")
history_ft = model.fit(train_images, train_labels, epochs=EPOCHS_FT,
                       validation_data=(val_images, val_labels),
                       callbacks=[early_stopping, checkpoint])

# Regresar a los pesos con el menor val_loss de las dos fases
model.load_weights(ruta_pesos)

df = pd.concat([pd.DataFrame(history.history), pd.DataFrame(history_ft.history)], ignore_index=True)
df["fase"] = ["base congelada"] * epocas_fase1 + ["fine-tuning"] * (len(df) - epocas_fase1)
print(df)
print("Épocas entrenadas:", len(df), f"({epocas_fase1} con la base congelada + {len(df) - epocas_fase1} de fine-tuning)")
print("Mejor época (val_loss mínimo):", df["val_loss"].idxmin() + 1)

df.plot(y=["loss", "val_loss"], title="Loss vs Epoch")
plt.show()

df.plot(y=["accuracy", "val_accuracy"], title="Accuracy vs Epoch")
plt.show()


# Evaluar
print("Evaluando en val...")
val_loss, val_acc = model.evaluate(val_images, val_labels)
print("val loss", val_loss)
print("val acc", val_acc)

print("Evaluando en test...")
test_loss, test_acc = model.evaluate(test_images, test_labels)
print("test loss", test_loss)
print("test acc", test_acc)


# Predicción de una imagen al azar del test
random_inx = np.random.choice(test_images.shape[0])
test_image = test_images[random_inx]

plt.imshow(test_image)
plt.show()
print(f"Label: {labels[test_labels[random_inx]]}")

pred = model.predict(test_image[np.newaxis, ...])
print("Model", labels[np.argmax(pred)])
print(pred)

pd.DataFrame(pred, columns=labels).plot.bar()
plt.show()


# Guardar
model.save(os.path.join(DRIVE, "model.keras"))
df.to_csv(os.path.join(DRIVE, "model_history.csv"), index=False)
print("Modelo guardado en", os.path.join(DRIVE, "model.keras"))

from sklearn.metrics import confusion_matrix, classification_report
from sklearn.metrics import f1_score, balanced_accuracy_score, recall_score

# Resultados de la corrida (se agregan como una fila a resultados.csv)
resultado = {
    "corrida": "PASO3",
    "fecha": pd.Timestamp.now(tz="America/Mexico_City").strftime("%Y-%m-%d %H:%M"),
    "parametros": model.count_params(),
    "epocas": len(df),
    "mejor_epoca": int(df["val_loss"].idxmin()) + 1,
    "val_loss": val_loss, "val_acc": val_acc,
    "test_loss": test_loss, "test_acc": test_acc,
}

for nombre, imagenes, y in [("val", val_images, val_labels), ("test", test_images, test_labels)]:
    pred_clase = np.argmax(model.predict(imagenes, verbose=0), axis=1)
    print(f"\nMatriz de confusión ({nombre}):")
    print(pd.DataFrame(confusion_matrix(y, pred_clase), index=labels, columns=labels))
    print(classification_report(y, pred_clase, target_names=labels, digits=3))

    recall = recall_score(y, pred_clase, average=None)
    resultado[f"{nombre}_macro_f1"] = f1_score(y, pred_clase, average="macro")
    resultado[f"{nombre}_balanced_acc"] = balanced_accuracy_score(y, pred_clase)
    resultado[f"{nombre}_recall_non_violence"] = recall[0]
    resultado[f"{nombre}_recall_violence"] = recall[1]
    resultado[f"{nombre}_pred_violence"] = int(pred_clase.sum())


# Guardar resultados
ruta_resultados = os.path.join(DRIVE, "resultados.csv")
fila = pd.DataFrame([resultado])
if os.path.exists(ruta_resultados):
    fila = pd.concat([pd.read_csv(ruta_resultados), fila], ignore_index=True)
fila.to_csv(ruta_resultados, index=False)
print(f"\nResultados agregados a {ruta_resultados}")
print(fila.round(3).to_string(index=False))