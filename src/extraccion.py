
from pathlib import Path
import time
import gc

import numpy as np
import keras

from keras.applications import MobileNetV2, ResNet50
from keras.applications.mobilenet_v2 import preprocess_input as mobilenet_preprocess
from keras.applications.resnet import preprocess_input as resnet_preprocess

# ============================================================
# CONFIGURACIÓN
# ============================================================

RESULT_DIR = Path("resultados")
RESULT_DIR.mkdir(exist_ok=True)

BATCH_SIZE = 32
SPLITS = ["train", "val", "test"]

# ============================================================
# DEFINICIÓN DE ARQUITECTURAS
# ============================================================

def crear_modelo(nombre):

    if nombre == "mobilenetv2_1.0":
        modelo = MobileNetV2(
            weights="imagenet",
            include_top=False,
            pooling="avg",
            alpha=1.0,
            input_shape=(96, 96, 3)
        )
        preprocesamiento = mobilenet_preprocess

    elif nombre == "mobilenetv2_0.35":
        modelo = MobileNetV2(
            weights="imagenet",
            include_top=False,
            pooling="avg",
            alpha=0.35,
            input_shape=(96, 96, 3)
        )
        preprocesamiento = mobilenet_preprocess

    elif nombre == "resnet50":
        modelo = ResNet50(
            weights="imagenet",
            include_top=False,
            pooling="avg",
            input_shape=(96, 96, 3)
        )
        preprocesamiento = resnet_preprocess

    else:
        raise ValueError(f"Arquitectura desconocida: {nombre}")

    modelo.trainable = False

    return modelo, preprocesamiento


# ============================================================
# EXTRACCIÓN POR LOTES
# ============================================================

def extraer_caracteristicas(modelo, preprocesamiento, images):

    caracteristicas = []

    total = len(images)

    for inicio in range(0, total, BATCH_SIZE):

        fin = min(inicio + BATCH_SIZE, total)

        batch = images[inicio:fin].astype(np.float32)

        batch = preprocesamiento(batch)

        salida = modelo.predict(
            batch,
            verbose=0
        )

        caracteristicas.append(
            np.asarray(salida, dtype=np.float32)
        )

        if fin % 1000 < BATCH_SIZE or fin == total:
            print(f"Procesadas: {fin}/{total}")

    return np.concatenate(caracteristicas, axis=0)


# ============================================================
# EJECUCIÓN PRINCIPAL
# ============================================================

def ejecutar_extraccion(nombre):

    print("\n" + "=" * 65)
    print(f"EXTRACCIÓN: {nombre}")
    print("=" * 65)

    modelo, preprocesamiento = crear_modelo(nombre)

    print("Entrada:", modelo.input_shape)
    print("Salida:", modelo.output_shape)
    print("Parámetros:", modelo.count_params())
    print("Entrenamiento de pesos:", modelo.trainable)

    for split in SPLITS:

        archivo = RESULT_DIR / f"bloodmnist_{split}_96.npz"

        with np.load(archivo) as datos:
            images = datos["images"]
            labels = datos["labels"]

        print(f"\nConjunto: {split}")
        print("Imágenes:", images.shape)

        inicio = time.perf_counter()

        features = extraer_caracteristicas(
            modelo,
            preprocesamiento,
            images
        )

        tiempo = time.perf_counter() - inicio

        salida = RESULT_DIR / f"{nombre}_{split}_features.npz"

        np.savez_compressed(
            salida,
            features=features,
            labels=labels
        )

        print("Características:", features.shape)
        print("Tiempo:", round(tiempo, 2), "segundos")
        print("Archivo:", salida)

    del modelo
    keras.backend.clear_session()
    gc.collect()


if __name__ == "__main__":

    arquitecturas = [
        "mobilenetv2_1.0",
        "mobilenetv2_0.35",
        "resnet50"
    ]

    for arquitectura in arquitecturas:
        ejecutar_extraccion(arquitectura)

    print("\n" + "=" * 65)
    print("EXTRACCIÓN DE LAS TRES ARQUITECTURAS COMPLETADA")
    print("=" * 65)
