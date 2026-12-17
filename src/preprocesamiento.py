
from pathlib import Path

import numpy as np
from PIL import Image
from medmnist import INFO
import medmnist

# ============================================================
# CONFIGURACIÓN
# ============================================================

DATA_DIR = Path("data")
RESULT_DIR = Path("resultados")
IMAGE_SIZE = (96, 96)

RESULT_DIR.mkdir(exist_ok=True)

# Cargar información de BloodMNIST
info = INFO["bloodmnist"]
DataClass = getattr(medmnist, info["python_class"])


def cargar_dataset(split):
    """Carga un conjunto de BloodMNIST."""
    dataset = DataClass(
        split=split,
        root=str(DATA_DIR),
        download=False
    )

    images = np.asarray(dataset.imgs)
    labels = np.asarray(dataset.labels).reshape(-1)

    return images, labels


def redimensionar_imagenes(images):
    """Redimensiona imágenes RGB a 96x96."""
    resized = []

    for image in images:
        pil_image = Image.fromarray(image.astype(np.uint8))
        pil_image = pil_image.resize(
            IMAGE_SIZE,
            Image.Resampling.BILINEAR
        )
        resized.append(np.asarray(pil_image))

    return np.asarray(resized, dtype=np.uint8)


def preprocesar_mobilenet(images):
    """Preprocesamiento específico de MobileNetV2."""
    images = images.astype(np.float32)
    return (images / 127.5) - 1.0


def preprocesar_resnet(images):
    """Preprocesamiento específico de ResNet50."""
    from keras.applications.resnet import preprocess_input
    return preprocess_input(images.astype(np.float32))


# ============================================================
# EJECUCIÓN
# ============================================================

if __name__ == "__main__":

    print("=" * 60)
    print("PREPROCESAMIENTO DE BLOODMNIST")
    print("=" * 60)

    for split in ["train", "val", "test"]:

        images, labels = cargar_dataset(split)
        resized = redimensionar_imagenes(images)

        print(f"\nConjunto: {split}")
        print("Imágenes originales:", images.shape)
        print("Imágenes redimensionadas:", resized.shape)
        print("Etiquetas:", labels.shape)
        print("Tipo de dato:", resized.dtype)

        # Guardar imágenes redimensionadas y etiquetas
        np.savez_compressed(
            RESULT_DIR / f"bloodmnist_{split}_96.npz",
            images=resized,
            labels=labels
        )

    print("\nPREPROCESAMIENTO COMPLETADO")
