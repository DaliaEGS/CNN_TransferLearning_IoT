
from pathlib import Path
import medmnist
from medmnist import INFO
import numpy as np

# Configuración
DATA_DIR = Path("data")
DATA_DIR.mkdir(exist_ok=True)

DATASET = "bloodmnist"
info = INFO[DATASET]
DataClass = getattr(medmnist, info["python_class"])

print("=" * 60)
print("DESCARGA Y EXPLORACIÓN DE BLOODMNIST")
print("=" * 60)

# Descargar conjuntos
train_dataset = DataClass(
    split="train",
    root=str(DATA_DIR),
    download=True
)

val_dataset = DataClass(
    split="val",
    root=str(DATA_DIR),
    download=True
)

test_dataset = DataClass(
    split="test",
    root=str(DATA_DIR),
    download=True
)

# Información general
print("\nINFORMACIÓN DEL DATASET")
print("Nombre:", info["python_class"])
print("Clases:", info["label"])

print("\nDISTRIBUCIÓN")
for nombre, dataset in [
    ("Entrenamiento", train_dataset),
    ("Validación", val_dataset),
    ("Prueba", test_dataset)
]:
    images = dataset.imgs
    labels = np.asarray(dataset.labels).reshape(-1)

    print(f"\n{nombre}:")
    print("Imágenes:", len(images))
    print("Dimensiones:", images.shape)
    print("Etiquetas:", labels.shape)

    unique, counts = np.unique(labels, return_counts=True)
    for clase, cantidad in zip(unique, counts):
        print(f"  Clase {clase}: {cantidad}")

print("\nDESCARGA Y EXPLORACIÓN COMPLETADAS")
