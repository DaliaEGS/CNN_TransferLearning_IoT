
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
import medmnist
from medmnist import INFO

# Configuración
DATA_DIR = Path("data")
RESULT_DIR = Path("resultados")
EVIDENCE_DIR = Path("evidencias")

RESULT_DIR.mkdir(exist_ok=True)
EVIDENCE_DIR.mkdir(exist_ok=True)

info = INFO["bloodmnist"]
DataClass = getattr(medmnist, info["python_class"])

dataset = DataClass(
    split="train",
    root=str(DATA_DIR),
    download=False
)

labels = np.asarray(dataset.labels).reshape(-1)
images = dataset.imgs

class_names = info["label"]

# 1. Distribución de clases
unique, counts = np.unique(labels, return_counts=True)

plt.figure(figsize=(12, 5))
plt.bar(
    [class_names[str(i)] for i in unique],
    counts
)
plt.title("Distribución de clases - BloodMNIST")
plt.xlabel("Tipo de célula")
plt.ylabel("Número de imágenes")
plt.xticks(rotation=35, ha="right")
plt.tight_layout()
plt.savefig(RESULT_DIR / "distribucion_clases.png", dpi=300)
plt.close()

# 2. Muestras representativas
fig, axes = plt.subplots(2, 4, figsize=(12, 7))

for clase, ax in enumerate(axes.flat):
    indices = np.where(labels == clase)[0]
    idx = indices[0]

    ax.imshow(images[idx])
    ax.set_title(class_names[str(clase)])
    ax.axis("off")

plt.suptitle("Muestras de las ocho clases de BloodMNIST")
plt.tight_layout()
plt.savefig(EVIDENCE_DIR / "muestras_bloodmnist.png", dpi=300)
plt.close()

print("=" * 55)
print("EXPLORACIÓN VISUAL COMPLETADA")
print("=" * 55)
print("Resolución:", images.shape[1:3])
print("Canales:", images.shape[3])
print("Clases:", len(unique))
print("Gráfica:", RESULT_DIR / "distribucion_clases.png")
print("Muestras:", EVIDENCE_DIR / "muestras_bloodmnist.png")
