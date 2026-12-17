
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# ============================================================
# CONFIGURACIÓN
# ============================================================

BASE_DIR = Path(__file__).resolve().parent.parent
RESULTADOS = BASE_DIR / "resultados"
EVIDENCIAS = BASE_DIR / "evidencias"

EVIDENCIAS.mkdir(exist_ok=True)

CLASES = [
    "Basophil",
    "Eosinophil",
    "Erythroblast",
    "Immature granulocytes",
    "Lymphocyte",
    "Monocyte",
    "Neutrophil",
    "Platelet"
]

MODELOS = {
    "mobilenetv2_1.0": {
        "nombre": "MobileNetV2 α=1.0",
        "parametros": 2257984,
        "dimensiones": 1280,
        "accuracy": 0.8419,
        "f1_macro": 0.8235
    },
    "mobilenetv2_0.35": {
        "nombre": "MobileNetV2 α=0.35",
        "parametros": 410208,
        "dimensiones": 1280,
        "accuracy": 0.8442,
        "f1_macro": 0.8238
    },
    "resnet50": {
        "nombre": "ResNet50",
        "parametros": 23587712,
        "dimensiones": 2048,
        "accuracy": 0.8442,
        "f1_macro": 0.8258
    }
}


# ============================================================
# 1. EVALUACIÓN DEL TAMAÑO DE LOS MENSAJES
# ============================================================

print("\n" + "=" * 65)
print("EVALUACIÓN DEL TAMAÑO DE LOS MENSAJES")
print("=" * 65)

tamanos = []

# Imagen original
tamanos.append({
    "Representación": "Imagen original 28x28 RGB",
    "Dimensiones": "28x28x3",
    "Formato": "uint8",
    "Bytes": 28 * 28 * 3
})

# Imagen redimensionada
tamanos.append({
    "Representación": "Imagen redimensionada 96x96 RGB",
    "Dimensiones": "96x96x3",
    "Formato": "uint8",
    "Bytes": 96 * 96 * 3
})

# Vectores de características
for clave, modelo in MODELOS.items():
    dimensiones = modelo["dimensiones"]

    tamanos.append({
        "Representación": modelo["nombre"],
        "Dimensiones": dimensiones,
        "Formato": "float32",
        "Bytes": dimensiones * 4
    })

    tamanos.append({
        "Representación": modelo["nombre"],
        "Dimensiones": dimensiones,
        "Formato": "float16",
        "Bytes": dimensiones * 2
    })

df_tamanos = pd.DataFrame(tamanos)
df_tamanos["KB"] = df_tamanos["Bytes"] / 1024

print(df_tamanos.to_string(index=False))

df_tamanos.to_csv(
    RESULTADOS / "comparacion_tamanos_mensajes.csv",
    index=False
)


# ============================================================
# 2. COMPARACIÓN DE PARÁMETROS Y MEMORIA
# ============================================================

print("\n" + "=" * 65)
print("PARÁMETROS Y TAMAÑO TEÓRICO DE PESOS")
print("=" * 65)

datos_modelos = []

for clave, modelo in MODELOS.items():
    memoria = modelo["parametros"] * 4

    datos_modelos.append({
        "Modelo": modelo["nombre"],
        "Parámetros": modelo["parametros"],
        "Pesos float32 (bytes)": memoria,
        "Pesos float32 (MB)": memoria / (1024 ** 2)
    })

df_modelos = pd.DataFrame(datos_modelos)

print(df_modelos.to_string(index=False))

df_modelos.to_csv(
    RESULTADOS / "comparacion_parametros.csv",
    index=False
)


# ============================================================
# 3. GRÁFICA COMPARATIVA DE ACCURACY Y F1 MACRO
# ============================================================

nombres = [m["nombre"] for m in MODELOS.values()]
accuracy = [m["accuracy"] for m in MODELOS.values()]
f1 = [m["f1_macro"] for m in MODELOS.values()]

x = np.arange(len(nombres))
ancho = 0.35

plt.figure(figsize=(10, 6))

plt.bar(
    x - ancho / 2,
    accuracy,
    ancho,
    label="Accuracy"
)

plt.bar(
    x + ancho / 2,
    f1,
    ancho,
    label="F1 macro"
)

plt.xticks(x, nombres)
plt.ylim(0, 1)
plt.ylabel("Puntuación")
plt.title("Comparación de desempeño de arquitecturas")
plt.legend()
plt.grid(axis="y", alpha=0.3)

plt.tight_layout()

plt.savefig(
    EVIDENCIAS / "comparacion_desempeno.png",
    dpi=300
)

plt.close()


# ============================================================
# 4. MATRICES DE CONFUSIÓN
# ============================================================

print("\n" + "=" * 65)
print("GENERACIÓN DE MATRICES DE CONFUSIÓN")
print("=" * 65)

for clave, modelo in MODELOS.items():

    ruta = RESULTADOS / f"{clave}_matriz_confusion.npy"

    if not ruta.exists():
        print(f"No se encontró la matriz: {ruta.name}")
        continue

    matriz = np.load(ruta)

    plt.figure(figsize=(10, 8))

    plt.imshow(matriz, interpolation="nearest")
    plt.title(f"Matriz de confusión - {modelo['nombre']}")
    plt.colorbar()

    posiciones = np.arange(len(CLASES))

    plt.xticks(
        posiciones,
        CLASES,
        rotation=45,
        ha="right"
    )

    plt.yticks(posiciones, CLASES)

    plt.xlabel("Clase predicha")
    plt.ylabel("Clase real")

    for i in range(matriz.shape[0]):
        for j in range(matriz.shape[1]):
            plt.text(
                j,
                i,
                str(matriz[i, j]),
                ha="center",
                va="center",
                fontsize=8
            )

    plt.tight_layout()

    archivo = EVIDENCIAS / f"matriz_confusion_{clave}.png"

    plt.savefig(
        archivo,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    print(f"Generada: {archivo.name}")


# ============================================================
# 5. RESUMEN FINAL
# ============================================================

print("\n" + "=" * 65)
print("EVALUACIÓN COMPLETADA")
print("=" * 65)

print("\nArchivos generados en resultados/:")
print("- comparacion_tamanos_mensajes.csv")
print("- comparacion_parametros.csv")

print("\nArchivos generados en evidencias/:")
print("- comparacion_desempeno.png")
print("- matrices de confusión de los tres modelos")

print("\nTodos los modelos fueron evaluados.")
