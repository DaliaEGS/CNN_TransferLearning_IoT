
from pathlib import Path
import time
import json

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report,
    confusion_matrix
)
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

# ============================================================
# CONFIGURACIÓN
# ============================================================

RESULT_DIR = Path("resultados")
RESULT_DIR.mkdir(exist_ok=True)

ARQUITECTURAS = [
    "mobilenetv2_1.0",
    "mobilenetv2_0.35",
    "resnet50"
]

NOMBRES_CLASES = [
    "basophil",
    "eosinophil",
    "erythroblast",
    "immature_granulocytes",
    "lymphocyte",
    "monocyte",
    "neutrophil",
    "platelet"
]


def cargar_caracteristicas(arquitectura, split):

    archivo = RESULT_DIR / f"{arquitectura}_{split}_features.npz"

    with np.load(archivo) as datos:
        X = datos["features"]
        y = datos["labels"]

    return X, y


def entrenar_y_evaluar(arquitectura):

    print("\n" + "=" * 65)
    print(f"CLASIFICACIÓN: {arquitectura}")
    print("=" * 65)

    X_train, y_train = cargar_caracteristicas(arquitectura, "train")
    X_val, y_val = cargar_caracteristicas(arquitectura, "val")
    X_test, y_test = cargar_caracteristicas(arquitectura, "test")

    print("Entrenamiento:", X_train.shape)
    print("Validación:", X_val.shape)
    print("Prueba:", X_test.shape)

    # La misma cabeza clasificadora para los tres modelos.
    clasificador = make_pipeline(
        StandardScaler(),
        LogisticRegression(
            max_iter=1000,
            solver="lbfgs",
            class_weight="balanced",
            random_state=42
        )
    )

    # Entrenamiento
    inicio = time.perf_counter()
    clasificador.fit(X_train, y_train)
    tiempo_entrenamiento = time.perf_counter() - inicio

    # Validación
    pred_val = clasificador.predict(X_val)

    accuracy_val = accuracy_score(y_val, pred_val)
    f1_val = f1_score(y_val, pred_val, average="macro")

    # Prueba final
    inicio = time.perf_counter()
    pred_test = clasificador.predict(X_test)
    tiempo_inferencia = time.perf_counter() - inicio

    accuracy_test = accuracy_score(y_test, pred_test)
    f1_test = f1_score(y_test, pred_test, average="macro")

    matriz = confusion_matrix(y_test, pred_test)

    reporte = classification_report(
        y_test,
        pred_test,
        target_names=NOMBRES_CLASES,
        output_dict=True,
        zero_division=0
    )

    print("\nRESULTADOS")
    print("-" * 50)
    print(f"Accuracy validación: {accuracy_val:.4f}")
    print(f"F1 macro validación: {f1_val:.4f}")
    print(f"Accuracy prueba: {accuracy_test:.4f}")
    print(f"F1 macro prueba: {f1_test:.4f}")
    print(f"Tiempo entrenamiento: {tiempo_entrenamiento:.2f} s")
    print(f"Tiempo inferencia: {tiempo_inferencia:.4f} s")

    print("\nREPORTE POR CLASE")
    print(classification_report(
        y_test,
        pred_test,
        target_names=NOMBRES_CLASES,
        zero_division=0
    ))

    # Guardar matriz y reporte
    np.save(
        RESULT_DIR / f"{arquitectura}_matriz_confusion.npy",
        matriz
    )

    with open(
        RESULT_DIR / f"{arquitectura}_reporte.json",
        "w",
        encoding="utf-8"
    ) as archivo:
        json.dump(reporte, archivo, indent=4, ensure_ascii=False)

    # Resumen de resultados
    return {
        "modelo": arquitectura,
        "accuracy_val": accuracy_val,
        "f1_macro_val": f1_val,
        "accuracy_test": accuracy_test,
        "f1_macro_test": f1_test,
        "tiempo_entrenamiento_s": tiempo_entrenamiento,
        "tiempo_inferencia_s": tiempo_inferencia
    }


if __name__ == "__main__":

    resultados = []

    for arquitectura in ARQUITECTURAS:
        resultado = entrenar_y_evaluar(arquitectura)
        resultados.append(resultado)

    # Tabla comparativa
    import csv

    archivo_csv = RESULT_DIR / "comparacion_clasificadores.csv"

    with open(archivo_csv, "w", newline="", encoding="utf-8") as archivo:
        escritor = csv.DictWriter(
            archivo,
            fieldnames=resultados[0].keys()
        )
        escritor.writeheader()
        escritor.writerows(resultados)

    print("\n" + "=" * 65)
    print("COMPARACIÓN FINAL")
    print("=" * 65)

    for resultado in resultados:
        print(
            f"{resultado['modelo']:22} | "
            f"Accuracy: {resultado['accuracy_test']:.4f} | "
            f"F1 macro: {resultado['f1_macro_test']:.4f}"
        )

    print("\nResultados guardados en:", archivo_csv)
