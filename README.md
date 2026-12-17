# Comparación de arquitecturas CNN mediante Transfer Learning para IoT médica

## 1. Descripción del proyecto

Este proyecto implementa una evaluación comparativa de tres arquitecturas de redes neuronales convolucionales (CNN) mediante Transfer Learning, utilizando el conjunto de datos **BloodMNIST**.

El objetivo es analizar el equilibrio entre desempeño de clasificación y eficiencia computacional, considerando su posible aplicación en entornos de IoT médica, donde los recursos de procesamiento, memoria y transmisión de datos pueden ser limitados.

Se utilizan tres extractores de características preentrenados con ImageNet:

- MobileNetV2 con factor de ancho α = 1.0.
- MobileNetV2 con factor de ancho α = 0.35.
- ResNet50.

Los extractores permanecen congelados y se utiliza una misma cabeza clasificadora para comparar las representaciones obtenidas.

## 2. Objetivos

### Objetivo general

Comparar el desempeño y la eficiencia de diferentes arquitecturas CNN mediante Transfer Learning para la clasificación de imágenes microscópicas de células sanguíneas, considerando su potencial implementación en sistemas de IoT médica.

### Objetivos específicos

- Explorar y preparar el conjunto de datos BloodMNIST.
- Implementar tres extractores de características preentrenados con ImageNet.
- Obtener representaciones vectoriales de las imágenes mediante cada arquitectura.
- Evaluar la clasificación utilizando una misma metodología.
- Comparar accuracy, F1 macro, parámetros y tiempos de procesamiento.
- Estimar el tamaño de los datos transmitidos mediante imágenes y vectores de características.
- Analizar las ventajas y limitaciones de cada arquitectura para escenarios con recursos restringidos.

## 3. Conjunto de datos

Se utiliza **BloodMNIST**, perteneciente a MedMNIST.

Características del conjunto de datos:

| Característica | Valor |
|---|---:|
| Total de imágenes | 17,092 |
| Clases | 8 |
| Resolución original | 28 × 28 |
| Canales | 3 (RGB) |
| Entrenamiento | 11,959 |
| Validación | 1,712 |
| Prueba | 3,421 |

### Clases

1. Basophil
2. Eosinophil
3. Erythroblast
4. Immature granulocytes
5. Lymphocyte
6. Monocyte
7. Neutrophil
8. Platelet

Las imágenes se redimensionaron a 96 × 96 píxeles para adaptarlas a las entradas de las arquitecturas CNN seleccionadas.

## 4. Arquitecturas evaluadas

### MobileNetV2 α = 1.0

Arquitectura ligera que utiliza convoluciones separables en profundidad y bloques residuales invertidos para reducir el costo computacional.

### MobileNetV2 α = 0.35

Utiliza el mismo diseño general de MobileNetV2, pero reduce el número de canales internos mediante un factor de ancho menor. Esto disminuye significativamente sus parámetros y requerimientos de memoria.

### ResNet50

Arquitectura profunda basada en conexiones residuales que facilitan el entrenamiento de redes con múltiples capas. Se utiliza como referencia para comparar desempeño y costo computacional.

### Configuración experimental

- Pesos preentrenados: ImageNet.
- Extractores: congelados (`trainable=False`).
- Entrada: 96 × 96 × 3.
- Pooling: Global Average Pooling.
- Extracción por lotes: batch size de 32.
- Clasificación: regresión logística.
- Normalización: StandardScaler.
- Solver: LBFGS.
- Iteraciones máximas: 1000.
- Balanceo de clases: `class_weight="balanced"`.

## 5. Metodología

El flujo experimental se compone de las siguientes etapas:

1. Descarga de BloodMNIST.
2. Exploración visual y distribución de clases.
3. Redimensionamiento de imágenes a 96 × 96.
4. Carga de arquitecturas preentrenadas con ImageNet.
5. Congelamiento de los extractores.
6. Extracción de características para entrenamiento, validación y prueba.
7. Entrenamiento de una cabeza clasificadora común.
8. Evaluación mediante métricas de clasificación.
9. Comparación de parámetros y tiempos.
10. Estimación del tamaño de mensajes para transmisión.

### Flujo general

```text
BloodMNIST
    |
    v
Exploración y preprocesamiento
    |
    v
Imágenes 96 x 96 x 3
    |
    +-------------------+
    |         |         |
    v         v         v
 MobileNetV2  MobileNetV2  ResNet50
   alpha 1.0   alpha 0.35
    |         |         |
    v         v         v
 Extracción de características
    |         |         |
    v         v         v
 Vectores de características
    |         |         |
    v         v         v
 Clasificador común
    |         |         |
    +---------+---------+
              |
              v
       Evaluación comparativa
```

## 6. Resultados experimentales

### 6.1 Desempeño de clasificación

Resultados obtenidos en el conjunto de prueba:

| Modelo | Accuracy | F1 macro |
|---|---:|---:|
| MobileNetV2 α = 1.0 | 84.19 % | 82.35 % |
| MobileNetV2 α = 0.35 | 84.42 % | 82.38 % |
| ResNet50 | 84.42 % | 82.58 % |

ResNet50 obtuvo el F1 macro más alto, aunque la diferencia respecto a MobileNetV2 α = 0.35 fue reducida.

MobileNetV2 α = 0.35 consiguió el mismo accuracy que ResNet50 con una cantidad considerablemente menor de parámetros.

### 6.2 Parámetros y memoria teórica

| Arquitectura | Parámetros | Pesos estimados en float32 |
|---|---:|---:|
| MobileNetV2 α = 1.0 | 2,257,984 | 8.61 MB |
| MobileNetV2 α = 0.35 | 410,208 | 1.56 MB |
| ResNet50 | 23,587,712 | 89.98 MB |

La memoria indicada corresponde a una estimación del almacenamiento de los parámetros en float32. No representa el consumo total de RAM durante la ejecución.

### 6.3 Tiempos de extracción

Mediciones realizadas durante la extracción de características en CPU:

| Modelo | Entrenamiento | Validación | Prueba | Total |
|---|---:|---:|---:|---:|
| MobileNetV2 α = 1.0 | 42.20 s | 6.03 s | 11.26 s | 59.49 s |
| MobileNetV2 α = 0.35 | 23.02 s | 3.38 s | 6.59 s | 32.99 s |
| ResNet50 | 156.23 s | 20.65 s | 42.12 s | 219.00 s |

MobileNetV2 α = 0.35 presentó el menor tiempo de extracción, mientras que ResNet50 requirió más tiempo de procesamiento.

### 6.4 Tamaño estimado de los mensajes

Se comparó el tamaño teórico de una imagen RGB sin comprimir con el tamaño de los vectores de características.

| Representación | Formato | Tamaño |
|---|---|---:|
| Imagen original 28 × 28 × 3 | uint8 | 2.30 KB |
| Imagen redimensionada 96 × 96 × 3 | uint8 | 27 KB |
| MobileNetV2 α = 1.0 | float32 | 5 KB |
| MobileNetV2 α = 1.0 | float16 | 2.5 KB |
| MobileNetV2 α = 0.35 | float32 | 5 KB |
| MobileNetV2 α = 0.35 | float16 | 2.5 KB |
| ResNet50 | float32 | 8 KB |
| ResNet50 | float16 | 4 KB |

Estos valores representan únicamente el contenido de los datos, sin compresión, cabeceras de protocolo ni sobrecarga de transmisión.

La conversión a float16 reduce a la mitad el tamaño del vector respecto a float32. Sin embargo, esta estimación no implica que la precisión de clasificación se mantenga idéntica después de cuantizar los vectores; eso requeriría una evaluación adicional.

## 7. Análisis y discusión

Los resultados muestran que las tres arquitecturas obtuvieron un desempeño de clasificación similar en BloodMNIST.

MobileNetV2 α = 0.35 destaca por su eficiencia: presenta aproximadamente 81.8 % menos parámetros que MobileNetV2 α = 1.0 y alrededor de 98.3 % menos parámetros que ResNet50.

Además, su tiempo total de extracción fue de 32.99 segundos, frente a 219 segundos de ResNet50 en el entorno experimental.

ResNet50 obtuvo un F1 macro ligeramente superior, pero su mayor costo computacional y cantidad de parámetros pueden representar una limitación en dispositivos con recursos restringidos.

Desde la perspectiva de IoT médica, MobileNetV2 α = 0.35 representa una alternativa interesante para escenarios donde se busca reducir el procesamiento y el volumen de información intercambiada.

## 8. Conclusiones

La evaluación permitió comparar tres arquitecturas CNN mediante Transfer Learning utilizando un conjunto de datos de imágenes microscópicas de células sanguíneas.

MobileNetV2 α = 0.35 presentó el mejor equilibrio observado entre eficiencia computacional y desempeño de clasificación. Aunque ResNet50 alcanzó un F1 macro ligeramente superior, la diferencia fue pequeña frente al incremento de parámetros y tiempo de extracción.

Los resultados sugieren que las arquitecturas ligeras pueden ser alternativas viables para aplicaciones de análisis de imágenes en sistemas de IoT médica.

Como trabajo futuro se plantea realizar pruebas en Raspberry Pi, medir el consumo real de memoria y CPU, evaluar la transmisión efectiva de vectores y estudiar el impacto de la cuantización float16 sobre el desempeño del clasificador.

## 9. Limitaciones experimentales

- Las mediciones de tiempo se realizaron en un equipo con Windows 11 y CPU.
- No se realizaron mediciones de rendimiento en Raspberry Pi durante esta etapa.
- Los tamaños de mensajes son estimaciones teóricas de los tensores sin comprimir.
- No se evaluó la transmisión real mediante una red de comunicación.
- Los extractores permanecieron congelados; no se realizó fine-tuning.
- No se realizaron pruebas de significancia estadística entre modelos.

Por lo tanto, los resultados no deben interpretarse como mediciones de desempeño en un dispositivo IoT físico.

## 10. Estructura del proyecto

```text
CNN_TransferLearning_IoT/
│
├── data/
│
├── evidencias/
│   ├── muestras_bloodmnist.png
│   ├── comparacion_desempeno.png
│   ├── matriz_confusion_mobilenetv2_1.0.png
│   ├── matriz_confusion_mobilenetv2_0.35.png
│   └── matriz_confusion_resnet50.png
│
├── modelos/
│
├── resultados/
│   ├── comparacion_clasificadores.csv
│   ├── comparacion_parametros.csv
│   ├── comparacion_tamanos_mensajes.csv
│   └── archivos de características y matrices
│
├── src/
│   ├── descargar_dataset.py
│   ├── explorar_dataset.py
│   ├── preprocesamiento.py
│   ├── extraccion.py
│   ├── clasificacion.py
│   └── evaluacion.py
│
├── .gitignore
├── requirements.txt
└── README.md
```

## 11. Instalación y ejecución

### Requisitos

- Python 3.13
- Windows 11 o entorno compatible
- Dependencias especificadas en `requirements.txt`
- PyTorch como backend de Keras 3

### Crear entorno virtual

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

### Instalar dependencias

```powershell
python -m pip install -r requirements.txt
```

### Configurar backend de Keras

```powershell
$env:KERAS_BACKEND="torch"
```

### Ejecutar los módulos

```powershell
python -m src.descargar_dataset
python -m src.explorar_dataset
python -m src.preprocesamiento
python -m src.extraccion
python -m src.clasificacion
python -m src.evaluacion
```

Los módulos deben ejecutarse en ese orden para generar los datos y resultados requeridos por las etapas posteriores.

## 12. Tecnologías utilizadas

- Python
- Keras 3
- PyTorch
- MedMNIST
- NumPy
- Pandas
- Scikit-learn
- Matplotlib
- Pillow

## 13. Evidencias

Las gráficas, matrices de confusión y resultados comparativos se encuentran en las carpetas `evidencias/` y `resultados/`.

---

**Proyecto académico:** Arquitecturas CNN y Transfer Learning  
**Perfil:** P1 – IoT médica  
**Conjunto de datos:** BloodMNIST  
**Entorno experimental:** Windows 11, CPU  
