# Clasificación de lesiones orales avanzadas con modelos clásicos y preprocesamiento cuántico

Repositorio de trabajo asociado a un TFG de Ciencia de Datos sobre clasificación de imágenes clínicas de lesiones orales. El objetivo es distinguir entre lesiones no avanzadas y lesiones avanzadas a partir de ROIs clínicas, usando modelos clásicos de aprendizaje profundo y una fase experimental de preprocesamiento cuántico.

Las salidas del sistema son resultados experimentales de ciencia de datos. No constituyen recomendaciones diagnósticas ni sustituyen la valoración clínica.

## Estructura del proyecto

```text
qcnn/
├── data_splits/        # Particiones agrupadas y manifiestos
├── docs/resultados/    # Métricas, manifiestos y figuras auditables versionadas
├── notebooks/          # Notebooks oficiales de ejecución y exploración
├── scripts/            # Scripts principales de entrenamiento, análisis y empaquetado
├── parteclasica/       # Código de la fase clásica
├── partecuantica/      # Código de preprocesamiento y modelado cuántico
└── tests/              # Pruebas de carga y partición agrupada
```

El código experimental y la trazabilidad técnica versionable se encuentran en este repositorio. La memoria final se mantiene fuera de este árbol de código.

## Datos

El conjunto principal procede de un registro clínico anonimizado de carcinoma oral de células escamosas.

| Elemento | Valor |
|---|---:|
| Registros clínicos originales | 516 |
| Pares imagen-etiqueta válidos | 505 |
| Clase 0: lesión no avanzada | 313 imágenes |
| Clase 1: lesión avanzada | 192 imágenes |
| Grupos identificados | 329 |
| Train | 354 imágenes |
| Validación | 75 imágenes |
| Test | 76 imágenes |
| Entrada clásica | RGB, 128 x 128 x 3 |
| Entrada cuántica completa | 64 x 64 x 12 |
| Entrada cuántica para DenseNet | 64 x 64 x 4 |

La partición final se hizo por grupos para reducir el riesgo de que imágenes relacionadas quedaran repartidas entre entrenamiento, validación y test.

También se revisó un conjunto externo procedente de Mendeley con 158 imágenes etiquetadas como malignas. Ese conjunto no se utilizó como clase positiva del problema principal, porque la etiqueta `malignant` no equivale a la etiqueta `advanced` usada en este TFG.

El dataset clínico original no se distribuye en este repositorio por privacidad.
El dataset externo procede de Mendeley: [Chandrashekar et al., 2021] Chandrashekar, H. S., Geetha Kiran, A., Murali, S., Dinesh, M. S., and Nanditha, B. R. (2021). Oral images dataset. Mendeley Data. Version 2.
Los splits oficiales están en `data_splits/`.
Los resultados reproducibles dependen de colocar los datos en la estructura indicada.

## Ejemplo visual de los datos

Las figuras del README se cargan directamente desde:

```text
figuras_readme/
```

Figura recomendada para entender la entrada del modelo:

![Ejemplo de preprocesado de entrada](figuras_readme/lamina_diagnosticosplit.png)

Otras figuras útiles:

| Figura | Ruta |
|---|---|
| Matrices de confusión sin CLAHE | `figuras_readme/no_clahe_confusion_matrices_test.png` |
| Matrices de confusión con CLAHE | `figuras_readme/clahe_confusion_matrices_test.png` |
| Grad-CAM sobre casos seleccionados | `figuras_readme/gradcam_selected_cases_overlay_comparison.png` |
| Canales cuánticos seleccionados | `figuras_readme/quantum/quantum_selected_channel_maps_with_original.png` |

## Flujo metodológico

1. Emparejamiento entre registro clínico e imágenes disponibles.
2. Auditoría de referencias relacionadas y creación de una partición agrupada fija.
3. Entrenamiento de modelos clásicos con DenseNet121.
4. Comparación de variantes con y sin CLAHE.
5. Evaluación de estrategias de aumentación.
6. Análisis auxiliares con SVM, Grad-CAM, segmentación y autoencoders clásicos.
7. Preprocesamiento cuántico de las ROIs mediante parches 2 x 2 RGB.
8. Entrenamiento de DenseNet121 sobre canales cuánticos seleccionados.
9. Evaluación de autoencoders cuánticos y clasificadores posteriores.

## Modelos y análisis utilizados

La experimentación se organizó en tres bloques: modelos clásicos, análisis auxiliares y flujo cuántico híbrido. Todos los modelos finales usan la misma partición agrupada. El entrenamiento se realiza con `train`, la selección con `validación` y la evaluación final con `test`.

### Modelos clásicos

La primera fase incluyó CNNs propias entrenadas desde cero. Estas redes se usaron como exploración inicial para comprobar si una arquitectura pequeña podía separar las clases. La CNN mínima mostró un comportamiento sesgado hacia la clase mayoritaria, por lo que después se pasó a transferencia de aprendizaje.

La referencia principal de la fase clásica fue DenseNet121 preentrenada en ImageNet. En las variantes finales se mantuvo congelado el bloque convolucional y se entrenó la cabeza de clasificación adaptada a dos clases. Esta decisión redujo el número de parámetros entrenables y permitió trabajar con un conjunto de datos limitado.

Se evaluaron dos rutas principales:

- **Sin CLAHE**: entrada RGB normalizada de 128 x 128 píxeles, sin realce local de contraste.
- **Con CLAHE**: entrada RGB con realce local de contraste mediante ecualización adaptativa del histograma con limitación de contraste.

En cada ruta se probaron cuatro estrategias de entrenamiento:

- Sin aumentación.
- Aumentación online.
- Aumentación offline clásica.
- Balanceo offline de la clase minoritaria.

La optimización de hiperparámetros se realizó con Optuna. El test no participó en la búsqueda, en la parada temprana ni en la selección del modelo final.

### Análisis auxiliares clásicos

Además de la comparación principal con DenseNet121, se realizaron análisis auxiliares para estudiar el comportamiento de las representaciones aprendidas.

Los SVM sobre embeddings se entrenaron a partir del vector de 1024 características extraído antes de la cabeza final de DenseNet. Este análisis revisa si la representación interna contiene información separable por un clasificador externo.

Grad-CAM se utilizó como herramienta de interpretabilidad posterior. Los mapas de activación se compararon visualmente con las regiones de lesión, pero no se interpretan como una segmentación clínica.

También se entrenó una U-Net auxiliar para generar pseudo-máscaras en el conjunto externo de Mendeley. Estas pseudo-máscaras solo se usaron para obtener ROIs candidatas en análisis no supervisados.

Por último, se evaluaron autoencoders clásicos sobre ROIs RGB. Su objetivo fue estudiar si las reconstrucciones y los espacios latentes aportaban variables útiles para una clasificación posterior. Esta línea se mantuvo como análisis representacional, no como sustituto del modelo principal.

### Flujo cuántico híbrido

La fase cuántica se planteó como preprocesamiento, no como un clasificador cuántico completo. Cada ROI RGB de 128 x 128 píxeles se dividió en parches de 2 x 2. Cada parche generó 12 valores de entrada, correspondientes a las posiciones espaciales y canales RGB.

El circuito cuántico produjo mapas de valores esperados de dimensión 64 x 64 x 12. A partir de esos mapas se seleccionaron cuatro canales mediante dos criterios:

- **Varianza-top4**: canales con mayor varianza en entrenamiento.
- **MI-top4**: canales seleccionados por información mutua con la etiqueta.

Sobre esos cuatro canales se entrenó una DenseNet121 modificada para aceptar entradas de 4 canales. También se realizó una ablación con selección basada en MCC y un rango más limitado para el parámetro alfa de Focal Loss.

La fase cuántica se completó con tres autoencoders cuánticos: uno entrenado con todas las imágenes, otro solo con clase 0 y otro solo con clase 1. Sus errores de reconstrucción y embeddings se usaron después en clasificadores clásicos ligeros, como regresión logística, SVM lineal, SVM RBF y MLP.

## Diagrama general del flujo experimental

```mermaid
flowchart TD
    A[Registro clínico + imágenes ROI] --> B[Emparejamiento imagen-etiqueta]
    B --> C[505 pares válidos]
    C --> D[Auditoría de referencias relacionadas]
    D --> E[Partición agrupada fija<br/>Train 354 · Val 75 · Test 76]

    E --> F[Preprocesado común<br/>RGB 128 x 128 x 3]

    F --> G1[Fase clásica]
    G1 --> H1[CNNs propias desde cero<br/>exploración histórica]
    G1 --> H2[DenseNet121 preentrenada<br/>backbone congelado]
    H2 --> I1[Sin CLAHE]
    H2 --> I2[Con CLAHE]

    I1 --> J1[Sin aumentación]
    I1 --> J2[Aumentación online]
    I1 --> J3[Aumentación offline clásica]
    I1 --> J4[Balanceo minoritario offline]

    I2 --> K1[Sin aumentación]
    I2 --> K2[Aumentación online]
    I2 --> K3[Aumentación offline clásica]
    I2 --> K4[Balanceo minoritario offline]

    H2 --> L[Análisis auxiliares clásicos]
    L --> L1[SVM sobre embeddings]
    L --> L2[Grad-CAM]
    L --> L3[U-Net para pseudo-máscaras externas]
    L --> L4[Autoencoders clásicos]

    F --> G2[Fase cuántica híbrida]
    G2 --> M[Preprocesamiento cuántico<br/>parches 2 x 2 RGB]
    M --> N[Mapas cuánticos<br/>64 x 64 x 12]
    N --> O1[Selección varianza-top4]
    N --> O2[Selección MI-top4]

    O1 --> P1[DenseNet121 modificada<br/>entrada 4 canales]
    O2 --> P2[DenseNet121 modificada<br/>entrada 4 canales]
    O2 --> P3[Ablación MCC + alfa limitado]

    N --> Q[Autoencoders cuánticos]
    Q --> Q1[QAE base]
    Q --> Q2[QAE clase 0]
    Q --> Q3[QAE clase 1]
    Q --> R[Clasificadores posteriores<br/>LogReg · SVM · MLP]

    J1 --> S[Evaluación en validación y test]
    J2 --> S
    J3 --> S
    J4 --> S
    K1 --> S
    K2 --> S
    K3 --> S
    K4 --> S
    P1 --> S
    P2 --> S
    P3 --> S
    R --> S

    S --> T[Lectura conjunta<br/>F1 · MCC · sensibilidad · especificidad · ROC-AUC · PR-AUC]
```

## Resultados principales

Las métricas de la tabla se calculan sobre la partición agrupada, salvo las dos primeras filas, que pertenecen a la exploración histórica previa. Esas filas se incluyen solo para mostrar la evolución desde modelos simples hacia modelos de transferencia. Las dos primeras filas proceden de notebooks históricos y no de los CSV estructurados del protocolo final.

| Modelo | Protocolo | F1 | MCC | Sens. | Spec. | ROC-AUC | Lectura |
|---|---|---:|---:|---:|---:|---:|---|
| CNN mínima desde cero | Validación histórica | 0,188 | 0,258 | 0,103 | 1,000 | 0,671 | Modelo inicial sesgado hacia la clase mayoritaria |
| CNN propia B7 | Validación histórica | 0,613 | 0,350 | 0,655 | 0,702 | 0,626 | Mejor CNN propia previa a transferencia |
| DenseNet121 sin CLAHE, sin aumentación | Test agrupado | 0,686 | 0,454 | 0,828 | 0,638 | 0,758 | Mayor F1 de la rama sin CLAHE |
| DenseNet121 sin CLAHE, balanceo minoritario | Test agrupado | 0,655 | 0,461 | 0,621 | 0,830 | 0,710 | Mayor MCC puntual y especificidad |
| DenseNet121 con CLAHE, offline clásica | Test agrupado | 0,656 | 0,415 | 0,724 | 0,702 | 0,693 | Mejor F1 dentro de CLAHE |
| DenseNet121 con CLAHE, balanceo minoritario | Test agrupado | 0,633 | 0,395 | 0,655 | 0,745 | 0,747 | Mejor PR-AUC dentro de CLAHE |
| DenseNet varianza-top4 | Test agrupado, mapas cuánticos | 0,540 | -0,010 | 0,931 | 0,064 | 0,570 | Alta sensibilidad, especificidad muy baja |
| DenseNet MI-top4 | Test agrupado, mapas cuánticos | 0,551 | 0,063 | 0,931 | 0,106 | 0,576 | No corrige el sesgo hacia clase avanzada |
| QAE + SVM RBF | Test agrupado, análisis posterior | 0,563 | 0,216 | 0,690 | 0,532 | 0,663 | Perfil más equilibrado dentro de los análisis cuánticos auxiliares |

La lectura principal no es que exista una única variante ganadora. Las estrategias modifican el equilibrio entre sensibilidad, especificidad, MCC y F1. En conjunto, las referencias clásicas son más estables que las variantes cuánticas evaluadas.

## Contexto de literatura

Los valores publicados no son directamente comparables con este TFG, porque la tarea habitual es detectar cáncer, lesiones potencialmente malignas o tejido sano. Este trabajo distingue entre lesiones no avanzadas y avanzadas dentro de un conjunto ya asociado al problema oncológico.

| Fuente | Tarea | Sens. | Spec. | Uso |
|---|---|---:|---:|---|
| Essat et al. (2022) | Exploración clínica de lesiones displásicas y malignas | 0,71 | 0,85 | Contexto clínico |
| Essat et al. (2022) | Exploración clínica de lesiones malignas | 0,88 | 0,81 | Contexto clínico |
| Sahoo et al. (2024) | Detección con imágenes clínicas macroscópicas | 0,82 | 0,73 | Referencia contextual por modalidad |
| Chilet-Martos et al. (2025) | Cáncer frente a leucoplasia con ViT/radiómica | 0,96 | 0,97 | Trabajo próximo, tarea distinta |

## Código y trazabilidad

La carpeta principal de código es la raíz de este repositorio:

```text
qcnn/
```

Subcarpetas relevantes:

```text
qcnn/
├── data_splits/        # Particiones agrupadas y manifiestos
├── docs/resultados/    # CSV, JSON, manifiestos y figuras auditables
├── notebooks/          # Notebooks oficiales de ejecución
├── optuna_pipeline/    # Búsquedas históricas con Optuna
├── parteclasica/       # Código de la fase clásica
├── partecuantica/      # Código de preprocesamiento y modelado cuántico
├── scripts/            # Scripts principales de entrenamiento y análisis
└── tests/              # Pruebas de carga y partición agrupada
```

Fuentes de trazabilidad versionadas:

```text
docs/resultados/diagnostics_*
docs/resultados/figures_*
docs/resultados/artifact_inventory/
docs/resultados/MANIFEST_BACKUPS.csv
```

## Limitaciones

El conjunto de datos es pequeño para entrenar y comparar redes profundas. La etiqueta binaria de avance es una codificación operativa del registro disponible. Las métricas deben interpretarse junto con la matriz de confusión, especialmente por el desbalanceo de clases. El conjunto externo no se incorpora como clase positiva porque su etiqueta no coincide con la tarea principal.

## Uso responsable

Este repositorio documenta una experimentación académica de ciencia de datos. Los modelos no sustituyen la valoración clínica ni constituyen una herramienta diagnóstica validada.
