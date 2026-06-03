# 💓 CardioVision ECG
## Sistema Inteligente de Clasificación de Arritmias Cardíacas
### Universidad del Magdalena · Ingeniería Electrónica · Machine Learning · Proyecto 3

---

## Descripción

CardioVision ECG clasifica arritmias cardíacas usando un pipeline híbrido de **4 bloques**:

| Bloque | Entrada | Proceso | Salida |
|--------|---------|---------|--------|
| **1 — SVM-CSV** | Señal ECG (187 pts) | 29 features estadísticos + FFT → SMOTE → SVM RBF | Clase N/S/V/F/Q |
| **2 — CNN** | Imagen ECG (64×64) | 3×Conv2D → GlobalAvgPool → Dense(64) | Embedding 64D |
| **3 — SVM-IMG** | Embedding 64D | StandardScaler → SVM RBF | Clase N/S/V/F/Q |
| **4 — Decisión** | Métricas ambas SVMs | Comparación F1-macro, MCC, Bal.Acc | Mejor modelo |

La CNN procesa imágenes en **batches de 32** para operar con menos de 2 GB de RAM. No requiere GPU.

---

## Requisitos

- Python **3.11.x** — Python 3.14 es incompatible con TensorFlow
- RAM mínima recomendada: 8 GB
- Windows / macOS / Linux

---

## Instalación

```bash
py -3.11 -m pip install -r requirements.txt
```

---

## Ejecución

```bash
py -3.11 app.py
```

O en Windows con doble clic en:

```
lanzar.bat
```

---

## Arquitectura completa del sistema

```
════════════════════════════════════════════════════════════
BLOQUE 1 — SVM sobre señales CSV
════════════════════════════════════════════════════════════
Señal ECG (187 puntos, 125 Hz)
    │
    ▼
features_señal()  →  29 features:
    • Estadísticos: mean, std, min, max, range, median,
                    skew, kurtosis, rms, energy
    • Percentiles:  P10, P25, P75, P90
    • Cruces cero:  zero_crossings
    • FFT:          fft_mean, fft_std, fft_max, fft_energy,
                    band0, band1, band2, band3, band4
    • Diferencias:  diff_mean, diff_std, diff_max
    │
    ▼
SimpleImputer (mediana) → SMOTE → StandardScaler
    │
    ▼
SVM RBF  (C=10, gamma=scale, class_weight=balanced)
    │
    ▼
Clase: N / S / V / F / Q  +  probabilidades

════════════════════════════════════════════════════════════
BLOQUE 2 — CNN: extracción de features visuales
════════════════════════════════════════════════════════════
Imagen ECG (64×64×3 RGB)
    │
    ▼  Conv2D(16 filtros, 3×3, ReLU)  ← bordes y gradientes
    ▼  MaxPool2D(2×2)                  → (32×32×16)
    ▼  Conv2D(32 filtros, 3×3, ReLU)  ← morfología del latido
    ▼  MaxPool2D(2×2)                  → (16×16×32)
    ▼  Conv2D(64 filtros, 3×3, ReLU)  ← picos QRS y formas
    ▼  GlobalAveragePooling2D          → vector 64D
    ▼  Dense(64, ReLU)
    │
    ▼
Embedding visual 64D del latido ECG
    [procesado en batches de 32 → RAM < 2 GB]

════════════════════════════════════════════════════════════
BLOQUE 3 — SVM sobre embeddings CNN
════════════════════════════════════════════════════════════
Embedding 64D (salida CNN)
    │
    ▼
StandardScaler
    │
    ▼
SVM RBF  (C=10, gamma=scale, class_weight=balanced)
    │
    ▼
Clase: N / S / V / F / Q  +  probabilidades

════════════════════════════════════════════════════════════
BLOQUE 4 — Comparación y toma de decisión
════════════════════════════════════════════════════════════
SVM-CSV metrics: Accuracy, F1-macro, Balanced Acc, MCC
SVM-IMG metrics: Accuracy, F1-macro, Balanced Acc, MCC
    │
    ▼
Comparación por F1-macro → mejor modelo seleccionado
```

---

## Estructura del proyecto

```
proyecto/
├── app.py                         ← Aplicación principal (este archivo)
├── requirements.txt               ← Dependencias Python
├── README.md                      ← Este archivo
├── lanzar.bat                     ← Lanzador automático Windows
│
├── ECG csv/                       ← Dataset 1: señales numéricas MIT-BIH
│   ├── mitbih_train.csv           ← 87,554 señales de entrenamiento
│   ├── mitbih_test.csv            ← 21,892 señales de prueba
│   ├── ptbdb_normal.csv           ← (opcional)
│   └── ptbdb_abnormal.csv         ← (opcional)
│
├── ECG imagenes/                  ← Dataset 2: imágenes ECG (~15,000 JPG)
│   ├── train/
│   │   ├── N/  S/  V/  F/  Q/
│   └── test/
│       ├── N/  S/  V/  F/  Q/
│
└── resultados/                    ← Generado automáticamente al entrenar
    ├── features_csv.csv           ← 29 features por señal ECG
    ├── embeddings_cnn.csv         ← Embeddings 64D por imagen
    ├── cardiovision_cnn.keras     ← Modelo CNN (Keras nativo)
    ├── experimentos_log.json      ← Métricas con timestamp
    ├── comparacion_modelos.png    ← Gráfico comparativo
    └── confusion_matrices.png     ← Matrices de confusión
```

---

## Cómo usar la aplicación

1. Clic en 📁 **DATASET CSV** → selecciona carpeta `ECG csv/`
2. Clic en 📁 **DATASET IMÁGENES** → selecciona carpeta `ECG imagenes/`
3. Ajusta **Imágenes/clase CNN** (recomendado 200–300 para 8 GB RAM)
4. Presiona **⚙️ Entrenar todo**
5. Observa el entrenamiento en tiempo real en la pestaña **📋 Entrenamiento**
6. Revisa la arquitectura de la CNN en la pestaña **🧠 Arquitectura**
7. Revisa métricas y gráficas en **📊 Evaluación**
8. Diagnostica señales o imágenes nuevas en **🔬 Diagnóstico**
9. Guarda con **💾 Guardar modelos** → genera `.joblib` + `_cnn.keras`

---

## Datasets utilizados

| Dataset | Fuente | Licencia | Tamaño |
|---------|--------|----------|--------|
| ECG Heartbeat Categorization (MIT-BIH) | Kaggle: shayanfazeli/heartbeat | CC0 | ~130 MB |
| ECG Heart Categorization Image Version | Kaggle: mohamedeldakrory8/ecg-heart-categorization-dataset-image-version | CC0 | ~15,000 imgs |

### Clases de arritmia — Estándar AAMI EC57

| Clase | Nombre | % dataset | Descripción |
|-------|--------|-----------|-------------|
| N | Normal | 72.0% | Latido normal sin anomalía |
| S | Supraventricular | 2.5% | Puede indicar fibrilación auricular |
| V | Ventricular | 19.0% | Contracción ventricular prematura |
| F | Fusión | 0.7% | Dos impulsos eléctricos simultáneos |
| Q | Desconocido | 5.8% | Morfología no clasificable |

> El desbalance (N=72% vs F=0.7%) justifica SMOTE y usar **F1-macro** como métrica principal.

---

## Artefactos generados automáticamente

| Archivo | Descripción |
|---------|-------------|
| `resultados/features_csv.csv` | 29 features estadísticos/frecuenciales por señal |
| `resultados/embeddings_cnn.csv` | Embeddings 64D extraídos por la CNN por imagen |
| `resultados/cardiovision_cnn.keras` | Modelo CNN completo en formato Keras nativo |
| `resultados/experimentos_log.json` | Métricas RF, SVM-CSV, CNN+SVM-IMG con timestamp |
| `resultados/comparacion_modelos.png` | Gráfico comparativo Accuracy/F1/Bal/MCC |
| `resultados/confusion_matrices.png` | Matrices de confusión normalizadas ambas SVMs |
| `cardiovision_modelos.joblib` | SVM-CSV, SVM-IMG, RF, scalers, encoders |
| `cardiovision_modelos_cnn.keras` | CNN guardada junto al joblib |

---

## Métricas de evaluación

| Métrica | Descripción |
|---------|-------------|
| **F1-macro** | Promedio de F1 por clase — **métrica principal** para datasets desbalanceados |
| Accuracy | Proporción global de predicciones correctas |
| Balanced Accuracy | Accuracy ponderado por clase |
| MCC | Matthews Correlation Coefficient — robusto ante desbalance extremo |
| Matriz de confusión | Normalizada por clase real (% de aciertos por clase) |

---

## Control de RAM — CNN en CPU

| Técnica aplicada | Efecto |
|-----------------|--------|
| `CUDA_VISIBLE_DEVICES=""` | Fuerza CPU, evita reserva de VRAM |
| Batches de 32 imágenes | Nunca carga todo el dataset en RAM |
| `gc.collect()` entre batches | Libera memoria inmediatamente |
| `IMG_SIZE=64` | Imágenes pequeñas, CNN liviana (~53K params) |
| `n_img` default = 300/clase | Ajustable desde la interfaz |
| `clear_session()` antes de construir | Limpia el grafo TF anterior |

---

## Advertencia ética

Herramienta **académica** de apoyo diagnóstico. **No reemplaza el diagnóstico de un cardiólogo certificado.** No debe usarse para decisiones clínicas reales sin validación médica formal. Opera completamente offline.

---

## Referencias

- Dalal, N., & Triggs, B. (2005). Histograms of oriented gradients for human detection. *IEEE CVPR*.
- Kachuee, M., et al. (2018). ECG heartbeat classification: A deep transferable representation. *IEEE ICHI*.
- Moody, G. B., & Mark, R. G. (2001). The impact of the MIT-BIH arrhythmia database. *IEEE EMB Magazine*.
- Chawla, N. V., et al. (2002). SMOTE: Synthetic minority over-sampling technique. *JAIR*, 16, 321–357.

---

## Autores

**Proyecto 3 — Machine Learning**
Ingeniería Electrónica · Universidad del Magdalena
Profesor: Ing. Rafael David Linero Ramos, PhD(c)
Santa Marta, Colombia · Mayo 2026
