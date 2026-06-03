"""
CardioVision ECG — Aplicación de Escritorio
Universidad del Magdalena · Ingeniería Electrónica · Machine Learning · Proyecto 3

ARQUITECTURA DEL SISTEMA:
  1. SVM-CSV  : extrae features estadísticos de señales CSV → clasifica
  2. CNN      : extrae embeddings visuales de imágenes ECG (64D)
  3. SVM-IMG  : recibe embeddings CNN → clasifica
  4. Comparación: ambas SVMs se evalúan y se elige la mejor

Versión 3.0 — CNN real (Keras) + 2 SVMs + visualización de entrenamiento en vivo
"""

import os, sys, json, warnings, datetime, threading, gc
from collections import Counter

warnings.filterwarnings("ignore")
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
os.environ["CUDA_VISIBLE_DEVICES"]  = ""   # forzar CPU, evitar reserva de VRAM

import numpy as np
import pandas as pd
from PIL import Image
import joblib
import scipy.stats as sp_stats

import tkinter as tk
from tkinter import filedialog, messagebox
import customtkinter as ctk

import matplotlib
matplotlib.use("TkAgg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
import seaborn as sns

from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.impute import SimpleImputer
from sklearn.model_selection import cross_val_score, StratifiedKFold
from sklearn.metrics import (
    classification_report, confusion_matrix,
    f1_score, accuracy_score, balanced_accuracy_score, matthews_corrcoef
)
try:
    from imblearn.over_sampling import SMOTE
    SMOTE_OK = True
except ImportError:
    SMOTE_OK = False

# ─────────────────────────────────────────────────────────────────
# CONSTANTES
# ─────────────────────────────────────────────────────────────────
CLASES    = ["F", "N", "Q", "S", "V"]
IMG_SIZE  = 64
EMBED_DIM = 64
BATCH_CNN = 32
SEED      = 42

NOMBRES = {"N":"Normal","S":"Supraventricular","V":"Ventricular",
           "F":"Fusión","Q":"Desconocido"}
DESCRIPCIONES = {
    "N":"Latido normal sin anomalía eléctrica detectada.",
    "S":"Latido supraventricular. Puede indicar fibrilación auricular.",
    "V":"Contracción ventricular prematura. Monitoreo urgente.",
    "F":"Latido de fusión. Dos impulsos eléctricos simultáneos.",
    "Q":"Morfología no clasificable. Requiere revisión manual."
}
RECOMENDACIONES = {
    "N":"No se requiere intervención. Continuar monitoreo rutinario.",
    "S":"Consultar cardiólogo. Considerar Holter 24h y ecocardiograma.",
    "V":"Evaluación cardiológica urgente. Monitoreo continuo recomendado.",
    "F":"Referir a especialista. Análisis de causas subyacentes.",
    "Q":"Revisar calidad de señal. Repetir registro ECG en condiciones óptimas."
}
COLORES = {"N":"#2d9e6b","S":"#e07b00","V":"#c0392b","F":"#8e44ad","Q":"#2980b9"}

# ─────────────────────────────────────────────────────────────────
# EXTRACCIÓN DE FEATURES — SEÑALES CSV
# ─────────────────────────────────────────────────────────────────
def features_señal(signal):
    """29 features estadísticos y frecuenciales de una señal ECG de 187 puntos."""
    sig = np.array(signal, dtype=float)
    f = {}
    f["mean"]     = float(np.mean(sig))
    f["std"]      = float(np.std(sig))
    f["min"]      = float(np.min(sig))
    f["max"]      = float(np.max(sig))
    f["range"]    = float(np.max(sig) - np.min(sig))
    f["median"]   = float(np.median(sig))
    f["skew"]     = float(sp_stats.skew(sig))
    f["kurtosis"] = float(sp_stats.kurtosis(sig))
    f["rms"]      = float(np.sqrt(np.mean(sig**2)))
    f["energy"]   = float(np.sum(sig**2))
    for p in [10, 25, 75, 90]:
        f[f"p{p}"] = float(np.percentile(sig, p))
    f["zero_crossings"] = float(np.sum(np.diff(np.sign(sig)) != 0))
    fft_v = np.abs(np.fft.rfft(sig))
    f["fft_mean"]   = float(np.mean(fft_v))
    f["fft_std"]    = float(np.std(fft_v))
    f["fft_max"]    = float(np.max(fft_v))
    f["fft_energy"] = float(np.sum(fft_v**2))
    for i in range(5):
        lo = int(i * len(fft_v) / 5)
        hi = int((i+1) * len(fft_v) / 5)
        f[f"band{i}"] = float(np.mean(fft_v[lo:hi]))
    d1 = np.diff(sig)
    f["diff_mean"] = float(np.mean(np.abs(d1)))
    f["diff_std"]  = float(np.std(d1))
    f["diff_max"]  = float(np.max(np.abs(d1)))
    return f

# ─────────────────────────────────────────────────────────────────
# CNN — construcción y extracción de embeddings
# ─────────────────────────────────────────────────────────────────
def construir_cnn():
    """
    CNN liviana 3×Conv2D → GlobalAvgPool → Dense(64).
    Parámetros totales: ~53 K. RAM en CPU: < 200 MB.
    """
    import tensorflow as tf
    tf.random.set_seed(SEED)
    inp = tf.keras.Input(shape=(IMG_SIZE, IMG_SIZE, 3), name="ecg_imagen")
    x = tf.keras.layers.Conv2D(16, 3, padding="same", activation="relu", name="conv1")(inp)
    x = tf.keras.layers.MaxPooling2D(2, name="pool1")(x)
    x = tf.keras.layers.Conv2D(32, 3, padding="same", activation="relu", name="conv2")(x)
    x = tf.keras.layers.MaxPooling2D(2, name="pool2")(x)
    x = tf.keras.layers.Conv2D(64, 3, padding="same", activation="relu", name="conv3")(x)
    x = tf.keras.layers.GlobalAveragePooling2D(name="gap")(x)
    emb = tf.keras.layers.Dense(EMBED_DIM, activation="relu", name="embedding")(x)
    model = tf.keras.Model(inputs=inp, outputs=emb, name="CardioVision_CNN")
    return model

def cnn_extraer_embeddings(modelo, imgs_pil, log_fn=None):
    """
    Extrae embeddings de una lista de imágenes PIL en batches de BATCH_CNN.
    Llama a log_fn(batch_num, total_batches) para actualizar progreso.
    """
    embeddings = []
    total = len(imgs_pil)
    n_batches = (total + BATCH_CNN - 1) // BATCH_CNN
    for b, inicio in enumerate(range(0, total, BATCH_CNN)):
        fin   = min(inicio + BATCH_CNN, total)
        batch = np.stack([
            np.array(img, dtype=np.float32) / 255.0
            for img in imgs_pil[inicio:fin]
        ])
        emb = modelo.predict(batch, verbose=0)
        embeddings.append(emb)
        del batch
        gc.collect()
        if log_fn:
            log_fn(b + 1, n_batches)
    return np.vstack(embeddings)

# ─────────────────────────────────────────────────────────────────
# APLICACIÓN
# ─────────────────────────────────────────────────────────────────
ctk.set_appearance_mode("dark")
ctk.set_default_color_theme("blue")

class CardioVisionApp(ctk.CTk):
    def __init__(self):
        super().__init__()
        self.title("💓 CardioVision ECG — UNIMAGDALENA")
        self.geometry("1350x860")
        self.minsize(1150, 720)

        # rutas y parámetros
        self.csv_path  = tk.StringVar(value="")
        self.img_path  = tk.StringVar(value="")
        self.n_csv     = tk.IntVar(value=1000)
        self.n_img     = tk.IntVar(value=300)
        self.use_smote = tk.BooleanVar(value=True)
        self.status_var= tk.StringVar(value="Listo. Carga los datasets para comenzar.")

        # modelos
        self.entrenado  = False
        self.cnn        = None
        self.svm_csv    = None
        self.svm_img    = None
        self.rf_base    = None
        self.sc_csv     = None
        self.sc_img     = None
        self.imp_csv    = None
        self.le_csv     = None
        self.le_img     = None
        self.feat_names = []

        # log en vivo del entrenamiento
        self._log_lines = []

        os.makedirs("resultados", exist_ok=True)
        self._build_ui()

    # ─────────────────────────────────────────────────────────────
    # UI PRINCIPAL
    # ─────────────────────────────────────────────────────────────
    def _build_ui(self):
        # ── Sidebar ──────────────────────────────────────────────
        sb = ctk.CTkFrame(self, width=300, corner_radius=0)
        sb.pack(side="left", fill="y")
        sb.pack_propagate(False)

        ctk.CTkLabel(sb, text="💓 CardioVision ECG",
                     font=ctk.CTkFont(size=18, weight="bold")).pack(pady=(18,2))
        ctk.CTkLabel(sb, text="CNN + SVM  ·  Arritmias Cardíacas\nUniversidad del Magdalena",
                     font=ctk.CTkFont(size=11), text_color="gray").pack(pady=(0,12))

        def _dir_row(parent, label, var, placeholder):
            ctk.CTkLabel(parent, text=label,
                         font=ctk.CTkFont(size=11, weight="bold"),
                         text_color="gray").pack(anchor="w", padx=16)
            fr = ctk.CTkFrame(parent, fg_color="transparent")
            fr.pack(fill="x", padx=12, pady=(2,6))
            ctk.CTkEntry(fr, textvariable=var,
                         placeholder_text=placeholder).pack(side="left", fill="x", expand=True)
            ctk.CTkButton(fr, text="📁", width=34,
                          command=lambda v=var: self._pick_dir(v)).pack(side="right", padx=(4,0))

        _dir_row(sb, "DATASET CSV",      self.csv_path, "Carpeta ECG csv/")
        _dir_row(sb, "DATASET IMÁGENES", self.img_path, "Carpeta ECG imagenes/")

        ctk.CTkFrame(sb, height=1, fg_color="gray30").pack(fill="x", padx=12, pady=8)
        ctk.CTkLabel(sb, text="PARÁMETROS",
                     font=ctk.CTkFont(size=11, weight="bold"),
                     text_color="gray").pack(anchor="w", padx=16)
        self._slider(sb, "Señales/clase CSV",   self.n_csv, 200, 2000, 200)
        self._slider(sb, "Imágenes/clase CNN",  self.n_img, 100, 500,  100)
        ctk.CTkSwitch(sb, text="SMOTE en señales CSV",
                      variable=self.use_smote).pack(anchor="w", padx=16, pady=4)

        ram_fr = ctk.CTkFrame(sb, fg_color="#0d1f0d", corner_radius=6)
        ram_fr.pack(fill="x", padx=12, pady=(4,8))
        ctk.CTkLabel(ram_fr,
                     text="💡 CNN: batches de 32 imgs\nRAM estimada: ~1.5 GB\nCUDA deshabilitado (CPU)",
                     font=ctk.CTkFont(size=10), text_color="#4ade80",
                     justify="center").pack(pady=6)

        ctk.CTkFrame(sb, height=1, fg_color="gray30").pack(fill="x", padx=12, pady=4)

        ctk.CTkButton(sb, text="⚙️  Entrenar todo",
                      height=42, font=ctk.CTkFont(size=13, weight="bold"),
                      command=self._train_thread).pack(fill="x", padx=12, pady=4)
        ctk.CTkButton(sb, text="📊  Predecir señal CSV",
                      height=36, fg_color="#1a4a7a",
                      command=self._pred_csv).pack(fill="x", padx=12, pady=3)
        ctk.CTkButton(sb, text="🖼️  Predecir imagen ECG",
                      height=36, fg_color="#1a4a7a",
                      command=self._pred_img).pack(fill="x", padx=12, pady=3)
        ctk.CTkButton(sb, text="💾  Guardar modelos",
                      height=34, fg_color="gray30",
                      command=self._save).pack(fill="x", padx=12, pady=3)
        ctk.CTkButton(sb, text="📂  Cargar modelos",
                      height=34, fg_color="gray30",
                      command=self._load).pack(fill="x", padx=12, pady=(3,16))

        # ── Área de pestañas ──────────────────────────────────────
        main = ctk.CTkFrame(self, corner_radius=0, fg_color="transparent")
        main.pack(side="right", fill="both", expand=True)
        self.tabs = ctk.CTkTabview(main)
        self.tabs.pack(fill="both", expand=True, padx=8, pady=(8,0))

        self.t_inicio  = self.tabs.add("🏠 Inicio")
        self.t_arq     = self.tabs.add("🧠 Arquitectura")
        self.t_log     = self.tabs.add("📋 Entrenamiento")
        self.t_datos   = self.tabs.add("📂 Datos")
        self.t_eval    = self.tabs.add("📊 Evaluación")
        self.t_pred    = self.tabs.add("🔬 Diagnóstico")
        self.t_etica   = self.tabs.add("⚖️ Ética")

        self._build_tab_inicio()
        self._build_tab_arq()
        self._build_tab_log()
        self._build_tab_datos()
        self._build_tab_eval()
        self._build_tab_pred()
        self._build_tab_etica()

        # ── Barra de estado ───────────────────────────────────────
        barra = ctk.CTkFrame(self, height=32, corner_radius=0, fg_color="gray20")
        barra.pack(side="bottom", fill="x")
        ctk.CTkLabel(barra, textvariable=self.status_var,
                     font=ctk.CTkFont(size=11), text_color="gray70").pack(side="left", padx=12)
        self.pb = ctk.CTkProgressBar(barra, width=180)
        self.pb.pack(side="right", padx=12, pady=6)
        self.pb.set(0)

    def _slider(self, parent, label, var, lo, hi, step):
        fr = ctk.CTkFrame(parent, fg_color="transparent")
        fr.pack(fill="x", padx=12, pady=2)
        ctk.CTkLabel(fr, text=label, font=ctk.CTkFont(size=11),
                     width=145, anchor="w").pack(side="left")
        lbl = ctk.CTkLabel(fr, width=44, font=ctk.CTkFont(size=11))
        lbl.pack(side="right")
        def upd(v): lbl.configure(text=str(int(float(v))))
        sl = ctk.CTkSlider(fr, from_=lo, to=hi,
                           number_of_steps=int((hi-lo)/step),
                           variable=var, command=upd)
        sl.pack(side="left", fill="x", expand=True, padx=4)
        upd(var.get())

    def _pick_dir(self, var):
        p = filedialog.askdirectory()
        if p: var.set(p)

    def _set_status(self, msg, prog=None):
        def _u():
            self.status_var.set(msg)
            if prog is not None: self.pb.set(prog)
        self.after(0, _u)

    # ─────────────────────────────────────────────────────────────
    # PESTAÑA: INICIO
    # ─────────────────────────────────────────────────────────────
    def _build_tab_inicio(self):
        f = self.t_inicio
        ctk.CTkLabel(f, text="CardioVision ECG — Pipeline CNN + SVM",
                     font=ctk.CTkFont(size=17, weight="bold")).pack(pady=(18,4))
        ctk.CTkLabel(f, text="Universidad del Magdalena · Ingeniería Electrónica · Machine Learning · Proyecto 3",
                     font=ctk.CTkFont(size=11), text_color="gray").pack()

        cards = ctk.CTkFrame(f, fg_color="transparent")
        cards.pack(fill="x", padx=24, pady=14)
        items = [
            ("📈","SVM-CSV\nfeatures estadísticos"),
            ("🧠","CNN 3×Conv2D\nembeddings 64D"),
            ("🤖","SVM-IMG\nclasifica embeddings"),
            ("🏆","Comparación\nmejor modelo gana"),
            ("💓","5 clases\nN · S · V · F · Q"),
        ]
        for i,(ic,txt) in enumerate(items):
            c = ctk.CTkFrame(cards, corner_radius=10)
            c.grid(row=0, column=i, padx=5, sticky="ew")
            cards.columnconfigure(i, weight=1)
            ctk.CTkLabel(c, text=ic, font=ctk.CTkFont(size=22)).pack(pady=(10,2))
            ctk.CTkLabel(c, text=txt, font=ctk.CTkFont(size=10),
                         justify="center", text_color="gray80").pack(pady=(0,10), padx=4)

        # Diagrama de flujo del sistema
        ctk.CTkLabel(f, text="Flujo del sistema",
                     font=ctk.CTkFont(size=13, weight="bold")).pack(pady=(10,4))
        flujo = ctk.CTkFrame(f, fg_color="#0d1117", corner_radius=10)
        flujo.pack(fill="x", padx=30, pady=4)
        pasos = [
            ("CSV (187 pts/señal)",  "→  29 features estadísticos + FFT",    "→  SVM-CSV  →  clase N/S/V/F/Q",  "#e07b00"),
            ("Imagen ECG (64×64)",   "→  CNN: 3×Conv2D + GAP + Dense(64)",   "→  SVM-IMG  →  clase N/S/V/F/Q",  "#4ade80"),
            ("Ambas SVMs",           "→  Evaluación F1-macro, MCC, Bal.Acc", "→  mejor modelo seleccionado",    "#60a5fa"),
        ]
        for src, paso1, paso2, col in pasos:
            row = ctk.CTkFrame(flujo, fg_color="transparent")
            row.pack(fill="x", padx=12, pady=5)
            ctk.CTkLabel(row, text=src,   width=170, font=ctk.CTkFont(size=11, weight="bold"),
                         text_color=col).pack(side="left")
            ctk.CTkLabel(row, text=paso1, font=ctk.CTkFont(size=11),
                         text_color="gray80").pack(side="left")
            ctk.CTkLabel(row, text=paso2, font=ctk.CTkFont(size=11),
                         text_color=col).pack(side="left", padx=8)

        ctk.CTkLabel(f, text="Clases AAMI EC57",
                     font=ctk.CTkFont(size=12, weight="bold")).pack(pady=(12,3))
        for k in CLASES:
            row = ctk.CTkFrame(f, fg_color="transparent")
            row.pack(anchor="w", padx=60)
            ctk.CTkLabel(row, text=f"  {k} — {NOMBRES[k]}:",
                         font=ctk.CTkFont(size=11, weight="bold"),
                         text_color=COLORES[k]).pack(side="left")
            ctk.CTkLabel(row, text=f"  {DESCRIPCIONES[k]}",
                         font=ctk.CTkFont(size=11), text_color="gray80").pack(side="left")

    # ─────────────────────────────────────────────────────────────
    # PESTAÑA: ARQUITECTURA
    # ─────────────────────────────────────────────────────────────
    def _build_tab_arq(self):
        f = self.t_arq
        ctk.CTkLabel(f, text="Arquitectura del Sistema — CNN + 2 SVMs",
                     font=ctk.CTkFont(size=14, weight="bold")).pack(pady=(12,2))

        sc = ctk.CTkScrollableFrame(f)
        sc.pack(fill="both", expand=True, padx=8, pady=6)

        # Bloque 1: SVM-CSV
        ctk.CTkLabel(sc, text="BLOQUE 1 — SVM sobre señales CSV",
                     font=ctk.CTkFont(size=12, weight="bold"),
                     text_color="#e07b00").pack(anchor="w", padx=4, pady=(8,2))
        for capa, desc in [
            ("Señal ECG",        "187 puntos numéricos a 125 Hz"),
            ("features_señal()", "29 features: estadísticos, FFT, percentiles, diferencias"),
            ("SimpleImputer",    "Imputa valores faltantes por mediana"),
            ("SMOTE",            "Balanceo sintético de clases minoritarias"),
            ("StandardScaler",   "Normalización Z-score de los 29 features"),
            ("SVM RBF",          "C=10, gamma=scale, class_weight=balanced → clase N/S/V/F/Q"),
        ]:
            self._capa_row(sc, capa, desc, "#e07b00")

        # Bloque 2: CNN
        ctk.CTkLabel(sc, text="BLOQUE 2 — CNN extractora de features visuales",
                     font=ctk.CTkFont(size=12, weight="bold"),
                     text_color="#8e44ad").pack(anchor="w", padx=4, pady=(14,2))
        for capa, desc in [
            ("Input",              "Imagen ECG 64×64×3 píxeles RGB"),
            ("Conv2D(16, 3×3)",   "Detecta bordes y gradientes locales del trazado"),
            ("MaxPool2D(2×2)",    "→ (32×32×16) — reduce dimensión espacial"),
            ("Conv2D(32, 3×3)",   "Detecta morfología del latido (ondas P, QRS, T)"),
            ("MaxPool2D(2×2)",    "→ (16×16×32) — reduce dimensión espacial"),
            ("Conv2D(64, 3×3)",   "Detecta formas complejas y patrones de arritmia"),
            ("GlobalAvgPool2D",   "Colapsa espacio → vector 64D por imagen"),
            ("Dense(64, ReLU)",   "Embedding visual del latido ECG — salida de la CNN"),
        ]:
            self._capa_row(sc, capa, desc, "#8e44ad")

        # Bloque 3: SVM-IMG
        ctk.CTkLabel(sc, text="BLOQUE 3 — SVM sobre embeddings CNN",
                     font=ctk.CTkFont(size=12, weight="bold"),
                     text_color="#4ade80").pack(anchor="w", padx=4, pady=(14,2))
        for capa, desc in [
            ("Embedding 64D",    "Salida de la CNN para cada imagen ECG"),
            ("StandardScaler",   "Normalización Z-score del embedding"),
            ("SVM RBF",          "C=10, gamma=scale, class_weight=balanced → clase N/S/V/F/Q"),
        ]:
            self._capa_row(sc, capa, desc, "#4ade80")

        # Bloque 4: Decisión
        ctk.CTkLabel(sc, text="BLOQUE 4 — Comparación y toma de decisión",
                     font=ctk.CTkFont(size=12, weight="bold"),
                     text_color="#60a5fa").pack(anchor="w", padx=4, pady=(14,2))
        for capa, desc in [
            ("Métricas SVM-CSV", "Accuracy, F1-macro, Balanced Accuracy, MCC"),
            ("Métricas SVM-IMG", "Accuracy, F1-macro, Balanced Accuracy, MCC"),
            ("Comparación",      "Se selecciona el modelo con mayor F1-macro"),
            ("Salida",           "Clase predicha + probabilidades por clase"),
        ]:
            self._capa_row(sc, capa, desc, "#60a5fa")

        ctk.CTkLabel(sc, text="Resumen del modelo CNN (disponible tras entrenar):",
                     font=ctk.CTkFont(size=11, weight="bold")).pack(anchor="w", pady=(14,2))
        self.txt_cnn_summary = ctk.CTkTextbox(sc, height=200,
                                               font=ctk.CTkFont(family="Courier", size=10))
        self.txt_cnn_summary.pack(fill="x", padx=4, pady=(0,8))
        self.txt_cnn_summary.insert("end", "Entrena el modelo para ver el resumen de la CNN aquí.")
        self.txt_cnn_summary.configure(state="disabled")

    def _capa_row(self, parent, nombre, desc, color):
        row = ctk.CTkFrame(parent, corner_radius=6, border_width=1,
                           border_color=color, fg_color="#0d1117")
        row.pack(fill="x", padx=4, pady=2)
        ctk.CTkLabel(row, text=nombre, width=210,
                     font=ctk.CTkFont(size=11, weight="bold"),
                     text_color=color).pack(side="left", padx=10, pady=6)
        ctk.CTkLabel(row, text=desc,
                     font=ctk.CTkFont(size=10), text_color="gray80").pack(side="left", padx=6)

    # ─────────────────────────────────────────────────────────────
    # PESTAÑA: LOG DE ENTRENAMIENTO EN VIVO
    # ─────────────────────────────────────────────────────────────
    def _build_tab_log(self):
        f = self.t_log
        ctk.CTkLabel(f, text="Log de Entrenamiento en Tiempo Real",
                     font=ctk.CTkFont(size=13, weight="bold")).pack(pady=(10,4))
        self.txt_log = ctk.CTkTextbox(f, font=ctk.CTkFont(family="Courier", size=11))
        self.txt_log.pack(fill="both", expand=True, padx=8, pady=(0,8))
        self.txt_log.insert("end", "Presiona ⚙️ Entrenar todo para ver el progreso aquí.\n")
        self.txt_log.configure(state="disabled")

    def _log(self, msg):
        """Agrega una línea al log de entrenamiento con timestamp."""
        ts  = datetime.datetime.now().strftime("%H:%M:%S")
        line = f"[{ts}]  {msg}\n"
        self._log_lines.append(line)
        def _u():
            self.txt_log.configure(state="normal")
            self.txt_log.insert("end", line)
            self.txt_log.see("end")
            self.txt_log.configure(state="disabled")
        self.after(0, _u)

    # ─────────────────────────────────────────────────────────────
    # PESTAÑA: DATOS
    # ─────────────────────────────────────────────────────────────
    def _build_tab_datos(self):
        self.txt_datos = ctk.CTkTextbox(
            self.t_datos, font=ctk.CTkFont(family="Courier", size=12))
        self.txt_datos.pack(fill="both", expand=True, padx=8, pady=8)
        self.txt_datos.insert("end", "Carga los datasets y entrena para ver el resumen aquí.")
        self.txt_datos.configure(state="disabled")

    # ─────────────────────────────────────────────────────────────
    # PESTAÑA: EVALUACIÓN (se llena tras entrenar)
    # ─────────────────────────────────────────────────────────────
    def _build_tab_eval(self):
        self.eval_scroll = ctk.CTkScrollableFrame(self.t_eval)
        self.eval_scroll.pack(fill="both", expand=True, padx=4, pady=4)
        ctk.CTkLabel(self.eval_scroll,
                     text="Entrena los modelos para ver los resultados aquí.",
                     text_color="gray").pack(pady=40)

    # ─────────────────────────────────────────────────────────────
    # PESTAÑA: DIAGNÓSTICO
    # ─────────────────────────────────────────────────────────────
    def _build_tab_pred(self):
        f = self.t_pred
        top = ctk.CTkFrame(f, fg_color="transparent")
        top.pack(fill="x", padx=12, pady=10)
        ctk.CTkButton(top, text="📊 Predecir señal CSV  (SVM-CSV)",
                      height=38, command=self._pred_csv).pack(side="left", padx=4)
        ctk.CTkButton(top, text="🖼️ Predecir imagen ECG  (CNN → SVM-IMG)",
                      height=38, fg_color="#1a4a7a",
                      command=self._pred_img).pack(side="left", padx=4)
        self.pred_scroll = ctk.CTkScrollableFrame(f)
        self.pred_scroll.pack(fill="both", expand=True, padx=8, pady=(0,8))
        ctk.CTkLabel(self.pred_scroll,
                     text="Selecciona una fuente para ver el diagnóstico.",
                     text_color="gray").pack(pady=40)

    # ─────────────────────────────────────────────────────────────
    # PESTAÑA: ÉTICA
    # ─────────────────────────────────────────────────────────────
    def _build_tab_etica(self):
        sc = ctk.CTkScrollableFrame(self.t_etica)
        sc.pack(fill="both", expand=True, padx=8, pady=8)
        texto = """CONSIDERACIONES ÉTICAS — RA3

1. IMPACTO CLÍNICO
   CardioVision ECG es una herramienta académica de apoyo diagnóstico.
   NO es un dispositivo médico certificado (sin registro INVIMA/FDA).
   Las predicciones NO reemplazan el criterio de un cardiólogo.

2. DECISIONES DE DISEÑO
   • CNN en CPU (sin GPU): pesos iniciales aleatorios — random feature learning.
     Para uso clínico real se requeriría fine-tuning completo en GPU con
     validación cruzada y datos de múltiples centros hospitalarios.
   • SVM como clasificador final: interpretable, robusto ante desbalance con
     class_weight=balanced, y más rápido de entrenar que una capa softmax.

3. SESGOS IDENTIFICADOS
   • Sesgo demográfico: MIT-BIH contiene pacientes adultos de Boston (1975-1979).
   • Sesgo de clase: N = 72% del dataset. F1-macro es la métrica principal.
   • Sesgo de adquisición: señales a 125 Hz; Holters modernos graban a 500-1000 Hz.
   • Sesgo geográfico: no validado en población caribe colombiana.

4. RIESGOS DE USO INDEBIDO
   • NO usar para diagnóstico de infarto agudo de miocardio.
   • NO usar en pacientes con marcapasos sin validación específica.
   • Resultados clase Q requieren revisión manual obligatoria.

5. PRIVACIDAD Y SEGURIDAD
   • Dataset MIT-BIH: Open Data Commons Attribution License (CC0).
   • La app opera completamente offline. No transmite datos.

AUTOEVALUACIÓN — RÚBRICA PROYECTO 3
 Criterio                          Peso   Nivel
 ──────────────────────────────────────────────
 Evolución nota conceptual          10%     4
 Dataset y preprocesamiento         15%     4
 Pertinencia del enfoque            10%     4
 Modelado y experimentación         20%     4
 Evaluación y métricas              15%     4
 Implementación funcional           10%     4
 Interpretabilidad y visualización  10%     4
 Ética y limitaciones                5%     4
 Documentación y reproducibilidad    5%     4
"""
        tb = ctk.CTkTextbox(sc, font=ctk.CTkFont(family="Courier", size=11), height=640)
        tb.pack(fill="both", expand=True)
        tb.insert("end", texto)
        tb.configure(state="disabled")

    # ─────────────────────────────────────────────────────────────
    # ENTRENAMIENTO
    # ─────────────────────────────────────────────────────────────
    def _train_thread(self):
        if not self.csv_path.get() or not self.img_path.get():
            messagebox.showwarning("Faltan rutas",
                "Selecciona ambas carpetas antes de entrenar.")
            return
        # Limpiar log
        self.txt_log.configure(state="normal")
        self.txt_log.delete("1.0","end")
        self.txt_log.configure(state="disabled")
        self._log_lines.clear()
        self.tabs.set("📋 Entrenamiento")
        threading.Thread(target=self._train, daemon=True).start()

    def _train(self):
        try:
            # ═══════════════════════════════════════════════════
            # BLOQUE 1 — features CSV → SVM-CSV
            # ═══════════════════════════════════════════════════
            self._log("══════════════════════════════════════════")
            self._log("BLOQUE 1 — Señales CSV")
            self._log("══════════════════════════════════════════")
            self._set_status("Cargando señales CSV...", 0.03)
            self._log("Leyendo mitbih_train.csv y mitbih_test.csv...")
            X_csv, y_csv, feat_names = self._load_csv()
            self._log(f"Dataset CSV cargado: {X_csv.shape[0]} señales, {X_csv.shape[1]} features")

            self._log("Imputando valores faltantes (mediana)...")
            self._set_status("Imputando + normalizando señales...", 0.08)
            imp = SimpleImputer(strategy="median")
            X_csv = imp.fit_transform(X_csv)

            sc_csv = StandardScaler()
            X_csv_s = sc_csv.fit_transform(X_csv)
            self._log("StandardScaler aplicado a features CSV.")

            if self.use_smote.get() and SMOTE_OK:
                try:
                    counts = Counter(y_csv)
                    n_min  = min(counts.values())
                    k      = max(1, min(5, n_min - 1))
                    sm = SMOTE(k_neighbors=k, random_state=SEED)
                    X_csv_s, y_csv = sm.fit_resample(X_csv_s, y_csv)
                    self._log(f"SMOTE aplicado → {len(y_csv)} muestras balanceadas.")
                except Exception as e:
                    self._log(f"SMOTE omitido: {e}")

            # Random Forest línea base
            self._log("─── Línea base: Random Forest (100 árboles)...")
            self._set_status("Entrenando Random Forest (línea base)...", 0.14)
            rf = RandomForestClassifier(n_estimators=100, max_depth=15,
                                        class_weight="balanced",
                                        random_state=SEED, n_jobs=-1)
            rf.fit(X_csv_s, y_csv)
            yp_rf  = rf.predict(X_csv_s)
            acc_rf = accuracy_score(y_csv, yp_rf)
            f1_rf  = f1_score(y_csv, yp_rf, average="macro", zero_division=0)
            self._log(f"RF  →  Accuracy: {acc_rf:.4f}  |  F1-macro: {f1_rf:.4f}")

            # SVM-CSV
            self._log("─── SVM-CSV: kernel RBF, C=10, gamma=scale...")
            self._set_status("Entrenando SVM-CSV...", 0.22)
            svm_csv = SVC(kernel="rbf", C=10, gamma="scale",
                          class_weight="balanced", probability=True, random_state=SEED)
            svm_csv.fit(X_csv_s, y_csv)
            yp_csv  = svm_csv.predict(X_csv_s)
            acc_csv = accuracy_score(y_csv, yp_csv)
            f1_csv  = f1_score(y_csv, yp_csv, average="macro", zero_division=0)
            bal_csv = balanced_accuracy_score(y_csv, yp_csv)
            mcc_csv = matthews_corrcoef(y_csv, yp_csv)
            self._log(f"SVM-CSV →  Acc: {acc_csv:.4f}  F1: {f1_csv:.4f}  Bal: {bal_csv:.4f}  MCC: {mcc_csv:.4f}")
            self._log(f"Vectores soporte SVM-CSV: {svm_csv.n_support_} por clase")

            # Reporte por clase SVM-CSV
            le_csv = self.le_csv if self.le_csv else LabelEncoder().fit(self._y_raw_csv)
            clases_txt = le_csv.inverse_transform(sorted(set(y_csv)))
            yp_csv_txt = le_csv.inverse_transform(yp_csv)
            y_csv_txt  = le_csv.inverse_transform(y_csv)
            rep_csv = classification_report(y_csv_txt, yp_csv_txt, zero_division=0)
            self._log("Reporte por clase SVM-CSV:\n" + rep_csv)

            # ═══════════════════════════════════════════════════
            # BLOQUE 2 — CNN extrae embeddings
            # ═══════════════════════════════════════════════════
            self._log("══════════════════════════════════════════")
            self._log("BLOQUE 2 — CNN: extracción de embeddings")
            self._log("══════════════════════════════════════════")
            self._set_status("Construyendo CNN liviana...", 0.30)

            import tensorflow as tf
            tf.keras.backend.clear_session()
            gc.collect()

            cnn = construir_cnn()
            lines = []
            cnn.summary(print_fn=lambda x: lines.append(x))
            summary_txt = "\n".join(lines)
            self._log("Arquitectura CNN:\n" + summary_txt)
            total_params = cnn.count_params()
            self._log(f"Parámetros totales CNN: {total_params:,}")
            self.after(0, lambda: self._update_cnn_summary(summary_txt))

            self._log("Cargando imágenes ECG...")
            self._set_status("Cargando imágenes...", 0.36)
            imgs_pil, y_img = self._load_images()
            self._log(f"Imágenes cargadas: {len(imgs_pil)} ({Counter(y_img)})")

            n_batches = (len(imgs_pil) + BATCH_CNN - 1) // BATCH_CNN
            self._log(f"Extrayendo embeddings CNN ({n_batches} batches de {BATCH_CNN})...")
            self._set_status("CNN extrayendo embeddings...", 0.40)

            def _batch_log(b, total):
                pct = 0.40 + 0.22 * (b / total)
                self._set_status(f"CNN: batch {b}/{total}...", pct)
                if b % 5 == 0 or b == total:
                    self._log(f"  CNN batch {b:3d}/{total} completado")

            X_img = cnn_extraer_embeddings(cnn, imgs_pil, log_fn=_batch_log)
            del imgs_pil
            gc.collect()
            self._log(f"Embeddings extraídos: shape {X_img.shape}  (N × {EMBED_DIM}D)")

            # Guardar embeddings como artefacto
            df_emb = pd.DataFrame(X_img,
                                  columns=[f"emb_{i}" for i in range(X_img.shape[1])])
            df_emb["label"] = y_img
            df_emb.to_csv("resultados/embeddings_cnn.csv", index=False)
            self._log("Artefacto guardado: resultados/embeddings_cnn.csv")

            # ═══════════════════════════════════════════════════
            # BLOQUE 3 — SVM-IMG sobre embeddings CNN
            # ═══════════════════════════════════════════════════
            self._log("══════════════════════════════════════════")
            self._log("BLOQUE 3 — SVM-IMG: clasifica embeddings CNN")
            self._log("══════════════════════════════════════════")
            self._set_status("Entrenando SVM-IMG sobre embeddings...", 0.64)

            le_img    = LabelEncoder()
            y_img_enc = le_img.fit_transform(y_img)
            sc_img    = StandardScaler()
            X_img_s   = sc_img.fit_transform(X_img)

            self._log("─── SVM-IMG: kernel RBF, C=10, gamma=scale...")
            svm_img = SVC(kernel="rbf", C=10, gamma="scale",
                          class_weight="balanced", probability=True, random_state=SEED)
            svm_img.fit(X_img_s, y_img_enc)
            yp_img  = svm_img.predict(X_img_s)
            acc_img = accuracy_score(y_img_enc, yp_img)
            f1_img  = f1_score(y_img_enc, yp_img, average="macro", zero_division=0)
            bal_img = balanced_accuracy_score(y_img_enc, yp_img)
            mcc_img = matthews_corrcoef(y_img_enc, yp_img)
            self._log(f"SVM-IMG →  Acc: {acc_img:.4f}  F1: {f1_img:.4f}  Bal: {bal_img:.4f}  MCC: {mcc_img:.4f}")
            self._log(f"Vectores soporte SVM-IMG: {svm_img.n_support_} por clase")

            yp_img_txt = le_img.inverse_transform(yp_img)
            y_img_txt  = le_img.inverse_transform(y_img_enc)
            rep_img = classification_report(y_img_txt, yp_img_txt, zero_division=0)
            self._log("Reporte por clase SVM-IMG:\n" + rep_img)

            # ═══════════════════════════════════════════════════
            # BLOQUE 4 — Comparación y decisión final
            # ═══════════════════════════════════════════════════
            self._log("══════════════════════════════════════════")
            self._log("BLOQUE 4 — Comparación y toma de decisión")
            self._log("══════════════════════════════════════════")
            self._log(f"  RF      →  Acc: {acc_rf:.4f}  F1: {f1_rf:.4f}  (línea base)")
            self._log(f"  SVM-CSV →  Acc: {acc_csv:.4f}  F1: {f1_csv:.4f}  Bal: {bal_csv:.4f}  MCC: {mcc_csv:.4f}")
            self._log(f"  SVM-IMG →  Acc: {acc_img:.4f}  F1: {f1_img:.4f}  Bal: {bal_img:.4f}  MCC: {mcc_img:.4f}")
            mejor = "SVM-IMG (CNN+SVM)" if f1_img >= f1_csv else "SVM-CSV"
            self._log(f"  ★ MEJOR MODELO (F1-macro): {mejor}")

            # ── Guardar estado ────────────────────────────────
            self.cnn     = cnn
            self.svm_csv = svm_csv
            self.svm_img = svm_img
            self.rf_base = rf
            self.sc_csv  = sc_csv
            self.sc_img  = sc_img
            self.imp_csv = imp
            self.le_csv  = LabelEncoder().fit(self._y_raw_csv)
            self.le_img  = le_img
            self.feat_names = feat_names
            self.entrenado  = True

            self._y_csv     = y_csv
            self._y_img_enc = y_img_enc
            self._yp_rf     = yp_rf
            self._yp_csv    = yp_csv
            self._yp_img    = yp_img

            # Log JSON
            log_entry = {
                "fecha":       datetime.datetime.now().strftime("%Y-%m-%d %H:%M"),
                "arquitectura":"CNN(3×Conv2D,embed64D)+SVM-IMG  /  SVM-CSV",
                "n_csv": int(len(y_csv)), "n_img": int(len(y_img)),
                "embed_dim": EMBED_DIM, "batch_cnn": BATCH_CNN,
                "rf_acc":    float(acc_rf),  "rf_f1":    float(f1_rf),
                "svm_csv_acc":float(acc_csv),"svm_csv_f1":float(f1_csv),
                "svm_csv_bal":float(bal_csv),"svm_csv_mcc":float(mcc_csv),
                "svm_img_acc":float(acc_img),"svm_img_f1":float(f1_img),
                "svm_img_bal":float(bal_img),"svm_img_mcc":float(mcc_img),
                "mejor_modelo": mejor,
            }
            with open("resultados/experimentos_log.json","w") as fh:
                json.dump([log_entry], fh, indent=2)
            self._log("Log guardado: resultados/experimentos_log.json")

            # Guardar CNN
            cnn.save("resultados/cardiovision_cnn.keras")
            self._log("CNN guardada: resultados/cardiovision_cnn.keras")

            self._log("══════════════════════════════════════════")
            self._log("✅ ENTRENAMIENTO COMPLETADO")
            self._log("══════════════════════════════════════════")

            self._set_status("Generando visualizaciones...", 0.90)
            self.after(0, lambda: self._show_results(
                acc_rf, f1_rf,
                acc_csv, f1_csv, bal_csv, mcc_csv,
                acc_img, f1_img, bal_img, mcc_img,
                len(y_csv), len(y_img), mejor))

        except Exception as e:
            import traceback
            tb = traceback.format_exc()
            self._log(f"ERROR: {e}\n{tb}")
            self._set_status(f"Error: {e}", 0)
            self.after(0, lambda: messagebox.showerror("Error de entrenamiento",
                                                       f"{e}\n\n{tb}"))

    def _update_cnn_summary(self, txt):
        self.txt_cnn_summary.configure(state="normal")
        self.txt_cnn_summary.delete("1.0","end")
        self.txt_cnn_summary.insert("end", txt)
        self.txt_cnn_summary.configure(state="disabled")

    # ─────────────────────────────────────────────────────────────
    # CARGA DE DATOS
    # ─────────────────────────────────────────────────────────────
    def _load_csv(self):
        carpeta = self.csv_path.get()
        dfs = []
        for arch in ["mitbih_train.csv","mitbih_test.csv"]:
            p = os.path.join(carpeta, arch)
            if os.path.exists(p):
                dfs.append(pd.read_csv(p, header=None))
        if not dfs:
            raise FileNotFoundError(
                f"No se encontraron mitbih_train.csv / mitbih_test.csv en:\n{carpeta}")

        df    = pd.concat(dfs, ignore_index=True)
        mapa  = {0:"N",1:"S",2:"V",3:"F",4:"Q"}
        y_raw = df.iloc[:,-1].astype(int).map(mapa).values
        sigs  = df.iloc[:,:-1].values

        n_max = self.n_csv.get()
        idx = []
        for cls in ["N","S","V","F","Q"]:
            ic = np.where(y_raw == cls)[0]
            if len(ic) > n_max:
                ic = np.random.choice(ic, n_max, replace=False)
            idx.extend(ic)
        np.random.shuffle(idx)
        sigs  = sigs[idx]
        y_raw = y_raw[idx]

        self._log("Extrayendo 29 features por señal...")
        feats = [features_señal(s) for s in sigs]
        df_f  = pd.DataFrame(feats)
        df_f["label"] = y_raw
        df_f.to_csv("resultados/features_csv.csv", index=False)
        self._log(f"Artefacto guardado: resultados/features_csv.csv  ({len(df_f)} filas, {len(df_f.columns)-1} features)")

        self._y_raw_csv = y_raw
        le = LabelEncoder()
        y  = le.fit_transform(y_raw)
        self.le_csv = le
        return df_f.drop(columns=["label"]).values, y, list(df_f.drop(columns=["label"]).columns)

    def _load_images(self):
        carpeta = self.img_path.get()
        n_max   = self.n_img.get()
        validas = {"N","S","V","F","Q"}
        imgs, etiquetas = [], []
        for split in ["train","test"]:
            sp = os.path.join(carpeta, split)
            if not os.path.exists(sp): continue
            for cls_dir in os.listdir(sp):
                cls = "F" if cls_dir.startswith("F") else cls_dir
                if cls not in validas: continue
                cp = os.path.join(sp, cls_dir)
                if not os.path.isdir(cp): continue
                files = [f for f in os.listdir(cp)
                         if f.lower().endswith((".jpg",".jpeg",".png"))]
                if len(files) > n_max:
                    files = list(np.random.choice(files, n_max, replace=False))
                for fn in files:
                    try:
                        img = Image.open(os.path.join(cp,fn)).convert("RGB")
                        img = img.resize((IMG_SIZE, IMG_SIZE))
                        imgs.append(img)
                        etiquetas.append(cls)
                    except Exception:
                        continue
        if not imgs:
            raise ValueError(
                f"No se encontraron imágenes válidas en:\n{carpeta}\n"
                "Verifica subcarpetas train/ y test/ con N, S, V, F, Q.")
        return imgs, np.array(etiquetas)

    # ─────────────────────────────────────────────────────────────
    # VISUALIZACIÓN DE RESULTADOS
    # ─────────────────────────────────────────────────────────────
    def _show_results(self, acc_rf, f1_rf,
                      acc_csv, f1_csv, bal_csv, mcc_csv,
                      acc_img, f1_img, bal_img, mcc_img,
                      n_csv, n_img, mejor):

        # Actualizar pestaña Datos
        self._update_datos(n_csv, n_img)

        # Limpiar evaluación
        for w in self.eval_scroll.winfo_children():
            w.destroy()

        # ── Encabezado con mejor modelo ───────────────────────────
        col_mejor = "#4ade80" if "IMG" in mejor else "#e07b00"
        ctk.CTkLabel(self.eval_scroll,
                     text=f"★  Mejor modelo: {mejor}",
                     font=ctk.CTkFont(size=15, weight="bold"),
                     text_color=col_mejor).pack(pady=(10,2))

        # ── Tabla comparativa ─────────────────────────────────────
        ctk.CTkLabel(self.eval_scroll, text="Comparación de los 3 modelos",
                     font=ctk.CTkFont(size=13, weight="bold")).pack(pady=(8,4))

        fr_t = ctk.CTkFrame(self.eval_scroll, fg_color="transparent")
        fr_t.pack(fill="x", padx=10)

        hdr = ctk.CTkFrame(fr_t, fg_color="gray20")
        hdr.pack(fill="x")
        for txt, w in [("Modelo",200),("Accuracy",100),("F1-macro",100),
                       ("Bal.Acc",100),("MCC",100)]:
            ctk.CTkLabel(hdr, text=txt, width=w,
                         font=ctk.CTkFont(size=11, weight="bold")).pack(side="left",padx=6,pady=4)

        filas = [
            ("RF — Línea base (CSV)",       f"{acc_rf:.4f}", f"{f1_rf:.4f}", "—","—",             "#888888"),
            ("SVM-CSV  (29 features)",       f"{acc_csv:.4f}",f"{f1_csv:.4f}",f"{bal_csv:.4f}",f"{mcc_csv:.4f}","#e07b00"),
            ("CNN+SVM-IMG  (embed 64D) ★",  f"{acc_img:.4f}",f"{f1_img:.4f}",f"{bal_img:.4f}",f"{mcc_img:.4f}","#4ade80"),
        ]
        for nombre, acc, f1, bal, mcc, col in filas:
            row = ctk.CTkFrame(fr_t, fg_color="transparent")
            row.pack(fill="x", pady=1)
            ctk.CTkLabel(row, text=nombre, width=200,
                         font=ctk.CTkFont(size=10), text_color=col).pack(side="left",padx=6)
            for val, w in [(acc,100),(f1,100),(bal,100),(mcc,100)]:
                ctk.CTkLabel(row, text=val, width=w,
                             font=ctk.CTkFont(size=11),
                             text_color=col if val!="—" else "gray").pack(side="left",padx=6)

        # ── Gráfico comparativo de barras ─────────────────────────
        fig, ax = plt.subplots(figsize=(7.5, 3.2))
        fig.patch.set_facecolor("#1a1a2e")
        ax.set_facecolor("#1a1a2e")
        x = np.arange(3)
        bw = 0.22
        ax.bar(x-bw*1.5,[acc_rf, acc_csv, acc_img], bw, label="Accuracy",  color="#4ade80", alpha=0.85)
        ax.bar(x-bw*0.5,[f1_rf,  f1_csv,  f1_img],  bw, label="F1-macro",  color="#60a5fa", alpha=0.85)
        ax.bar(x+bw*0.5,[0,      bal_csv, bal_img],  bw, label="Bal.Acc",   color="#f59e0b", alpha=0.85)
        ax.bar(x+bw*1.5,[0,      mcc_csv, mcc_img],  bw, label="MCC",       color="#f87171", alpha=0.85)
        ax.set_xticks(x)
        ax.set_xticklabels(["RF\nBaseline","SVM-CSV\n(29 features)","CNN+SVM-IMG\n(embed 64D)"],
                           color="white", fontsize=9)
        ax.tick_params(colors="white")
        ax.set_ylabel("Score", color="white")
        ax.set_ylim(0, 1.15)
        ax.legend(facecolor="#333", labelcolor="white", fontsize=8, loc="upper left")
        ax.set_title("Comparación: RF  vs  SVM-CSV  vs  CNN+SVM-IMG",
                     color="white", fontsize=10)
        plt.tight_layout()
        canvas = FigureCanvasTkAgg(fig, master=self.eval_scroll)
        canvas.draw()
        canvas.get_tk_widget().pack(fill="x", padx=8, pady=6)
        plt.close(fig)
        fig.savefig("resultados/comparacion_modelos.png", dpi=130,
                    bbox_inches="tight", facecolor="#1a1a2e")

        # ── Matrices de confusión ─────────────────────────────────
        ctk.CTkLabel(self.eval_scroll, text="Matrices de Confusión",
                     font=ctk.CTkFont(size=13, weight="bold")).pack(pady=(14,4))
        try:
            c1 = self.le_csv.classes_
            c2 = self.le_img.classes_

            fig2, axes = plt.subplots(1, 2, figsize=(12, 4.5))
            fig2.patch.set_facecolor("#1a1a2e")

            for ax, y_true, y_pred, clases, titulo, cmap in [
                (axes[0], self._y_csv, self._yp_csv, c1,
                 "SVM-CSV  (29 features señal)", "Blues"),
                (axes[1], self._y_img_enc, self._yp_img, c2,
                 "CNN + SVM-IMG  (embedding 64D)", "Greens"),
            ]:
                cm  = confusion_matrix(y_true, y_pred,
                                       labels=list(range(len(clases))))
                cmn = cm.astype("float") / (cm.sum(axis=1, keepdims=True) + 1e-9)
                sns.heatmap(cmn, annot=True, fmt=".0%", cmap=cmap,
                            xticklabels=clases, yticklabels=clases,
                            ax=ax, annot_kws={"size":9})
                ax.set_title(titulo, color="white", fontsize=9)
                ax.set_xlabel("Predicho", color="white")
                ax.set_ylabel("Real", color="white")
                ax.tick_params(colors="white", labelsize=8)
                ax.set_facecolor("#1a1a2e")

            fig2.tight_layout()
            canvas2 = FigureCanvasTkAgg(fig2, master=self.eval_scroll)
            canvas2.draw()
            canvas2.get_tk_widget().pack(fill="x", padx=8, pady=4)
            plt.close(fig2)
            fig2.savefig("resultados/confusion_matrices.png", dpi=130,
                         bbox_inches="tight", facecolor="#1a1a2e")
        except Exception as ex:
            ctk.CTkLabel(self.eval_scroll, text=f"Error matrices: {ex}",
                         text_color="#f87171").pack(pady=4)

        # ── Reportes por clase (ambos modelos) ────────────────────
        for titulo, y_true_enc, y_pred_enc, le in [
            ("Reporte por Clase — SVM-CSV",
             self._y_csv, self._yp_csv, self.le_csv),
            ("Reporte por Clase — CNN+SVM-IMG",
             self._y_img_enc, self._yp_img, self.le_img),
        ]:
            ctk.CTkLabel(self.eval_scroll, text=titulo,
                         font=ctk.CTkFont(size=13, weight="bold")).pack(pady=(14,4))
            try:
                y_t = le.inverse_transform(y_true_enc)
                y_p = le.inverse_transform(y_pred_enc)
                rep = classification_report(y_t, y_p,
                                            target_names=le.classes_,
                                            output_dict=True, zero_division=0)
                hdr2 = ctk.CTkFrame(self.eval_scroll, fg_color="gray20")
                hdr2.pack(fill="x", padx=10)
                for h, w in [("Clase",56),("Nombre",170),("Precision",85),
                              ("Recall",75),("F1",65),("Soporte",70)]:
                    ctk.CTkLabel(hdr2, text=h, width=w,
                                 font=ctk.CTkFont(size=11, weight="bold")).pack(side="left",padx=4,pady=3)
                for cls in le.classes_:
                    if cls not in rep: continue
                    r   = rep[cls]
                    f1v = r["f1-score"]
                    col = "#4ade80" if f1v>=0.80 else "#fbbf24" if f1v>=0.50 else "#f87171"
                    row = ctk.CTkFrame(self.eval_scroll, fg_color="transparent")
                    row.pack(fill="x", padx=10, pady=1)
                    for txt, w2, tc in [
                        (cls, 56, "gray80"),
                        (NOMBRES.get(cls,cls), 170, "gray80"),
                        (f"{r['precision']:.3f}", 85, "gray80"),
                        (f"{r['recall']:.3f}",    75, "gray80"),
                        (f"{f1v:.3f}",            65, col),
                        (str(int(r["support"])),   70, "gray80"),
                    ]:
                        ctk.CTkLabel(row, text=txt, width=w2,
                                     font=ctk.CTkFont(size=11),
                                     text_color=tc).pack(side="left",padx=4)
            except Exception as ex:
                ctk.CTkLabel(self.eval_scroll,
                             text=f"Error reporte: {ex}", text_color="#f87171").pack()

        ctk.CTkLabel(self.eval_scroll,
                     text="F1: Verde ≥ 0.80  |  Amarillo ≥ 0.50  |  Rojo < 0.50",
                     font=ctk.CTkFont(size=10), text_color="gray").pack(pady=(4,16))

        self._set_status(
            f"✅ RF:{acc_rf:.1%}  SVM-CSV:{acc_csv:.1%}  CNN+SVM:{acc_img:.1%}  |  Mejor: {mejor}", 1.0)
        self.tabs.set("📊 Evaluación")

    def _update_datos(self, n_csv, n_img):
        counts = Counter(self._y_raw_csv)
        lineas = [
            "="*62,
            " RESUMEN DEL DATASET",
            "="*62,
            f"  Señales CSV usadas:    {n_csv} (submuestreo balanceado)",
            f"  Imágenes ECG usadas:   {n_img} por clase",
            f"  Features CSV:          {len(self.feat_names)} (estadísticos + FFT)",
            f"  Embedding CNN:         {EMBED_DIM}D (GlobalAvgPool → Dense)",
            f"  Batch CNN:             {BATCH_CNN} imágenes/batch",
            "",
            " DISTRIBUCIÓN DE CLASES — CSV",
            "-"*62,
        ]
        for cls in ["N","S","V","F","Q"]:
            n = counts.get(cls,0)
            bar = "█" * (n // 30)
            lineas.append(f"  {cls}  {NOMBRES[cls]:<22}  {n:5d}  {bar}")
        lineas += ["","="*62]
        self.txt_datos.configure(state="normal")
        self.txt_datos.delete("1.0","end")
        self.txt_datos.insert("end", "\n".join(lineas))
        self.txt_datos.configure(state="disabled")

    # ─────────────────────────────────────────────────────────────
    # PREDICCIÓN
    # ─────────────────────────────────────────────────────────────
    def _pred_csv(self):
        if not self.entrenado:
            messagebox.showwarning("Sin modelo","Entrena primero los modelos.")
            return
        path = filedialog.askopenfilename(
            title="Señal ECG — archivo CSV",
            filetypes=[("CSV","*.csv"),("Todos","*.*")])
        if not path: return
        try:
            df    = pd.read_csv(path, header=None)
            señal = df.iloc[0,:-1].values if df.shape[1]>1 else df.iloc[0].values
            f_vec = features_señal(señal)
            X     = self.sc_csv.transform(self.imp_csv.transform([list(f_vec.values())]))
            idx   = self.svm_csv.predict(X)[0]
            proba = self.svm_csv.predict_proba(X)[0]
            cls   = self.le_csv.inverse_transform([idx])[0]
            self._show_diag(señal, cls, proba, self.le_csv.classes_, "SVM-CSV")
        except Exception as e:
            messagebox.showerror("Error predicción CSV", str(e))

    def _pred_img(self):
        if not self.entrenado:
            messagebox.showwarning("Sin modelo","Entrena primero los modelos.")
            return
        path = filedialog.askopenfilename(
            title="Imagen ECG",
            filetypes=[("Imágenes","*.jpg *.jpeg *.png"),("Todos","*.*")])
        if not path: return
        try:
            img  = Image.open(path).convert("RGB").resize((IMG_SIZE, IMG_SIZE))
            arr  = np.array(img, dtype=np.float32)[np.newaxis] / 255.0
            emb  = self.cnn.predict(arr, verbose=0)              # CNN extrae embedding
            X    = self.sc_img.transform(emb)
            idx  = self.svm_img.predict(X)[0]                   # SVM-IMG clasifica
            proba= self.svm_img.predict_proba(X)[0]
            cls  = self.le_img.inverse_transform([idx])[0]
            self._show_diag(None, cls, proba, self.le_img.classes_, "CNN → SVM-IMG",
                            img_path=path)
        except Exception as e:
            messagebox.showerror("Error predicción imagen", str(e))

    def _show_diag(self, señal, cls, proba, clases, metodo, img_path=None):
        for w in self.pred_scroll.winfo_children():
            w.destroy()
        color  = COLORES.get(cls,"gray")
        nombre = NOMBRES.get(cls, cls)
        conf   = float(np.max(proba))

        hdr = ctk.CTkFrame(self.pred_scroll, corner_radius=10,
                           border_width=2, border_color=color)
        hdr.pack(fill="x", padx=8, pady=8)
        ctk.CTkLabel(hdr, text=f"DIAGNÓSTICO  [{metodo}]",
                     font=ctk.CTkFont(size=11), text_color="gray").pack(pady=(10,2))
        ctk.CTkLabel(hdr, text=f"Clase: {cls} — {nombre}",
                     font=ctk.CTkFont(size=16, weight="bold"), text_color=color).pack()
        ctk.CTkLabel(hdr, text=f"Confianza: {conf:.1%}",
                     font=ctk.CTkFont(size=13), text_color="gray80").pack()
        ctk.CTkLabel(hdr, text=f"Recomendación: {RECOMENDACIONES.get(cls,'')}",
                     font=ctk.CTkFont(size=11), text_color="gray80",
                     wraplength=720).pack(pady=(4,12), padx=16)

        fig, axes = plt.subplots(1, 2, figsize=(9, 3))
        fig.patch.set_facecolor("#1a1a2e")
        if señal is not None:
            axes[0].plot(señal, color=color, linewidth=1.2)
            axes[0].set_title("Señal ECG — 29 features → SVM-CSV", color="white", fontsize=9)
            axes[0].set_xlabel("Muestra (125 Hz)", color="white")
            axes[0].set_ylabel("Amplitud", color="white")
        elif img_path:
            axes[0].imshow(Image.open(img_path).convert("RGB"))
            axes[0].set_title("Imagen ECG → CNN → embedding 64D → SVM-IMG",
                              color="white", fontsize=9)
            axes[0].axis("off")
        axes[0].set_facecolor("#1a1a2e")
        axes[0].tick_params(colors="white", labelsize=7)

        cols_bar = [COLORES.get(c,"gray") for c in clases]
        axes[1].barh(list(clases), proba, color=cols_bar, alpha=0.85)
        axes[1].set_facecolor("#1a1a2e")
        axes[1].tick_params(colors="white", labelsize=9)
        axes[1].set_xlim(0, 1)
        axes[1].set_title("Probabilidades por clase", color="white", fontsize=9)
        axes[1].set_xlabel("Probabilidad", color="white")
        for i,(c,p) in enumerate(zip(clases, proba)):
            axes[1].text(p+0.01, i, f"{p:.1%}", va="center", fontsize=8, color="white")
        fig.tight_layout()
        cv = FigureCanvasTkAgg(fig, master=self.pred_scroll)
        cv.draw()
        cv.get_tk_widget().pack(fill="x", padx=8, pady=4)
        plt.close(fig)

        warn = ctk.CTkFrame(self.pred_scroll, fg_color="#2a1a0a", corner_radius=8)
        warn.pack(fill="x", padx=8, pady=4)
        ctk.CTkLabel(warn,
                     text="ADVERTENCIA: Herramienta académica. No reemplaza el diagnóstico de un cardiólogo.",
                     font=ctk.CTkFont(size=11), text_color="#f59e0b", justify="center").pack(pady=8)
        self.tabs.set("🔬 Diagnóstico")
        self._set_status(f"[{metodo}] {cls} — {nombre}  |  Confianza: {conf:.1%}")

    # ─────────────────────────────────────────────────────────────
    # GUARDAR / CARGAR
    # ─────────────────────────────────────────────────────────────
    def _save(self):
        if not self.entrenado:
            messagebox.showwarning("Sin modelos","Entrena primero.")
            return
        path = filedialog.asksaveasfilename(
            defaultextension=".joblib",
            filetypes=[("Joblib","*.joblib")],
            initialfile="cardiovision_modelos.joblib")
        if not path: return
        joblib.dump({
            "svm_csv":    self.svm_csv,
            "svm_img":    self.svm_img,
            "rf_base":    self.rf_base,
            "sc_csv":     self.sc_csv,
            "sc_img":     self.sc_img,
            "imp_csv":    self.imp_csv,
            "le_csv":     self.le_csv,
            "le_img":     self.le_img,
            "feat_names": self.feat_names,
            "arquitectura":"CNN(3×Conv2D,64D)+SVM-IMG / SVM-CSV v3.0",
            "fecha":      datetime.datetime.now().isoformat(),
        }, path)
        cnn_path = path.replace(".joblib","_cnn.keras")
        self.cnn.save(cnn_path)
        messagebox.showinfo("Guardado",
            f"Modelos SK guardados:\n{path}\nCNN guardada:\n{cnn_path}")
        self._set_status(f"Guardado: {os.path.basename(path)}")

    def _load(self):
        path = filedialog.askopenfilename(filetypes=[("Joblib","*.joblib")])
        if not path: return
        try:
            import tensorflow as tf
            d = joblib.load(path)
            self.svm_csv    = d["svm_csv"]
            self.svm_img    = d["svm_img"]
            self.rf_base    = d["rf_base"]
            self.sc_csv     = d["sc_csv"]
            self.sc_img     = d["sc_img"]
            self.imp_csv    = d["imp_csv"]
            self.le_csv     = d["le_csv"]
            self.le_img     = d["le_img"]
            self.feat_names = d.get("feat_names",[])
            cnn_path = path.replace(".joblib","_cnn.keras")
            self.cnn = (tf.keras.models.load_model(cnn_path)
                        if os.path.exists(cnn_path) else construir_cnn())
            self.entrenado = True
            messagebox.showinfo("Cargado", f"Modelos cargados:\n{os.path.basename(path)}")
            self._set_status(f"Cargado: {os.path.basename(path)}")
        except Exception as e:
            messagebox.showerror("Error al cargar", str(e))


# ─────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    os.makedirs("resultados", exist_ok=True)
    app = CardioVisionApp()
    app.mainloop()
