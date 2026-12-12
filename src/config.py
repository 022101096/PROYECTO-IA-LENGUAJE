"""Configuración central del proyecto: rutas, clases e hiperparámetros.

Todas las rutas se pueden cambiar con variables de entorno, sin tocar el código:
  ASL_DATA        carpeta del dataset descomprimido (por defecto data/raw)
  ASL_PROCESSED   carpeta de imágenes preparadas (por defecto data/processed)
  ASL_PROPIAS     carpeta de fotos propias para evaluar (por defecto data/propias)
"""
import os
from pathlib import Path

RAIZ = Path(__file__).resolve().parent.parent

DATA_RAW = Path(os.environ.get("ASL_DATA", RAIZ / "data" / "raw"))
TRAIN_RAW = DATA_RAW / "asl_alphabet_train" / "asl_alphabet_train"
TEST_RAW = DATA_RAW / "asl_alphabet_test" / "asl_alphabet_test"
DATA_PROC = Path(os.environ.get("ASL_PROCESSED", RAIZ / "data" / "processed"))
DATA_PROPIAS = Path(os.environ.get("ASL_PROPIAS", RAIZ / "data" / "propias"))
MODELOS = RAIZ / "models"
REPORTES = RAIZ / "reports"
FIGURAS = REPORTES / "figures"
TABLAS = REPORTES / "tablas"

CLASES = [chr(c) for c in range(ord("A"), ord("Z") + 1)] + ["del", "nothing", "space"]
NUM_CLASES = len(CLASES)
IDX = {c: i for i, c in enumerate(CLASES)}

SEMILLA = 42

# ---------------- Fase 3: preparación ----------------
BORDE_PX = 3              # píxeles que se recortan en cada lado (marco azul detectado en la fase 2)
MARGEN_MANO = 0.25        # margen alrededor de la mano detectada (fracción del lado del recuadro)
TAM_GUARDADO = 256        # lado de las imágenes preparadas (luego se recortan a 224)
PROP_TRAIN, PROP_VAL = 0.70, 0.15   # el resto (0.15) es prueba
HUECO = 50                # imágenes descartadas entre bloques para evitar casi-duplicados en la frontera

# ---------------- Fase 4: modelado ----------------
BACKBONES = {
    # nombre corto: (identificador, tipo, media, desviación)
    "vit": ("google/vit-base-patch16-224", "vit", [0.5, 0.5, 0.5], [0.5, 0.5, 0.5]),
    "resnet50": ("IMAGENET1K_V2", "resnet", [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
}
TAM_ENTRADA = 224
EPOCAS = 5
EPOCAS_CACHE = 30
BATCH = 64
LR = 1e-3
WEIGHT_DECAY = 0.01
LABEL_SMOOTHING = 0.1
NUM_WORKERS = int(os.environ.get("ASL_WORKERS", "4"))

# ---------------- Fase 6: aplicación ----------------
VENTANA_ESTABLE = 15      # cuadros que se miran para aceptar una letra
MIN_VOTOS = 12            # de esos 15, cuántos deben coincidir
MIN_CONFIANZA = 0.60      # confianza media mínima para aceptar


def ruta_checkpoint(backbone="vit"):
    return MODELOS / f"asl_{backbone}_cabeza.pt"


def asegurar_carpetas():
    for p in [DATA_PROC, MODELOS, FIGURAS, TABLAS]:
        p.mkdir(parents=True, exist_ok=True)
