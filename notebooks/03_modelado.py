# %% [markdown]
# # Fase 4 de CRISP-DM: Modelado
#
# **Técnica:** transfer learning.
# **Modelo:** Vision Transformer `google/vit-base-patch16-224` (Dosovitskiy et al., 2021), preentrenado en ImageNet.
#
# El ViT divide la imagen de 224×224 en 196 parches de 16×16, los convierte en vectores, les suma su posición y los
# procesa con 12 capas de auto-atención. El token [CLS] resume la imagen en 768 valores.
# Con transfer learning **todo el ViT se congela** y solo se entrena una cabeza nueva (LayerNorm + Dropout + Linear de 29 salidas).
#
# | Hiperparámetro | Valor |
# |---|---|
# | Épocas | 5 (se guarda la mejor según la validación) |
# | Tamaño de lote | 64 |
# | Optimizador | AdamW, tasa de aprendizaje 0,001, weight decay 0,01 |
# | Programación de la tasa | calentamiento lineal + coseno |
# | Pérdida | entropía cruzada con label smoothing 0,1 |
# | Precisión | mixta (FP16) en GPU |
#
# Como comparación se entrena también una CNN clásica (ResNet50) con la misma técnica.

# %%
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path.cwd().parent))
import torch
import matplotlib.pyplot as plt
from PIL import Image

from src import config
from src.modelo import construir_backbone, construir_cabeza, contar_parametros
from src.entrenar import entrenar

ENTRENAR_RESNET = True   # comparación con una CNN (tarda unos minutos más)
print("PyTorch", torch.__version__, "| CUDA disponible:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))


def mostrar(ruta, ancho=11):
    img = Image.open(ruta); plt.figure(figsize=(ancho, ancho * img.height / img.width))
    plt.imshow(img); plt.axis("off"); plt.show()


# %% [markdown]
# ## 4.1 Arquitectura y parámetros

# %%
bb = construir_backbone("vit"); cabeza = construir_cabeza(bb.dim)
t_bb, e_bb = contar_parametros(bb); t_c, e_c = contar_parametros(cabeza)
print(f"Backbone ViT: {t_bb:,} parámetros, entrenables: {e_bb:,} (congelado)")
print(f"Cabeza nueva: {t_c:,} parámetros, entrenables: {e_c:,}")
print(f"Se entrena el {100*e_c/(t_bb+t_c):.3f} % de los parámetros del modelo")
print(cabeza)
del bb

# %% [markdown]
# ## 4.2 Entrenamiento del Vision Transformer

# %%
historial_vit, resumen_vit = entrenar("vit", modo="online")
print(historial_vit.round(4).to_string(index=False))

# %%
mostrar(config.FIGURAS / "fase4_curvas_vit.png")

# %% [markdown]
# ## 4.3 Modelo de comparación: ResNet50 (CNN)
# Se usa el modo «cache»: las características se extraen una vez y la cabeza se entrena 30 épocas sobre ellas.

# %%
if ENTRENAR_RESNET:
    historial_rn, resumen_rn = entrenar("resnet50", modo="cache")
    print(historial_rn.tail(5).round(4).to_string(index=False))
    mostrar(config.FIGURAS / "fase4_curvas_resnet50.png")

# %%
for bb_ in config.BACKBONES:
    r = config.REPORTES / f"entrenamiento_{bb_}.json"
    if r.exists():
        print(json.dumps(json.load(open(r, encoding="utf-8")), ensure_ascii=False))
