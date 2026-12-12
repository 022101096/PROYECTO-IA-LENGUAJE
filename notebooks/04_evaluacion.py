# %% [markdown]
# # Fase 5 de CRISP-DM: Evaluación
#
# Se evalúa el modelo con datos que **no vio** durante el entrenamiento:
#
# 1. Conjunto de prueba por bloques (unas 11 600 imágenes, 400 por clase).
# 2. Prueba original de Kaggle (28 imágenes).
# 3. Fotos propias tomadas con la cámara web (`data/propias/`, si existen).
#
# Luego se revisan los errores, los mapas de atención del ViT, la velocidad, la comparación con ResNet50
# y el cumplimiento de los criterios de éxito definidos en la fase 1.

# %%
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path.cwd().parent))
import matplotlib.pyplot as plt
from PIL import Image

from src import config
from src.evaluar import evaluar, mapas_atencion, comparar, verificar_criterios


def mostrar(ruta, ancho=11):
    img = Image.open(ruta); plt.figure(figsize=(ancho, ancho * img.height / img.width))
    plt.imshow(img); plt.axis("off"); plt.show()


# %% [markdown]
# ## 5.1 Métricas del Vision Transformer

# %%
res_vit = evaluar("vit")

# %%
mostrar(config.FIGURAS / "fase5_confusion_vit.png", 9)

# %%
mostrar(config.FIGURAS / "fase5_f1_por_clase_vit.png")
import pandas as pd
rep = pd.read_csv(config.TABLAS / "reporte_clasificacion_vit.csv", index_col=0)
print(rep.loc[config.CLASES].sort_values("f1-score").head(8).to_string())

# %% [markdown]
# ## 5.2 Análisis de errores

# %%
if (config.FIGURAS / "fase5_errores_vit.png").exists():
    mostrar(config.FIGURAS / "fase5_errores_vit.png")
print(pd.read_csv(config.TABLAS / "confusiones_vit.csv").head(10).to_string(index=False))

# %% [markdown]
# ## 5.3 Explicabilidad: mapas de atención
# Zonas rojas = parches en los que más se fijó el Transformer. Lo deseable es que estén sobre los dedos, no sobre el fondo.

# %%
mapas_atencion(8)
plt.show()

# %% [markdown]
# ## 5.4 Comparación con ResNet50

# %%
if config.ruta_checkpoint("resnet50").exists():
    res_rn = evaluar("resnet50")
tabla = comparar()
print(tabla.round(4).to_string(index=False))
if (config.FIGURAS / "fase5_comparacion_modelos.png").exists():
    mostrar(config.FIGURAS / "fase5_comparacion_modelos.png", 7)

# %% [markdown]
# ## 5.5 Criterios de éxito de la fase 1

# %%
criterios = verificar_criterios("vit")
print(criterios.to_string(index=False))
print("\nResumen completo:")
print(json.dumps(json.load(open(config.REPORTES / "evaluacion_vit.json", encoding="utf-8")), ensure_ascii=False, indent=1))
