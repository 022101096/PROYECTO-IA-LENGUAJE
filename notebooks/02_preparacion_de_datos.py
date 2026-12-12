# %% [markdown]
# # Fase 3 de CRISP-DM: Preparación de los datos
#
# **Proyecto:** Sistema inteligente basado en arquitectura Transformer para el reconocimiento del alfabeto en lengua de señas
#
# Esta fase atiende los hallazgos de la fase 2:
#
# | Hallazgo de la fase 2 | Acción en esta fase |
# |---|---|
# | Imágenes consecutivas casi idénticas (provienen de video) | División en entrenamiento / validación / prueba **por bloques contiguos**, con un hueco de 50 imágenes entre bloques |
# | Marco azul de 1 píxel en el 100 % de las imágenes | Se recortan 3 píxeles de cada borde |
# | Misma escena de fondo en todas las imágenes | Recorte de la mano con **MediaPipe Hand Landmarker** |
# | Iluminación muy variable | Aumento de datos de brillo y contraste, y normalización |
# | Mano derecha en el dataset | Volteo horizontal aleatorio en el aumento de datos |
#
# Tareas de CRISP-DM cubiertas: selección, limpieza, construcción, integración y formateo de los datos.

# %%
import json, sys, time
from pathlib import Path
sys.path.insert(0, str(Path.cwd().parent))
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from PIL import Image

from src import config
from src.preparar_datos import construir_plan, dividir_por_bloques, preparar, cargar_manifiesto
from src.datos import transformaciones

USAR_MANO = True     # False = solo quitar el marco (si MediaPipe no se puede instalar)
LIMITE = None        # por ejemplo 50 para una prueba rápida; None = dataset completo
config.asegurar_carpetas()
print("Dataset original:", config.TRAIN_RAW, "| existe:", config.TRAIN_RAW.exists())
print("Destino de las imágenes preparadas:", config.DATA_PROC)

# %% [markdown]
# ## 3.1 Selección de los datos: división por bloques
# En cada clase, las imágenes se ordenan por su número. El primer 70 % va a entrenamiento, luego se descartan
# 50 imágenes, el siguiente tramo va a validación, se descartan otras 50 y el resto va a prueba.

# %%
plan = construir_plan(limite=LIMITE)
resumen_div = plan.groupby("conjunto").size().reindex(["train", "val", "test"])
print(resumen_div.to_string())
print("Por clase:", plan[plan.clase == "A"].groupby("conjunto").size().reindex(["train", "val", "test"]).to_dict())
tr, va, te = dividir_por_bloques(3000)
fig, ax = plt.subplots(figsize=(11, 1.6))
for nombre, idx, color in (("Entrenamiento", tr, "#1F3A5F"), ("Validación", va, "#2A9D8F"), ("Prueba", te, "#E76F51")):
    ax.barh(0, len(idx), left=idx[0], color=color, label=f"{nombre} ({len(idx)})")
ax.set_yticks([]); ax.set_xlabel("Número de imagen dentro de la clase (orden de captura)")
ax.set_xlim(0, 3000); ax.legend(ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.6), frameon=False)
ax.set_title("División por bloques de una clase (los huecos blancos se descartan)", pad=28)
plt.tight_layout(); plt.savefig(config.FIGURAS / "fase3_division_bloques.png", dpi=150); plt.show()

# %% [markdown]
# ## 3.2 Limpieza y construcción: quitar el marco y recortar la mano
# Cada imagen se procesa con el mismo pipeline que usará la aplicación: quitar el marco, detectar la mano,
# recortar un cuadrado con 25 % de margen y guardar a 256×256. Si MediaPipe no encuentra la mano, se guarda la imagen completa.

# %%
t0 = time.time()
manifiesto = preparar(usar_mano=USAR_MANO, limite=LIMITE)
print(f"Tiempo total: {(time.time()-t0)/60:.1f} min")

# %%
m = cargar_manifiesto()
tasa = m.groupby("clase").mano_detectada.mean().reindex(config.CLASES)
print(f"Mano detectada en {m.mano_detectada.mean()*100:.1f} % de las imágenes")
print("Clases con menor detección:", tasa.sort_values().head(5).round(3).to_dict())
fig, ax = plt.subplots(figsize=(12, 3.4))
ax.bar(tasa.index, tasa.values * 100, color=["#BBBBBB" if c == "nothing" else "#2A9D8F" for c in tasa.index])
ax.set_ylabel("% con mano detectada"); ax.set_ylim(0, 105)
ax.set_title("Detección de la mano con MediaPipe por clase («nothing» no tiene mano)")
ax.spines[["top", "right"]].set_visible(False); plt.xticks(rotation=60)
plt.tight_layout(); plt.savefig(config.FIGURAS / "fase3_deteccion_mano.png", dpi=150); plt.show()

# %% [markdown]
# ## 3.3 Antes y después del procesamiento

# %%
ejemplos = ["A", "G", "M", "R", "V", "space"]
fig, axes = plt.subplots(2, len(ejemplos), figsize=(2.3 * len(ejemplos), 5))
for k, c in enumerate(ejemplos):
    fila = m[(m.clase == c) & (m.conjunto == "train")].sample(1, random_state=config.SEMILLA).iloc[0]
    original = config.TRAIN_RAW / c / Path(fila.ruta).name
    axes[0, k].imshow(Image.open(original)); axes[0, k].set_title(f"{c} original", fontsize=10)
    axes[1, k].imshow(Image.open(config.DATA_PROC / fila.ruta))
    axes[1, k].set_title("mano recortada" if fila.mano_detectada else "sin detección", fontsize=10)
    axes[0, k].axis("off"); axes[1, k].axis("off")
plt.suptitle("Imágenes antes (arriba) y después (abajo) de la preparación"); plt.tight_layout()
plt.savefig(config.FIGURAS / "fase3_antes_despues.png", dpi=150); plt.show()

# %% [markdown]
# ## 3.4 Formateo: aumento de datos y normalización
# En entrenamiento se aplican recorte aleatorio, volteo horizontal, rotación de ±12° y cambios de brillo,
# contraste, saturación y tono. Después la imagen se lleva a 224×224 y se normaliza como espera el ViT.

# %%
tf = transformaciones("vit", entrenamiento=True)
img = Image.open(config.DATA_PROC / m[m.conjunto == "train"].sample(1, random_state=1).iloc[0].ruta)
fig, axes = plt.subplots(1, 8, figsize=(16, 2.4))
for ax in axes:
    t = tf(img).permute(1, 2, 0).numpy() * 0.5 + 0.5
    ax.imshow(np.clip(t, 0, 1)); ax.axis("off")
plt.suptitle("Ocho versiones aumentadas de la misma imagen"); plt.tight_layout()
plt.savefig(config.FIGURAS / "fase3_aumento_datos.png", dpi=150); plt.show()

# %%
resumen = {"imagenes": {k: int(v) for k, v in m.groupby("conjunto").size().items()},
           "por_clase": {k: int(v) for k, v in m[m.clase == "A"].groupby("conjunto").size().items()},
           "mano_detectada_pct": round(float(m.mano_detectada.mean() * 100), 1),
           "mano_detectada_por_clase": {k: round(float(v * 100), 1) for k, v in tasa.items()},
           "usar_mano": USAR_MANO, "borde_px": config.BORDE_PX, "margen_mano": config.MARGEN_MANO,
           "tam_guardado": config.TAM_GUARDADO, "hueco": config.HUECO}
json.dump(resumen, open(config.REPORTES / "preparacion.json", "w", encoding="utf-8"), ensure_ascii=False, indent=2)
print(json.dumps(resumen, ensure_ascii=False, indent=1))
