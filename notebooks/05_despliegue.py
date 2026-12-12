# %% [markdown]
# # Fase 6 de CRISP-DM: Despliegue
#
# 1. Exportar el modelo completo a **ONNX** (y opcionalmente a **OpenVINO** para la NPU Intel AI Boost).
# 2. Comprobar que el modelo exportado da las mismas predicciones que el de PyTorch.
# 3. Medir la velocidad de cada motor.
# 4. Ejecutar las aplicaciones: `app/app_camara.py` (tiempo real) y `app/app_web.py` (Gradio).

# %%
import json, sys, time
from pathlib import Path
sys.path.insert(0, str(Path.cwd().parent))
import numpy as np
from PIL import Image

from src import config
from src.exportar import exportar_onnx
from src.inferencia import Predictor, Estabilizador
from src.preparar_datos import cargar_manifiesto

EXPORTAR_OPENVINO = False   # True si se instaló openvino y se quiere probar la NPU

# %%
ruta_onnx, diferencia = exportar_onnx("vit")
if EXPORTAR_OPENVINO:
    from src.exportar import exportar_openvino
    exportar_openvino("vit")

# %% [markdown]
# ## Concordancia y velocidad de los motores
# Se usan 300 imágenes del conjunto de prueba (ya recortadas), sin MediaPipe, para comparar solo el modelo.

# %%
df = cargar_manifiesto(); df = df[df.conjunto == "test"].sample(300, random_state=config.SEMILLA)
imgs = [Image.open(config.DATA_PROC / r).convert("RGB") for r in df.ruta]
motores = ["torch", "onnx"] + (["openvino"] if EXPORTAR_OPENVINO else [])
preds, filas = {}, []
for motor in motores:
    p = Predictor(motor, con_mano=False)
    p.probabilidades(imgs[0])  # calentamiento
    t0 = time.perf_counter(); salida = [int(np.argmax(p.probabilidades(im))) for im in imgs]
    ms = (time.perf_counter() - t0) / len(imgs) * 1000
    preds[motor] = np.array(salida)
    filas.append({"motor": motor, "ms_por_imagen": round(ms, 2),
                  "exactitud": round(float((preds[motor] == df.etiqueta.values).mean()), 4)})
for f in filas:
    f["concordancia_con_torch"] = round(float((preds[f["motor"]] == preds["torch"]).mean()), 4)
    print(f)
json.dump({"diferencia_max_onnx": diferencia, "motores": filas},
          open(config.REPORTES / "despliegue.json", "w", encoding="utf-8"), ensure_ascii=False, indent=2)

# %% [markdown]
# ## Prueba del estabilizador (letras a palabras)
# Simulación: 20 cuadros de «H», 20 de «O», 20 de «L», 20 de «A».

# %%
est = Estabilizador()
for letra in "HOLA":
    for _ in range(20):
        est.actualizar(letra, 0.95)
print("Texto formado:", est.texto)

# %% [markdown]
# ## Cómo ejecutar las aplicaciones
# Desde la carpeta del proyecto, con el entorno activado:
#
# ```
# python app/app_camara.py                 # tiempo real con la cámara (PyTorch)
# python app/app_camara.py --motor onnx    # usando el modelo ONNX
# python app/app_web.py                    # interfaz web en http://127.0.0.1:7860
# ```
