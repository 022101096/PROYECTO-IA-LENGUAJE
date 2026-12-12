"""Verifica que la PC esté lista para entrenar. Ejecutar desde la carpeta del proyecto:
    python tools/verificar_entorno.py
"""
import importlib
import platform
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
ok = True


def linea(nombre, estado, detalle=""):
    print(f"[{'OK' if estado else 'FALTA'}] {nombre:<28} {detalle}")


print(f"Python {sys.version.split()[0]} en {platform.system()} {platform.release()}")
if sys.version_info < (3, 9) or sys.version_info >= (3, 13):
    print("  Recomendado: Python 3.10, 3.11 o 3.12 (MediaPipe puede no tener versión para otras).")

for m in ["numpy", "pandas", "matplotlib", "PIL", "sklearn", "torch", "torchvision", "transformers",
          "mediapipe", "cv2", "onnx", "onnxruntime", "gradio", "pyttsx3"]:
    try:
        mod = importlib.import_module(m); linea(m, True, getattr(mod, "__version__", ""))
    except Exception as e:
        linea(m, False, str(e)[:60])
        if m not in ("gradio", "pyttsx3", "onnx", "onnxruntime"):
            ok = False

try:
    import torch
    cuda = torch.cuda.is_available()
    linea("GPU con CUDA", cuda, torch.cuda.get_device_name(0) if cuda else "PyTorch no ve la GPU")
    if cuda:
        cap = torch.cuda.get_device_capability(0)
        print(f"     capacidad {cap[0]}.{cap[1]} | CUDA de PyTorch {torch.version.cuda} | "
              f"memoria {torch.cuda.get_device_properties(0).total_memory/1e9:.1f} GB")
        x = torch.randn(2048, 2048, device="cuda"); y = (x @ x).sum().item()
        linea("Cálculo de prueba en GPU", True, "multiplicación de matrices correcta")
    else:
        ok = False
        print("     Instala PyTorch con CUDA: pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128")
except Exception as e:
    linea("GPU con CUDA", False, str(e)[:80]); ok = False

from src import config
linea("Dataset de entrenamiento", config.TRAIN_RAW.exists(), str(config.TRAIN_RAW))
linea("Dataset de prueba (Kaggle)", config.TEST_RAW.exists(), str(config.TEST_RAW))
ok = ok and config.TRAIN_RAW.exists()
libre = shutil.disk_usage(config.RAIZ).free / 1e9
linea("Espacio libre en disco", libre > 5, f"{libre:.0f} GB (se necesitan ~5 GB)")

try:
    from src.mano import descargar_modelo_mano
    r = descargar_modelo_mano(); linea("Modelo de MediaPipe", r.exists(), str(r))
except Exception as e:
    linea("Modelo de MediaPipe", False, str(e)[:80]); ok = False

print("\nTODO LISTO para entrenar." if ok else "\nHay elementos en FALTA: revisa la guía (GUIA_ENTRENAMIENTO.md).")
