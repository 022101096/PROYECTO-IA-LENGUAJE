"""Evalúa el checkpoint I3D de WLASL con los videos descargados."""
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ / "tools"))
from pytorch_i3d import InceptionI3d  # noqa: E402

VIDEOS = RAIZ / "data" / "wlasl_videos"
PESOS = RAIZ / "models" / "asl_i3d" / "pytorch_model.bin"
CLASES = RAIZ / "models" / "asl_i3d" / "wlasl_class_list.txt"

lineas = CLASES.read_text(encoding="utf-8").splitlines()
etiquetas = {}
for linea in lineas:
    partes = linea.split("\t")
    if len(partes) == 2:
        etiquetas[int(partes[0])] = partes[1].strip()
print("clases:", len(etiquetas), "hello en lista:", "hello" in etiquetas.values())

print("cargando I3D…")
modelo = InceptionI3d(2000, in_channels=3)
estado = torch.load(PESOS, map_location="cpu", weights_only=False)
faltan, sobran = modelo.load_state_dict(estado, strict=False)
print("faltan:", len(faltan), "sobran:", len(sobran))
dispositivo = torch.device("cuda" if torch.cuda.is_available() else "cpu")
modelo.to(dispositivo).eval()

media = np.array([0.45, 0.45, 0.45], dtype=np.float32)
desv = np.array([0.225, 0.225, 0.225], dtype=np.float32)


def cargar_video(ruta, n=32):
    captura = cv2.VideoCapture(str(ruta))
    total = int(captura.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
    indices = np.linspace(0, max(total - 1, 0), n).astype(int)
    frames = []
    for indice in indices:
        captura.set(cv2.CAP_PROP_POS_FRAMES, int(indice))
        ok, frame = captura.read()
        if not ok:
            continue
        frame = cv2.resize(frame, (224, 224), interpolation=cv2.INTER_LINEAR)
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        frame = (frame - media) / desv
        frames.append(frame)
    captura.release()
    while len(frames) < n:
        frames.append(frames[-1] if frames else np.zeros((224, 224, 3), dtype=np.float32))
    arreglo = np.stack(frames[:n]).transpose(3, 0, 1, 2)
    return torch.from_numpy(arreglo[None]).float()


aciertos1 = aciertos5 = total = 0
for ruta in sorted(VIDEOS.rglob("*.mp4")):
    verdad = ruta.parent.name
    if verdad not in etiquetas.values():
        print(verdad, "no está en la lista de clases; se omite")
        continue
    x = cargar_video(ruta).to(dispositivo)
    with torch.no_grad():
        salida = modelo(x)
    # La salida es (1, clases, segmentos temporales); se promedian los segmentos.
    logits = salida.mean(dim=2)[0]
    p = torch.softmax(logits, dim=0).cpu().numpy()
    orden = np.argsort(-p)[:5]
    top = [(etiquetas[int(i)], round(float(p[int(i)]), 4)) for i in orden]
    total += 1
    aciertos1 += top[0][0] == verdad
    aciertos5 += verdad in [t[0] for t in top]
    print(f"{verdad:8s} -> {top[0][0]:12s} {top[0][1]:.3f}  top5={[t[0] for t in top]}")
print(f"\nTop1: {aciertos1}/{total} = {aciertos1 / max(total, 1):.1%}")
print(f"Top5: {aciertos5}/{total} = {aciertos5 / max(total, 1):.1%}")
