"""Descarga unos videos de WLASL para validar el reconocimiento de palabras."""
import json
import shutil
from pathlib import Path

from huggingface_hub import hf_hub_download

RAIZ = Path(__file__).resolve().parent.parent
CACHE = Path.home() / ".cache" / "huggingface" / "hub" / "datasets--Voxel51--WLASL"
MUESTRAS = next(CACHE.glob("snapshots/*/samples.json"))
DESTINO = RAIZ / "data" / "wlasl_videos"
OBJETIVOS = [
    "hello", "eat", "drink", "water", "yes", "no",
    "please", "help", "good", "bad", "love", "family",
]
POR_PALABRA = 3

datos = json.loads(MUESTRAS.read_text(encoding="utf-8"))["samples"]
seleccion = {}
for muestra in datos:
    etiqueta = muestra["gloss"]["label"]
    if etiqueta not in OBJETIVOS:
        continue
    tamano = (muestra.get("metadata") or {}).get("size_bytes") or 0
    if tamano > 1_500_000:
        continue
    lista = seleccion.setdefault(etiqueta, [])
    if len(lista) >= POR_PALABRA:
        continue
    lista.append(muestra["filepath"])

for etiqueta, rutas in seleccion.items():
    for ruta in rutas:
        origen = hf_hub_download("Voxel51/WLASL", ruta, repo_type="dataset")
        destino = DESTINO / etiqueta / Path(ruta).name
        destino.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(origen, destino)
        print(etiqueta, destino.name, destino.stat().st_size)
print("total:", sum(1 for _ in DESTINO.rglob("*.mp4")))
