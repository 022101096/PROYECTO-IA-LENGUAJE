"""Descarga videos de WLASL para entrenar el reconocimiento de señas completas.

WLASL se distribuye como un dataset de Hugging Face (Voxel51/WLASL) con un
``samples.json`` que describe ~12 000 videos de 2 000 clases. Este script
descarga TODOS los videos disponibles de las palabras que usa la aplicación
(las 49 de ``src/palabras.py``) más un conjunto de palabras ajenas que sirve
como clase "desconocida" para rechazar señas que no están en el vocabulario.

Uso:
    python tools/descargar_wlasl.py
    python tools/descargar_wlasl.py --max-por-palabra 6
    python tools/descargar_wlasl.py --palabras hello,eat,drink --sin-desconocidas

Los videos quedan en ``data/wlasl_videos/<palabra>/`` y el manifiesto en
``reports/wlasl_manifest.json`` (con etiqueta, archivo y metadatos).
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from collections import defaultdict
from pathlib import Path

RAIZ = Path(__file__).resolve().parent.parent
if str(RAIZ) not in sys.path:
    sys.path.insert(0, str(RAIZ))

from src.palabras import PALABRAS_ES  # noqa: E402

CACHE = Path.home() / ".cache" / "huggingface" / "hub" / "datasets--Voxel51--WLASL"
DESTINO = RAIZ / "data" / "wlasl_videos"
MANIFIESTO = RAIZ / "reports" / "wlasl_manifest.json"

# Palabras que no están en el vocabulario de la app: se usan para comprobar que
# el modelo rechaza señas desconocidas (evaluación de "unknown").
DESCONOCIDAS = [
    "banana", "bird", "cat", "computer", "doctor", "dog", "fish", "house",
    "money", "music", "phone", "pizza", "rain", "run", "sleep", "sun", "tree",
    "walk",
]


def _samples() -> list[dict]:
    archivo = next(CACHE.glob("snapshots/*/samples.json"))
    return json.loads(archivo.read_text(encoding="utf-8"))["samples"]


def _seleccionar(samples, palabras, max_por_palabra: int, tamano_max: int):
    por_etiqueta = defaultdict(list)
    for muestra in samples:
        etiqueta = muestra.get("gloss", {}).get("label")
        if etiqueta not in palabras:
            continue
        tamano = (muestra.get("metadata") or {}).get("size_bytes") or 0
        if tamano_max and tamano > tamano_max:
            continue
        por_etiqueta[etiqueta].append(muestra)
    seleccion = {}
    for etiqueta in palabras:
        muestras = sorted(
            por_etiqueta.get(etiqueta, []),
            key=lambda m: (m.get("metadata") or {}).get("size_bytes") or 0,
        )
        if max_por_palabra:
            muestras = muestras[:max_por_palabra]
        if muestras:
            seleccion[etiqueta] = muestras
    return seleccion


def descargar(seleccion, forzar: bool = False):
    from huggingface_hub import hf_hub_download

    manifiesto = {}
    if MANIFIESTO.exists() and not forzar:
        manifiesto = json.loads(MANIFIESTO.read_text(encoding="utf-8"))
    videos = manifiesto.setdefault("videos", {})
    total = 0
    for etiqueta, muestras in sorted(seleccion.items()):
        registros = videos.setdefault(etiqueta, [])
        nombres = {r["archivo"] for r in registros}
        for muestra in muestras:
            nombre = Path(muestra["filepath"]).name
            if nombre in nombres:
                total += 1
                continue
            destino = DESTINO / etiqueta / nombre
            if destino.exists():
                total += 1
            else:
                try:
                    origen = hf_hub_download(
                        "Voxel51/WLASL", muestra["filepath"], repo_type="dataset"
                    )
                except Exception as exc:  # un video roto no debe detener la descarga
                    print(f"  ! {etiqueta}/{nombre}: {exc}")
                    continue
                destino.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy(origen, destino)
                total += 1
            meta = muestra.get("metadata") or {}
            registros.append(
                {
                    "archivo": nombre,
                    "filepath": muestra["filepath"],
                    "size_bytes": meta.get("size_bytes"),
                    "width": meta.get("frame_width"),
                    "height": meta.get("frame_height"),
                    "fps": meta.get("frame_rate"),
                    "frames": meta.get("total_frame_count"),
                    "duration": meta.get("duration"),
                }
            )
            nombres.add(nombre)
            print(f"  {etiqueta:12s} {nombre:14s} {(meta.get('size_bytes') or 0) / 1e6:5.2f} MB")
        print(f"{etiqueta}: {len(registros)} videos")
    MANIFIESTO.parent.mkdir(parents=True, exist_ok=True)
    MANIFIESTO.write_text(
        json.dumps(
            {
                "fuente": "Voxel51/WLASL (Hugging Face)",
                "vocabulario": sorted(seleccion),
                "total": total,
                "videos": dict(sorted(videos.items())),
            },
            ensure_ascii=False,
            indent=1,
        ),
        encoding="utf-8",
    )
    return total


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--palabras", default=None, help="lista separada por comas; por defecto el vocabulario de la app")
    ap.add_argument("--max-por-palabra", type=int, default=0, help="0 = todos los disponibles")
    ap.add_argument("--tamano-max-mb", type=float, default=12.0)
    ap.add_argument("--sin-desconocidas", action="store_true")
    ap.add_argument("--forzar", action="store_true", help="volver a revisar aunque exista el manifiesto")
    args = ap.parse_args()

    if args.palabras:
        palabras = [p.strip().lower() for p in args.palabras.split(",") if p.strip()]
    else:
        palabras = sorted(PALABRAS_ES)
        if not args.sin_desconocidas:
            palabras += DESCONOCIDAS
    print(f"palabras objetivo: {len(palabras)}")
    samples = _samples()
    seleccion = _seleccionar(
        samples, set(palabras), args.max_por_palabra, args.tamano_max_mb * 1_000_000
    )
    faltan = [p for p in palabras if p not in seleccion]
    if faltan:
        print("sin videos disponibles:", faltan)
    print(
        "videos a descargar:",
        sum(len(v) for v in seleccion.values()),
        "en",
        len(seleccion),
        "palabras",
    )
    total = descargar(seleccion, forzar=args.forzar)
    print("\ntotal en disco:", total)
    print("manifiesto:", MANIFIESTO)


if __name__ == "__main__":
    main()
