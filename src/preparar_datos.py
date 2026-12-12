"""Fase 3 de CRISP-DM: preparación de los datos.

1. División en entrenamiento / validación / prueba por BLOQUES CONTIGUOS de cada clase
   (las imágenes consecutivas son casi idénticas: una división al azar filtraría información).
2. Para cada imagen: quitar el marco azul, recortar la mano con MediaPipe y guardar a 256x256.
3. Guardar un manifiesto CSV con la ruta, la clase, el conjunto y si se detectó la mano.

Uso por consola:  python -m src.preparar_datos            (con MediaPipe)
                  python -m src.preparar_datos --sin-mano (solo quita el marco y redimensiona)
                  python -m src.preparar_datos --limite 50 (prueba rápida con 50 imágenes por clase)
"""
import argparse
import os
import re
import time
from multiprocessing import Pool
from pathlib import Path

import pandas as pd
from PIL import Image

from . import config

_RECORTADOR = None


def numero(p):
    m = re.search(r"(\d+)$", Path(p).stem)
    return int(m.group(1)) if m else -1


def dividir_por_bloques(n, prop_train=config.PROP_TRAIN, prop_val=config.PROP_VAL, hueco=config.HUECO):
    """Índices (ordenados por número de archivo) de cada conjunto para una clase con n imágenes.
    train = primer 70 %; luego un hueco; val = siguiente 15 %; hueco; test = el resto."""
    n_train = int(n * prop_train); n_val = int(n * prop_val)
    train = list(range(0, n_train))
    val = list(range(n_train + hueco, n_train + n_val))
    test = list(range(n_train + n_val + hueco, n))
    return train, val, test


def construir_plan(train_dir=config.TRAIN_RAW, limite=None):
    """Lista de tareas (origen, destino, clase, conjunto) sin procesar nada todavía."""
    filas = []
    for clase in config.CLASES:
        archivos = sorted((Path(train_dir) / clase).glob("*.jpg"), key=numero)
        if not archivos:
            raise FileNotFoundError(f"No hay imágenes para la clase {clase} en {train_dir}")
        tr, va, te = dividir_por_bloques(len(archivos))
        for conjunto, idx in (("train", tr), ("val", va), ("test", te)):
            if limite:
                idx = idx[:: max(1, len(idx) // limite)][:limite]
            for i in idx:
                origen = archivos[i]
                destino = config.DATA_PROC / conjunto / clase / origen.name
                filas.append({"origen": str(origen), "ruta": str(destino.relative_to(config.DATA_PROC)),
                              "clase": clase, "etiqueta": config.IDX[clase], "conjunto": conjunto,
                              "numero": numero(origen)})
    return pd.DataFrame(filas)


def _init_worker(usar_mano):
    global _RECORTADOR
    if usar_mano:
        from .mano import RecortadorMano
        _RECORTADOR = RecortadorMano(modo="imagen", confianza=0.3)


def _procesar(tarea):
    from .mano import preparar_imagen
    origen, ruta = tarea
    destino = config.DATA_PROC / ruta
    destino.parent.mkdir(parents=True, exist_ok=True)
    img, detectada = preparar_imagen(Image.open(origen), _RECORTADOR, quitar_marco=True)
    img.save(destino, quality=95)
    return detectada


def preparar(usar_mano=True, limite=None, procesos=None):
    config.asegurar_carpetas()
    plan = construir_plan(limite=limite)
    if usar_mano:
        from .mano import descargar_modelo_mano
        descargar_modelo_mano()  # una sola descarga antes de lanzar los procesos
    procesos = procesos or max(1, (os.cpu_count() or 2) - 1)
    print(f"Imágenes a preparar: {len(plan):,} | procesos: {procesos} | MediaPipe: {usar_mano}")
    t0 = time.time(); resultados = []
    tareas = list(zip(plan.origen, plan.ruta))
    with Pool(procesos, initializer=_init_worker, initargs=(usar_mano,)) as pool:
        for i, r in enumerate(pool.imap(_procesar, tareas, chunksize=64), 1):
            resultados.append(r)
            if i % 5000 == 0 or i == len(tareas):
                print(f"  {i:,}/{len(tareas):,} imágenes ({time.time()-t0:.0f} s)", flush=True)
    plan["mano_detectada"] = resultados
    plan["preprocesamiento"] = "MediaPipe" if usar_mano else "sin MediaPipe"
    plan.drop(columns=["origen"]).to_csv(config.DATA_PROC / "manifiesto.csv", index=False)
    print(f"Listo en {time.time()-t0:.0f} s. Manifiesto: {config.DATA_PROC / 'manifiesto.csv'}")
    return plan


def cargar_manifiesto():
    ruta = config.DATA_PROC / "manifiesto.csv"
    if not ruta.exists():
        raise FileNotFoundError("Primero ejecuta la preparación de datos (notebook 02 o python -m src.preparar_datos)")
    return pd.read_csv(ruta)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--sin-mano", action="store_true", help="no usar MediaPipe (solo quitar el marco)")
    ap.add_argument("--limite", type=int, default=None, help="máximo de imágenes por clase y conjunto")
    ap.add_argument("--procesos", type=int, default=None)
    a = ap.parse_args()
    preparar(usar_mano=not a.sin_mano, limite=a.limite, procesos=a.procesos)
