"""Descarga parcial de ASL Citizen (Microsoft Research) desde la fuente oficial.

El zip pesa 46 GB; con peticiones HTTP por rangos se lee solo su índice y se
bajan únicamente los videos de las señas del vocabulario.
Licencia: investigación no comercial y sin redistribución. ``data/`` no va al repo.

    python tools/descargar_asl_citizen.py --indice
    python tools/descargar_asl_citizen.py --vocabulario src/vocabulario.json
"""
from __future__ import annotations

import argparse
import csv
import io
import json
import struct
import threading
import time
import urllib.request
import zipfile
import zlib
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

URL = ("https://download.microsoft.com/download/b/8/8/"
       "b88c0bae-e6c1-43e1-8726-98cf5af36ca4/ASL_Citizen.zip")
RAIZ = Path(__file__).resolve().parent.parent
DESTINO = RAIZ / "data" / "asl_citizen"


def rango(ini: int, fin: int, intentos: int = 6) -> bytes:
    for k in range(intentos):
        try:
            req = urllib.request.Request(URL, headers={"Range": f"bytes={ini}-{fin}"})
            with urllib.request.urlopen(req, timeout=90) as r:
                if r.status != 206:
                    raise OSError(f"el servidor respondió {r.status}, no 206")
                datos = r.read()
            if len(datos) == fin - ini + 1:
                return datos
        except Exception:
            if k == intentos - 1:
                raise
        time.sleep(1.5 * (k + 1))
    raise OSError("descarga incompleta")


class Remoto(io.RawIOBase):
    """Archivo remoto con lectura por bloques, suficiente para ``zipfile``."""

    BLOQUE = 4 << 20

    def __init__(self):
        with urllib.request.urlopen(urllib.request.Request(URL, method="HEAD"), timeout=60) as r:
            self.tam = int(r.headers["Content-Length"])
        self.pos, self.cache = 0, {}

    def seekable(self): return True
    def readable(self): return True
    def tell(self): return self.pos

    def seek(self, d, desde=0):
        self.pos = d if desde == 0 else (self.pos + d if desde == 1 else self.tam + d)
        return self.pos

    def read(self, n=-1):
        fin = self.tam if n is None or n < 0 else min(self.tam, self.pos + n)
        out = bytearray()
        while self.pos < fin:
            b = self.pos // self.BLOQUE
            if b not in self.cache:
                self.cache[b] = rango(b * self.BLOQUE, min(self.tam, (b + 1) * self.BLOQUE) - 1)
            d = self.cache[b]
            o = self.pos - b * self.BLOQUE
            trozo = d[o:o + fin - self.pos]
            out += trozo
            self.pos += len(trozo)
        return bytes(out)


def crear_indice():
    DESTINO.mkdir(parents=True, exist_ok=True)
    z = zipfile.ZipFile(Remoto())
    info = {i.filename: [i.header_offset, i.compress_size, i.compress_type, i.file_size, i.CRC]
            for i in z.infolist() if not i.is_dir()}
    for n in info:
        if not n.lower().endswith(".mp4") and info[n][3] < 60e6:
            print(n, info[n][3])
            (DESTINO / Path(n).name).write_bytes(z.read(n))
    (DESTINO / "indice.json").write_text(json.dumps(info))
    print("archivos:", len(info))


def bajar(entrada, salida: Path):
    off, comp, metodo, tam, crc = entrada
    if salida.exists() and salida.stat().st_size == tam:
        return 0
    # La cabecera local tiene nombre y extra de longitud variable: se pide holgura.
    d = rango(off, off + 30 + comp + 1024)
    n, e = struct.unpack("<HH", d[26:30])
    cuerpo = d[30 + n + e:30 + n + e + comp]
    datos = zlib.decompress(cuerpo, -15) if metodo == 8 else cuerpo
    if len(datos) != tam or zlib.crc32(datos) != crc:
        raise OSError("contenido dañado")
    tmp = salida.with_suffix(".part")
    tmp.write_bytes(datos)
    tmp.replace(salida)
    return comp


def glosas():
    """[(archivo, participante, glosa, partición)] de los CSV oficiales."""
    filas = []
    for parte in ("train", "val", "test"):
        with open(DESTINO / f"{parte}.csv", encoding="utf-8-sig") as f:
            for r in csv.DictReader(f):
                r = {k.strip().lower(): v for k, v in r.items()}
                filas.append((r["video file"], r["participant id"], r["gloss"].strip().upper(), parte))
    return filas


def seleccionar(vocab):
    """Todos los videos del vocabulario y unos pocos de cada seña ajena."""
    quiero = {g for s in vocab["senas"] for g in s["citizen"]}
    ajenas, tope, cuenta, salida = set(vocab["negativas_citizen"]), vocab["max_por_negativa"], {}, []
    filas = sorted(glosas(), key=lambda f: zlib.crc32(f[0].encode()))  # reparte personas
    for archivo, _, g, _ in filas:
        if g in ajenas:
            cuenta[g] = cuenta.get(g, 0) + 1
            if cuenta[g] > tope:
                continue
        elif g not in quiero:
            continue
        salida.append(archivo)
    return salida


def principal():
    ap = argparse.ArgumentParser()
    ap.add_argument("--indice", action="store_true")
    ap.add_argument("--vocabulario", default=str(RAIZ / "src" / "vocabulario.json"))
    ap.add_argument("--hilos", type=int, default=16)
    a = ap.parse_args()
    if a.indice:
        return crear_indice()
    indice = {Path(k).name: v for k, v in json.loads((DESTINO / "indice.json").read_text()).items()}
    vocab = json.loads(Path(a.vocabulario).read_text(encoding="utf-8"))
    lista = [n for n in seleccionar(vocab) if n in indice]
    (DESTINO / "videos").mkdir(exist_ok=True)
    print(len(lista), "videos,",
          round(sum(indice[n][1] for n in lista) / 1e9, 2), "GB", flush=True)
    t0, total, malos = time.time(), 0, 0
    with ThreadPoolExecutor(a.hilos) as ex:
        fut = {ex.submit(bajar, indice[n], DESTINO / "videos" / n): n for n in lista}
        for i, f in enumerate(as_completed(fut), 1):
            try:
                total += f.result()
            except Exception as exc:
                malos += 1
                print("fallo", fut[f], exc, flush=True)
            if i % 500 == 0:
                print(f"{i}/{len(lista)} {total/1e9:.2f} GB {total/1e6/(time.time()-t0):.1f} MB/s", flush=True)
    print("FIN fallos:", malos, flush=True)


if __name__ == "__main__":
    principal()
