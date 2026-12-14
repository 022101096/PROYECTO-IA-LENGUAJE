"""Canal en vivo (WebSocket) y datos que usa la interfaz."""
from __future__ import annotations

import json
import struct
import threading

import numpy as np
from fastapi import APIRouter, WebSocket, WebSocketDisconnect
from fastapi.concurrency import run_in_threadpool
from pydantic import BaseModel, Field

from src.en_vivo import Motor, Sesion, publica
from src.oraciones import redactar
from src.senas import CRUDO

rutas = APIRouter()
TRAMA = 4 + CRUDO * 2            # uint32 ms + int16 × 10000 (−32768 = no visible)
_motor, _candado = None, threading.Lock()


def motor() -> Motor:
    global _motor
    with _candado:
        if _motor is None:
            _motor = Motor()
        return _motor


def decodificar(b: bytes):
    if len(b) != TRAMA:
        raise ValueError("trama inválida")
    t = struct.unpack_from("<I", b)[0]
    e = np.frombuffer(b, "<i2", offset=4)
    v = e.astype(np.float32) / 10000.0
    v[e == -32768] = np.nan
    return t, v


class Lista(BaseModel):
    ids: list[str] = Field(..., max_length=60)


class Clave(BaseModel):
    id: str = Field(..., max_length=80)


@rutas.get("/api/vocabulario")
def vocabulario():
    m = motor()
    rec = m.senas.metricas
    return {"senas": [{k: s[k] for k in ("id", "es", "en", "tipo")} for s in m.senas.info],
            "mias": m.mias.lista(), "metricas": {k: rec.get(k) for k in ("test_personas_nuevas", "umbral")}}


@rutas.post("/api/redactar")
def api_redactar(d: Lista):
    m = motor()
    por = {s["id"]: s for s in m.senas.info + m.mias.datos}
    senas = [publica(por[i], 1) for i in d.ids if i in por]
    return {"senas": senas, "texto": redactar(senas)}


@rutas.post("/api/olvidar_sena")
def olvidar(d: Clave):
    motor().mias.olvidar(d.id)
    return {"mias": motor().mias.lista()}


def _ordenar(s: Sesion, d: dict) -> list[dict]:
    orden = d.get("orden")
    if orden == "modo":
        s.ensenar = None
        s.cambiar(d.get("modo"))
    elif orden == "borrar":
        return s.borrar_letra()
    elif orden == "terminar":
        return s.terminar_palabra()
    elif orden == "reiniciar":
        s.cambiar(s.modo)
    elif orden == "ensenar":
        es, en = (" ".join(str(d.get(k) or "").split())[:40] for k in ("es", "en"))
        if es or en:
            s.cambiar("palabras")
            s.ensenar = {"es": es or en, "en": en or es, "van": 0, "total": 4}
    elif orden == "cancelar":
        s.ensenar = None
    return []


@rutas.websocket("/ws")
async def canal(ws: WebSocket):
    # Solo la propia página puede abrir el canal.
    origen, host = ws.headers.get("origin"), ws.headers.get("host")
    if origen and origen.split("://")[-1] != host:
        await ws.close(code=1008)
        return
    await ws.accept()
    s = Sesion(await run_in_threadpool(motor))
    await ws.send_json({"tipo": "listo"})
    try:
        while True:
            m = await ws.receive()
            if m["type"] == "websocket.disconnect":
                return
            ev = []
            if m.get("bytes") is not None:
                try:
                    t, v = decodificar(m["bytes"])
                except ValueError:
                    continue
                ev = await run_in_threadpool(s.recibir, t, v)
            elif m.get("text"):
                try:
                    d = json.loads(m["text"])
                except ValueError:
                    continue
                if isinstance(d, dict):
                    ev = await run_in_threadpool(_ordenar, s, d)
            for e in ev:
                await ws.send_json(e)
    except (WebSocketDisconnect, RuntimeError):
        return
