"""Reconocimiento de señas ASL completas (forma, posición y movimiento).

Cada cuadro crudo son 140 valores: dos manos (21 puntos x,y,z) y 7 referencias
del cuerpo (nariz, boca, hombros, codos, cadera), con x y z ya multiplicados por
la relación de aspecto. NaN = no visible. El cuerpo permite distinguir señas con
la misma forma de mano en distinto lugar (madre en la barbilla, padre en la frente).
"""
from __future__ import annotations

import json
import threading
from pathlib import Path

import numpy as np

from . import config

RUTA = config.MODELOS / "senas_v3.pt"
RUTA_VOCABULARIO = Path(__file__).resolve().parent / "vocabulario.json"
CRUDO = 140
LARGO = 32
POR_MANO = 63 + 12 + 1          # forma + lugar respecto al cuerpo + presencia
DIM = POR_MANO * 2 + 4          # + codos
FPS = 15.0


def ordenar_manos(x: np.ndarray) -> np.ndarray:
    """Asigna cada mano al lado del cuerpo que le toca y mantiene continuidad.

    La etiqueta izquierda/derecha de MediaPipe salta entre cuadros; se usa la
    distancia a la posición anterior y, si no hay, al codo más cercano.
    """
    x = np.array(x, dtype=np.float32, copy=True)
    previa = [None, None]
    hueco = [99, 99]
    for t in range(len(x)):
        manos = [x[t, :63].copy(), x[t, 63:126].copy()]
        manos = [m for m in manos if np.isfinite(m[0])]
        cuerpo = x[t, 126:].reshape(7, 2)
        # Dos detecciones casi idénticas son la misma mano.
        if len(manos) == 2:
            a, b = manos[0].reshape(21, 3)[:, :2], manos[1].reshape(21, 3)[:, :2]
            tam = np.linalg.norm(a[9] - a[0]) + 1e-4
            if np.linalg.norm(a - b, axis=1).mean() < 0.35 * tam:
                manos = manos[:1]
        costo = np.zeros((len(manos), 2))
        for i, m in enumerate(manos):
            for lado in (0, 1):
                if previa[lado] is not None and hueco[lado] < 6:
                    costo[i, lado] = np.linalg.norm(m[:2] - previa[lado])
                elif np.isfinite(cuerpo[4 + lado]).all():
                    costo[i, lado] = np.linalg.norm(m[:2] - cuerpo[4 + lado]) + 0.05
                else:
                    costo[i, lado] = 0.3 if i == lado else 0.35
        x[t, :126] = np.nan
        destino = []
        if len(manos) == 1:
            destino = [int(np.argmin(costo[0]))]
        elif len(manos) == 2:
            destino = [0, 1] if costo[0, 0] + costo[1, 1] <= costo[0, 1] + costo[1, 0] else [1, 0]
        hueco = [h + 1 for h in hueco]
        for m, lado in zip(manos, destino):
            x[t, lado * 63:lado * 63 + 63] = m
            previa[lado], hueco[lado] = m[:2], 0
    return x


def rellenar(x: np.ndarray, maximo: int = 4) -> np.ndarray:
    """Interpola pérdidas cortas de la mano (movimiento borroso)."""
    x = x.copy()
    for a, b, tope in ((0, 63, maximo), (63, 126, maximo), (126, 140, 10 ** 6)):
        ok = np.flatnonzero(np.isfinite(x[:, a]))
        if not len(ok):
            continue
        for i, j in zip(ok[:-1], ok[1:]):
            if 1 < j - i <= tope + 1:
                w = np.linspace(0, 1, j - i + 1)[1:-1, None]
                x[i + 1:j, a:b] = x[i, a:b] * (1 - w) + x[j, a:b] * w
        if a == 126:
            x[:ok[0], a:b], x[ok[-1] + 1:, a:b] = x[ok[0], a:b], x[ok[-1], a:b]
    return x


def a_rasgos(x: np.ndarray) -> np.ndarray:
    """(T,140) ordenado y relleno -> (T,DIM). Invariante a distancia y encuadre."""
    T = len(x)
    cuerpo = x[:, 126:].reshape(T, 7, 2)
    if np.isfinite(cuerpo).all():
        hombros = np.median((cuerpo[:, 2] + cuerpo[:, 3]) / 2, axis=0)
        ancho = float(np.median(np.linalg.norm(cuerpo[:, 2] - cuerpo[:, 3], axis=1)))
        nariz = np.median(cuerpo[:, 0], axis=0)
        # De perfil los hombros se juntan: la altura del cuello sirve de respaldo.
        ancho = max(ancho, 0.9 * float(np.linalg.norm(nariz - hombros)), 1e-3)
    else:
        hombros, ancho, nariz = np.array([0.5, 0.8]), 0.5, np.array([0.5, 0.4])
        cuerpo = np.tile(np.array([nariz, nariz, hombros, hombros, hombros, hombros, hombros]), (T, 1, 1))
    sal = np.zeros((T, DIM), np.float32)
    for lado in (0, 1):
        m = x[:, lado * 63:lado * 63 + 63].reshape(T, 21, 3)
        hay = np.isfinite(m[:, 0, 0])
        o = lado * POR_MANO
        if not hay.any():
            continue
        m = m[hay]
        # El tamaño 3D real de la palma casi no varía: la mediana evita que una
        # mano de frente a la cámara "explote" al dividir.
        palma = np.linalg.norm(m[:, 9] - m[:, 0], axis=1)
        esc = np.maximum(palma, 0.6 * np.median(palma)) + 1e-4
        forma = (m - m[:, :1]) / esc[:, None, None]
        muneca, indice, medio, pulgar = m[:, 0, :2], m[:, 8, :2], m[:, 12, :2], m[:, 4, :2]
        lugar = np.concatenate([
            (muneca - hombros) / ancho, (indice - hombros) / ancho, (medio - hombros) / ancho,
            (pulgar - hombros) / ancho, (indice - cuerpo[hay, 0]) / ancho, (muneca - cuerpo[hay, 1]) / ancho], 1)
        sal[hay, o:o + 63] = forma.reshape(len(m), 63)
        sal[hay, o + 63:o + 75] = lugar
        sal[hay, o + 75] = 1
    sal[:, -4:-2] = (cuerpo[:, 4] - hombros) / ancho
    sal[:, -2:] = (cuerpo[:, 5] - hombros) / ancho
    return np.clip(sal, -5, 5)


def remuestrear(r: np.ndarray, largo: int = LARGO) -> np.ndarray:
    """Cambia la duración a ``largo`` cuadros; la presencia se mantiene 0/1."""
    if len(r) == largo:
        return r
    pos = np.linspace(0, len(r) - 1, largo)
    a = np.floor(pos).astype(int)
    b = np.minimum(a + 1, len(r) - 1)
    w = (pos - a)[:, None].astype(np.float32)
    s = r[a] * (1 - w) + r[b] * w
    cerca = r[np.round(pos).astype(int)]
    for lado in (0, 1):
        o = lado * POR_MANO
        mixto = r[a, o + 75] != r[b, o + 75]
        s[mixto, o:o + POR_MANO] = cerca[mixto, o:o + POR_MANO]
    return s


def alta(x: np.ndarray) -> np.ndarray:
    """Cuadros con alguna mano levantada (no en reposo sobre la mesa o las piernas)."""
    T = len(x)
    cuerpo = x[:, 126:].reshape(T, 7, 2)
    sal = np.zeros(T, bool)
    for lado in (0, 1):
        m = x[:, lado * 63:lado * 63 + 63].reshape(T, 21, 3)
        hay = np.isfinite(m[:, 0, 0])
        if np.isfinite(cuerpo).all():
            h = (cuerpo[:, 2] + cuerpo[:, 3]) / 2
            ancho = np.maximum(np.linalg.norm(cuerpo[:, 2] - cuerpo[:, 3], axis=1), 1e-3)
            with np.errstate(invalid="ignore"):
                hay &= np.nanmin(np.where(hay[:, None], m[:, :, 1], 9), axis=1) < h[:, 1] + 1.15 * ancho
        sal |= hay
    return sal


def tramo(x: np.ndarray, hueco: int = 5):
    """(inicio, fin) del tramo más largo con manos levantadas, o None."""
    mejor, ini, ult = None, None, None
    for i, h in enumerate(alta(x)):
        if not h:
            continue
        if ini is None or i - ult > hueco:
            ini = i
        ult = i
        if mejor is None or ult - ini > mejor[1] - mejor[0]:
            mejor = (ini, ult)
    return None if mejor is None else (mejor[0], mejor[1] + 1)


def crear_red(clases: int, dim: int = 224, capas: int = 4, caida: float = 0.25):
    import torch
    from torch import nn

    class Bloque(nn.Module):
        """Convolución temporal + atención: movimiento local y orden global."""

        def __init__(self):
            super().__init__()
            self.n1, self.n2, self.n3 = nn.LayerNorm(dim), nn.LayerNorm(dim), nn.LayerNorm(dim)
            self.c = nn.Sequential(nn.Conv1d(dim, dim * 2, 1), nn.GLU(1), nn.Conv1d(dim, dim, 7, padding=3, groups=dim),
                                   nn.BatchNorm1d(dim), nn.SiLU(), nn.Conv1d(dim, dim, 1), nn.Dropout(caida))
            self.a = nn.MultiheadAttention(dim, 4, dropout=caida, batch_first=True)
            self.f = nn.Sequential(nn.Linear(dim, dim * 2), nn.SiLU(), nn.Dropout(caida), nn.Linear(dim * 2, dim), nn.Dropout(caida))

        def forward(self, x):
            x = x + self.c(self.n1(x).transpose(1, 2)).transpose(1, 2)
            q = self.n2(x)
            x = x + self.a(q, q, q, need_weights=False)[0]
            return x + self.f(self.n3(x))

    class Red(nn.Module):
        def __init__(self):
            super().__init__()
            self.entrada = nn.Sequential(nn.Linear(DIM * 3, dim), nn.LayerNorm(dim), nn.SiLU(), nn.Dropout(caida))
            self.pos = nn.Parameter(torch.randn(1, LARGO, dim) * 0.02)
            self.b = nn.ModuleList(Bloque() for _ in range(capas))
            self.fin = nn.Sequential(nn.Linear(dim * 2, 384), nn.LayerNorm(384), nn.SiLU())
            self.caida = nn.Dropout(0.45)
            self.sal = nn.Linear(384, clases)

        def rasgo(self, x):
            v1 = torch.diff(x, dim=1, prepend=x[:, :1])
            v2 = torch.zeros_like(x)
            v2[:, 2:] = x[:, 2:] - x[:, :-2]
            h = self.entrada(torch.cat([x, v1 * 3, v2 * 2], -1)) + self.pos
            for b in self.b:
                h = b(h)
            return self.fin(torch.cat([h.mean(1), h.max(1).values], -1))

        def forward(self, x):
            return self.sal(self.caida(self.rasgo(x)))

    return Red()


def vocabulario():
    return json.loads(RUTA_VOCABULARIO.read_text(encoding="utf-8"))["senas"]


class ClasificadorSenas:
    """Ensemble entrenado; la última clase es «ninguna» (seña ajena o transición)."""

    def __init__(self, ruta: Path = RUTA):
        import torch

        d = torch.load(ruta, map_location="cpu", weights_only=False)
        self.ids = d["ids"]
        por_id = {s["id"]: s for s in vocabulario()}
        self.info = [por_id[i] for i in self.ids]
        self.umbral = float(d["umbral"])
        self.metricas = d.get("metricas", {})
        self.disp = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.redes = []
        for e in d["estados"]:
            r = crear_red(len(self.ids) + 1)
            r.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in e.items()})
            self.redes.append(r.to(self.disp).eval())
        self._candado = threading.Lock()

    def probabilidades(self, ventanas) -> np.ndarray:
        """Lista de (T,DIM) -> (N, clases+1), promediando el ensemble."""
        import torch

        x = torch.from_numpy(np.stack([remuestrear(v) for v in ventanas])).to(self.disp)
        with self._candado, torch.no_grad():
            p = sum(r(x).softmax(1) for r in self.redes) / len(self.redes)
        return p.cpu().numpy()
