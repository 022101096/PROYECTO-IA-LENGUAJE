"""Clasificador de letras ASL a partir de los 21 puntos de la mano.

A diferencia del Vision Transformer, este modelo no ve píxeles: usa las mismas
coordenadas que el navegador extrae con MediaPipe en vivo. Eso lo hace estable
ante fondos, luz, distancia y tipo de cámara, y la inferencia tarda milisegundos.

El modelo se entrena con landmarks extraídos de imágenes del dataset usando el
mismo extractor del navegador (ver tools/extraer_letras_landmarks.py).
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np

from . import config

RUTA_MODELO = config.MODELOS / "letras_manos.pt"

DIM_BASE = 63          # 21 puntos x (x, y, z)
DIM_ENTRADA = 88       # base + 25 características geométricas


def _angulo(a, b, c) -> float:
    """Coseno del ángulo en ``b`` formado por los puntos a-b-c (2D y 3D)."""
    v1 = a - b
    v2 = c - b
    n1 = float(np.linalg.norm(v1))
    n2 = float(np.linalg.norm(v2))
    if n1 < 1e-6 or n2 < 1e-6:
        return 0.0
    return float(np.dot(v1, v2) / (n1 * n2))


def _extras(pts: np.ndarray) -> np.ndarray:
    """Características geométricas invariantes a escala y traslación.

    Refuerzan formas que se confunden fácilmente (M/N/S, puños, abiertas):
    distancias entre la punta del pulgar y las demás puntas, separación entre
    dedos, ángulos de flexión de cada dedo y orientación de la palma.
    """
    f = []
    for tip in (8, 12, 16, 20):
        f.append(np.linalg.norm(pts[4] - pts[tip]))
    for a, b in ((4, 8), (8, 12), (12, 16), (16, 20)):
        f.append(np.linalg.norm(pts[a] - pts[b]))
    for tip in (8, 12, 16, 20):
        f.append(np.linalg.norm(pts[0] - pts[tip]))
    dedos = [(1, 2, 3, 4), (5, 6, 7, 8), (9, 10, 11, 12), (13, 14, 15, 16), (17, 18, 19, 20)]
    for a, b, c, d in dedos:
        f.append(_angulo(pts[a], pts[b], pts[c]))
        f.append(_angulo(pts[b], pts[c], pts[d]))
    normal = np.cross(pts[5] - pts[0], pts[17] - pts[0])
    norma = float(np.linalg.norm(normal))
    if norma > 1e-6:
        normal = normal / norma
    f.extend(normal.tolist())
    return np.asarray(f, dtype=np.float32)


def normalizar_mano(puntos) -> np.ndarray:
    """Centra en la muñeca, escala por la distancia muñeca→nudillo medio y añade
    características geométricas."""
    pts = np.asarray(puntos, dtype=np.float32).reshape(21, 3)
    if not np.any(pts):
        return np.zeros(DIM_ENTRADA, dtype=np.float32)
    pts = pts - pts[0]
    escala = float(np.linalg.norm(pts[9, :2]))
    if escala < 1e-4:
        escala = float(np.max(np.abs(pts)))
    if escala < 1e-4:
        return np.zeros(DIM_ENTRADA, dtype=np.float32)
    pts = np.clip(pts / escala, -4.0, 4.0)
    return np.concatenate([pts.reshape(-1), _extras(pts)]).astype(np.float32)


def mano_principal(manos):
    """Devuelve los 21 puntos crudos de la mano más grande, o ``None``."""
    candidatas = []
    for mano in manos or []:
        pts = np.asarray(mano, dtype=np.float32).reshape(21, 3)
        if not np.any(pts):
            continue
        xs, ys = pts[:, 0], pts[:, 1]
        area = float((xs.max() - xs.min()) * (ys.max() - ys.min()))
        candidatas.append((area, pts))
    if not candidatas:
        return None
    candidatas.sort(key=lambda x: x[0], reverse=True)
    return candidatas[0][1]


def _variantes(pts: np.ndarray):
    """Pequeñas rotaciones y escalas para augmentación en inferencia (TTA)."""
    salida = [pts]
    for angulo in (7.0, -7.0):
        t = np.deg2rad(angulo)
        c, s = np.cos(t), np.sin(t)
        v = pts.copy()
        x, y = v[:, 0].copy(), v[:, 1].copy()
        v[:, 0] = c * x - s * y
        v[:, 1] = s * x + c * y
        salida.append(v)
    for escala in (1.06, 0.94):
        v = pts.copy()
        v[:, 0] *= escala
        v[:, 1] *= escala
        salida.append(v)
    return salida


def elegir_mano(manos) -> np.ndarray:
    """De una o dos manos, devuelve la de mayor tamaño (la más cercana a la cámara)."""
    pts = mano_principal(manos)
    if pts is None:
        return np.zeros(DIM_ENTRADA, dtype=np.float32)
    return normalizar_mano(pts)


def _red(num_clases: int, dim_entrada: int = DIM_ENTRADA):
    import torch.nn as nn

    return nn.Sequential(
        nn.Linear(dim_entrada, 256),
        nn.BatchNorm1d(256),
        nn.GELU(),
        nn.Dropout(0.3),
        nn.Linear(256, 256),
        nn.BatchNorm1d(256),
        nn.GELU(),
        nn.Dropout(0.3),
        nn.Linear(256, 128),
        nn.BatchNorm1d(128),
        nn.GELU(),
        nn.Dropout(0.2),
        nn.Linear(128, num_clases),
    )


class ClasificadorLetrasManos:
    """Carga perezosa y predicción del clasificador de landmarks."""

    def __init__(self, ruta: Path = RUTA_MODELO):
        self.ruta = Path(ruta)
        self.clases: list[str] = []
        self.red = None
        self.redes = []
        self.dispositivo = None
        self.espejo_tta = False
        self.exactitud = None
        self.exactitud_top3 = None
        self.error = None
        self.cargado = False
        self._lock = None

    def cargar(self):
        if self.cargado:
            return self
        import threading

        import torch

        if not self.ruta.exists():
            raise FileNotFoundError(
                "Falta models/letras_manos.pt. "
                "Ejecuta tools/entrenar_letras_manos.py después de extraer los landmarks."
            )
        datos = torch.load(self.ruta, map_location="cpu", weights_only=False)
        self.clases = [str(c) for c in datos["clases"]]
        self.dim_entrada = int(datos.get("dim_entrada", DIM_ENTRADA))
        self.dispositivo = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        estados = datos.get("estados") or [datos["estado"]]
        self.redes = []
        for estado in estados:
            red = _red(len(self.clases), self.dim_entrada)
            red.load_state_dict(estado)
            red.to(self.dispositivo).eval()
            self.redes.append(red)
        self.red = self.redes[0]          # compatibilidad con código anterior
        self.espejo_tta = bool(datos.get("espejo_tta"))
        self.exactitud = datos.get("exactitud")
        self.exactitud_top3 = datos.get("exactitud_top3")
        self._lock = threading.Lock()
        self.cargado = True
        return self

    def predecir(self, manos, top: int = 5):
        """manos: lista de manos, cada una 21 puntos (x,y,z). Aplica TTA ligera."""
        self.cargar()
        import torch

        pts = mano_principal(manos)
        if pts is None:
            vector = np.zeros(self.dim_entrada, dtype=np.float32)
            variantes = [vector]
        else:
            crudas = _variantes(pts)
            if self.espejo_tta:            # entrenado con ambas manos
                crudas += [v * np.array([-1, 1, 1], np.float32) for v in crudas]
            variantes = [normalizar_mano(v) for v in crudas]
            vector = variantes[0]
        x = torch.from_numpy(np.stack(variantes).astype(np.float32)).to(self.dispositivo)
        with self._lock, torch.no_grad():
            salidas = []
            for red in self.redes:
                logits = red(x).float().cpu().numpy()
                logits = logits - logits.max(axis=1, keepdims=True)
                e = np.exp(logits)
                p_variantes = e / e.sum(axis=1, keepdims=True)
                salidas.append(p_variantes.mean(axis=0))
        p = np.mean(salidas, axis=0)          # ensemble + TTA
        orden = np.argsort(-p)[:top]
        return p, orden, vector


def predecir_manos(manos, top: int = 5):
    """Atajo: carga el modelo una sola vez por proceso."""
    global _INSTANCIA
    if _INSTANCIA is None:
        _INSTANCIA = ClasificadorLetrasManos()
    inicio = time.perf_counter()
    p, orden, _ = _INSTANCIA.predecir(manos, top=top)
    return {
        "ok": True,
        "top": [
            {"letra": _INSTANCIA.clases[int(i)], "prob": round(float(p[int(i)]), 4)}
            for i in orden
        ],
        "ms": round((time.perf_counter() - inicio) * 1000, 1),
        "modelo": True,
        "exactitud": _INSTANCIA.exactitud,
    }


_INSTANCIA = None
