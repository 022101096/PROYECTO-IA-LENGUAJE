"""Reconocimiento de señas completas (palabras ASL) a partir de landmarks.

El modelo se entrena con videos de WLASL (ver ``tools/entrenar_palabras_videos.py``)
usando exactamente los mismos 21 puntos por mano que el navegador extrae con
MediaPipe. Es independiente del fondo, la luz y la cámara, y en inferencia tarda
pocos milisegundos en la GPU.

Entrada: secuencia (T, 126) con [mano izquierda (63), mano derecha (63)].
Cada mano son 21 puntos (x, y, z) normalizados por el tamaño del cuadro.
"""
from __future__ import annotations

import threading
import time
from pathlib import Path

import numpy as np

from . import config

RUTA_MODELO = config.MODELOS / "asl_palabras_videos.pt"

LARGO = 32
DIM_BASE = 126
DIM_ENTRADA = DIM_BASE * 2      # coordenadas + velocidad


def preparar_para_modelo(seq, largo: int = LARGO) -> np.ndarray:
    """Normaliza (muñeca + escala) y añade la velocidad entre cuadros."""
    base = normalizar_secuencia(seq, largo=largo, escalar=True)
    velocidad = np.diff(base, axis=0, prepend=base[:1])
    return np.concatenate([base, velocidad], axis=1).astype(np.float32)


def normalizar_secuencia(seq, largo: int = 30, escalar: bool = False) -> np.ndarray:
    """Se importa desde ``palabras`` para no duplicar la normalización."""
    from .palabras import normalizar_secuencia as _normalizar

    return _normalizar(seq, largo=largo, escalar=escalar)


def _red(num_clases: int, dim_entrada: int = DIM_ENTRADA):
    import torch.nn as nn

    class RedSecuencia(nn.Module):
        def __init__(self, n_clases: int):
            super().__init__()
            # Capacidad moderada: con pocos videos por palabra, una red más
            # grande memoriza y generaliza peor.
            self.conv = nn.Sequential(
                nn.Conv1d(dim_entrada, 128, 5, padding=2),
                nn.BatchNorm1d(128),
                nn.GELU(),
                nn.Dropout(0.3),
                nn.Conv1d(128, 128, 3, padding=1),
                nn.BatchNorm1d(128),
                nn.GELU(),
            )
            self.gru = nn.GRU(
                128, 128, num_layers=1, batch_first=True,
                bidirectional=True, dropout=0.0,
            )
            self.atencion = nn.Sequential(
                nn.Linear(256, 96), nn.Tanh(), nn.Linear(96, 1)
            )
            self.cabeza = nn.Sequential(
                nn.Linear(256 * 3, 320),
                nn.BatchNorm1d(320),
                nn.GELU(),
                nn.Dropout(0.4),
                nn.Linear(320, n_clases),
            )

        def forward(self, x):
            x = x.permute(0, 2, 1)
            x = self.conv(x)
            x = x.permute(0, 2, 1)
            x, _ = self.gru(x)
            pesos = torch_softmax(self.atencion(x), dim=1)
            contexto = (x * pesos).sum(dim=1)
            media = x.mean(dim=1)
            maximo = x.max(dim=1).values
            return self.cabeza(torch_cat([contexto, media, maximo], dim=1))

    return RedSecuencia(num_clases)


# Se resuelven en tiempo de ejecución para no importar torch al cargar el módulo.
def torch_softmax(x, dim=1):
    import torch

    return torch.softmax(x, dim=dim)


def torch_cat(lista, dim=1):
    import torch

    return torch.cat(lista, dim=dim)


def recortar_manos(seq, hueco_max: int = 3, minimo: int = 4) -> np.ndarray:
    """Recorta la racha más larga de cuadros con alguna mano visible.

    El modelo se entrenó con la parte de la seña que tiene manos; en vivo la
    ventana de 45 cuadros suele incluir cuadros de transición sin mano. Recortar
    antes de remuestrear hace que la seña ocupe toda la secuencia del modelo.
    """
    seq = np.asarray(seq, dtype=np.float32)
    if seq.ndim != 2 or seq.shape[1] < DIM_BASE or len(seq) == 0:
        return seq
    presentes = np.any(np.abs(seq.reshape(len(seq), 2, 63)[:, :, :63]) > 1e-6, axis=(1, 2))
    if not presentes.any():
        return seq
    mejor = (0, -1)
    inicio = ultimo = None
    for i, hay in enumerate(presentes):
        if hay:
            if inicio is None:
                inicio = i
            elif i - ultimo - 1 > hueco_max:
                if ultimo - inicio > mejor[1] - mejor[0]:
                    mejor = (inicio, ultimo)
                inicio = i
            ultimo = i
    if inicio is not None and ultimo - inicio > mejor[1] - mejor[0]:
        mejor = (inicio, ultimo)
    ini, fin = mejor
    if fin - ini + 1 < minimo:
        return seq
    return seq[ini:fin + 1]


class ClasificadorPalabrasVideo:
    """Ensemble de modelos entrenados con videos; carga perezosa."""

    def __init__(self, ruta: Path = RUTA_MODELO):
        self.ruta = Path(ruta)
        self.clases: list[str] = []
        self.clases_validas: list[str] = []
        self.indices_validas: list[int] = []
        self.redes = []
        self.dispositivo = None
        self.umbral = 0.55
        self.margen = 0.10
        self.exactitud = None
        self.top5 = None
        self.falsos_positivos = None
        self.largo = LARGO
        self.dim_entrada = DIM_ENTRADA
        self.error = None
        self.cargado = False
        self._lock = None

    def cargar(self):
        if self.cargado:
            return self
        import torch

        if not self.ruta.exists():
            raise FileNotFoundError(
                "Falta models/asl_palabras_videos.pt. "
                "Ejecuta tools/entrenar_palabras_videos.py."
            )
        datos = torch.load(self.ruta, map_location="cpu", weights_only=False)
        self.clases = [str(c) for c in datos["clases"]]
        validas = [str(c) for c in (datos.get("clases_validas") or self.clases)]
        self.clases_validas = [c for c in self.clases if c in set(validas)] or list(self.clases)
        self.indices_validas = [self.clases.index(c) for c in self.clases_validas]
        self.largo = int(datos.get("largo", LARGO))
        self.dim_entrada = int(datos.get("dim_entrada", DIM_ENTRADA))
        self.umbral = float(datos.get("umbral", 0.55))
        self.margen = float(datos.get("margen", 0.10))
        self.exactitud = datos.get("exactitud_oof_valida", datos.get("exactitud_oof"))
        self.top5 = datos.get("top5_oof_valida", datos.get("top5_oof"))
        self.falsos_positivos = datos.get("falsos_positivos_desconocidas")
        estados = datos.get("estados") or [datos["estado"]]
        self.dispositivo = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.redes = []
        for estado in estados:
            red = _red(len(self.clases), self.dim_entrada)
            red.load_state_dict(estado)
            red.to(self.dispositivo).eval()
            self.redes.append(red)
        self._lock = threading.Lock()
        self.cargado = True
        return self

    def _variantes(self, seq: np.ndarray):
        """Tres ventanas solapadas del 88 %, igual que en la evaluación del entrenamiento."""
        seq = np.asarray(seq, dtype=np.float32)
        n = len(seq)
        largo = max(8, int(round(n * 0.88)))
        if largo >= n:
            return np.stack([preparar_para_modelo(seq, self.largo)])
        salida = []
        for k in range(3):
            desplazamiento = int(round((n - largo) * k / 2))
            salida.append(preparar_para_modelo(seq[desplazamiento:desplazamiento + largo], self.largo))
        return np.stack(salida)

    def predecir(self, seq, top: int = 5, solo_validas: bool = True):
        """Devuelve (probabilidades de todas las clases, índices ordenados).

        Por defecto los índices solo incluyen palabras del vocabulario de la
        aplicación: las 18 clases ajenas se usan como negativas y nunca se
        devuelven al usuario.
        """
        self.cargar()
        import torch

        seq = recortar_manos(seq)
        x = torch.from_numpy(self._variantes(seq)).to(self.dispositivo)
        with self._lock, torch.no_grad():
            probabilidades = []
            for red in self.redes:
                logits = red(x).float()
                probabilidades.append(torch.softmax(logits, dim=1).mean(dim=0).cpu().numpy())
        p = np.mean(probabilidades, axis=0)
        if solo_validas and self.indices_validas:
            indices = np.asarray(self.indices_validas)
            orden = indices[np.argsort(-p[indices])[:top]]
        else:
            orden = np.argsort(-p)[:top]
        return p, orden

    def evaluar_confianza(self, p: np.ndarray):
        """Aplica el umbral y el margen calibrados con la validación cruzada.

        La mejor palabra válida debe superar el umbral y además destacar frente a
        cualquier otra clase, incluidas las palabras ajenas usadas como negativas.
        """
        if self.indices_validas:
            indices = np.asarray(self.indices_validas)
            mejor_local = int(np.argmax(p[indices]))
            mejor_indice = int(indices[mejor_local])
            maxp = float(p[mejor_indice])
            resto_validas = np.delete(p[indices], mejor_local)
            segunda = float(resto_validas.max()) if len(resto_validas) else 0.0
            mascara_otras = np.ones(len(p), dtype=bool)
            mascara_otras[indices] = False
            otras = float(p[mascara_otras].max()) if mascara_otras.any() else 0.0
            competidor = max(segunda, otras)
        else:
            orden = np.argsort(-p)
            maxp = float(p[orden[0]])
            competidor = float(p[orden[1]]) if len(orden) > 1 else 0.0
        margen = maxp - competidor
        aceptada = maxp >= self.umbral and margen >= self.margen
        return aceptada, maxp, margen


class PredictorPalabrasVideo:
    """Atajo con carga única por proceso."""

    _instancia = None
    _lock = threading.Lock()

    @classmethod
    def obtener(cls):
        with cls._lock:
            if cls._instancia is None:
                cls._instancia = ClasificadorPalabrasVideo().cargar()
            return cls._instancia

    @classmethod
    def disponible(cls) -> bool:
        return RUTA_MODELO.exists()


def predecir_palabra_video(seq, top: int = 5):
    inicio = time.perf_counter()
    modelo = PredictorPalabrasVideo.obtener()
    p, orden = modelo.predecir(seq, top=top)
    aceptada, maxp, margen = modelo.evaluar_confianza(p)
    return {
        "top": [
            {
                "etiqueta": modelo.clases[int(i)],
                "prob": round(float(p[int(i)]), 4),
            }
            for i in orden
        ],
        "aceptada": bool(aceptada),
        "confianza": round(maxp, 4),
        "margen": round(margen, 4),
        "umbral": modelo.umbral,
        "ms": round((time.perf_counter() - inicio) * 1000, 1),
        "modelo": "videos",
        "exactitud": modelo.exactitud,
    }
