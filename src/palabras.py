"""Reconocimiento de palabras ASL a partir de secuencias de landmarks de las manos.

Dos motores que se combinan:

1. ``modelo``: red 1D-CNN + BiLSTM + atención entrenada con 77 clases
   (26 letras + 51 palabras frecuentes). Se carga desde ``models/asl_palabras``.
2. ``plantillas``: ejemplos grabados por el propio usuario desde el navegador.
   Se comparan con DTW, por lo que basta con 3-5 repeticiones por palabra para
   que el sistema reconozca el vocabulario personal (verbos, cosas diarias).

Las coordenadas llegan desde el navegador como 21 puntos (x, y, z) por mano,
en orden [mano izquierda, mano derecha]; una mano ausente se envía como ceros.
"""
from __future__ import annotations

import json
import os
import shutil
import threading
import time
from pathlib import Path

import numpy as np

from . import config

RUTA_MODELO = config.MODELOS / "asl_palabras"
RUTA_PLANTILLAS = Path(
    os.environ.get("ASL_VOCABULARIO", config.MODELOS / "senas_usuario.json")
)

# Traducción de las 51 palabras del modelo preentrenado (las letras se dejan igual).
PALABRAS_ES = {
    "afternoon": "tarde",
    "angry": "enojado",
    "bad": "mal",
    "book": "libro",
    "come": "venir",
    "drink": "beber",
    "eat": "comer",
    "evening": "noche",
    "family": "familia",
    "feel": "sentir",
    "food": "comida",
    "friend": "amigo",
    "go": "ir",
    "good": "bien",
    "goodbye": "adiós",
    "happy": "feliz",
    "have": "tener",
    "hear": "oír",
    "hello": "hola",
    "help": "ayuda",
    "home": "casa",
    "know": "saber",
    "learn": "aprender",
    "love": "amor",
    "morning": "mañana",
    "need": "necesitar",
    "night": "noche",
    "no": "no",
    "please": "por favor",
    "read": "leer",
    "sad": "triste",
    "school": "escuela",
    "see": "ver",
    "sign": "seña",
    "sorry": "perdón",
    "speak": "hablar",
    "student": "estudiante",
    "teacher": "profesor",
    "thank_you": "gracias",
    "think": "pensar",
    "time": "tiempo",
    "tired": "cansado",
    "today": "hoy",
    "tomorrow": "mañana",
    "understand": "entender",
    "want": "querer",
    "water": "agua",
    "work": "trabajo",
    "write": "escribir",
    "yes": "sí",
    "yesterday": "ayer",
}

UMBRAL_PLANTILLA = 0.62       # distancia DTW media máxima para aceptar una plantilla
UMBRAL_MODELO = 0.34          # probabilidad mínima del modelo preentrenado
MARGEN_MODELO = 0.06          # diferencia mínima entre la 1.ª y 2.ª predicción
MAX_PLANTILLAS = 400


def _normalizar_mano(pts: np.ndarray, escalar: bool = False) -> np.ndarray:
    """Centra la mano en la muñeca.

    El modelo preentrenado funciona mejor con coordenadas centradas sin cambiar
    la escala (así se entrenó). Para las plantillas del usuario sí conviene
    normalizar el tamaño, porque la distancia a la cámara varía.
    """
    pts = np.asarray(pts, dtype=np.float32).reshape(21, 3)
    if not np.any(pts):
        return np.zeros(63, dtype=np.float32)
    pts = pts - pts[0]
    if escalar:
        escala = float(np.linalg.norm(pts[9, :2]))
        if escala < 1e-4:
            escala = float(np.max(np.abs(pts)))
        if escala < 1e-4:
            return np.zeros(63, dtype=np.float32)
        pts = pts / escala
    return np.clip(pts, -4.0, 4.0).reshape(-1).astype(np.float32)


def normalizar_secuencia(seq, largo: int = 30, escalar: bool = False) -> np.ndarray:
    """Convierte (T, 126) en una secuencia fija (largo, 126) normalizada."""
    seq = np.asarray(seq, dtype=np.float32)
    if seq.ndim != 2 or seq.shape[1] < 126:
        raise ValueError("La secuencia debe tener forma (cuadros, 126).")
    seq = seq[:, :126]
    salida = np.zeros((len(seq), 126), dtype=np.float32)
    for i, cuadro in enumerate(seq):
        salida[i, :63] = _normalizar_mano(cuadro[:63], escalar=escalar)
        salida[i, 63:] = _normalizar_mano(cuadro[63:], escalar=escalar)
    if len(salida) == 0:
        return np.zeros((largo, 126), dtype=np.float32)
    if len(salida) != largo:
        indices = np.linspace(0, len(salida) - 1, largo)
        salida = np.stack([salida[int(round(i))] for i in indices])
    return salida


class RedPalabras:
    """Arquitectura compatible con namratha2412/asl-improved-recognition."""

    def __init__(self, num_clases: int = 77):
        import torch
        import torch.nn as nn

        class _Red(nn.Module):
            def __init__(self, n):
                super().__init__()
                self.conv_layers = nn.Sequential(
                    nn.Conv1d(126, 128, 3, padding=1),
                    nn.BatchNorm1d(128),
                    nn.ReLU(),
                    nn.Dropout(0.3),
                    nn.Conv1d(128, 256, 3, padding=1),
                    nn.BatchNorm1d(256),
                    nn.ReLU(),
                    nn.Dropout(0.3),
                )
                self.lstm = nn.LSTM(
                    256, 256, num_layers=2, batch_first=True,
                    bidirectional=True, dropout=0.3,
                )
                self.attention = nn.Sequential(
                    nn.Linear(512, 128),
                    nn.Tanh(),
                    nn.Linear(128, 1),
                )
                self.classifier = nn.Sequential(
                    nn.Linear(512, 512),
                    nn.BatchNorm1d(512),
                    nn.ReLU(),
                    nn.Dropout(0.3),
                    nn.Linear(512, 256),
                    nn.BatchNorm1d(256),
                    nn.ReLU(),
                    nn.Dropout(0.3),
                    nn.Linear(256, n),
                )

            def forward(self, x):
                x = x.permute(0, 2, 1)          # (B, 126, T)
                x = self.conv_layers(x)
                x = x.permute(0, 2, 1)          # (B, T, 256)
                x, _ = self.lstm(x)
                pesos = torch.softmax(self.attention(x), dim=1)
                contexto = (x * pesos).sum(dim=1)
                return self.classifier(contexto)

        self.torch = torch
        self.red = _Red(num_clases)
        self.clases: list[str] = []
        self.dispositivo = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.cargado = False
        self.error = None
        self._lock = threading.Lock()

    def cargar(self):
        if self.cargado:
            return self
        import torch

        ruta = RUTA_MODELO / "best_model.pth"
        etiquetas = RUTA_MODELO / "label_encoder_classes.npy"
        if not ruta.exists() or not etiquetas.exists():
            raise FileNotFoundError(
                "Faltan los archivos del modelo de palabras en models/asl_palabras."
            )
        self.clases = [str(c) for c in np.load(etiquetas, allow_pickle=True)]
        datos = torch.load(ruta, map_location="cpu", weights_only=False)
        estado = datos.get("model_state_dict", datos)
        self.red.load_state_dict(estado)
        self.red.to(self.dispositivo).eval()
        self.cargado = True
        return self

    def predecir(self, seq, top: int = 5):
        """Devuelve (probabilidades, índices) para una secuencia ya normalizada."""
        self.cargar()
        import torch

        x = torch.from_numpy(seq[None].astype(np.float32)).to(self.dispositivo)
        # Varias peticiones pueden llegar a la vez; la GPU no debe recibir dos
        # inferencias simultáneas sobre la misma red.
        with self._lock, torch.no_grad():
            logits = self.red(x).float().cpu().numpy()[0]
        e = np.exp(logits - logits.max())
        p = e / e.sum()
        orden = np.argsort(-p)[:top]
        return p, orden


def _dtw(a: np.ndarray, b: np.ndarray) -> float:
    """Distancia DTW media entre dos secuencias (T, D)."""
    if len(a) == 0 or len(b) == 0:
        return float("inf")
    costos = np.linalg.norm(a[:, None, :] - b[None, :, :], axis=2)
    n, m = costos.shape
    acumulado = np.full((n, m), np.inf, dtype=np.float64)
    acumulado[0, 0] = costos[0, 0]
    for i in range(1, n):
        acumulado[i, 0] = acumulado[i - 1, 0] + costos[i, 0]
    for j in range(1, m):
        acumulado[0, j] = acumulado[0, j - 1] + costos[0, j]
    for i in range(1, n):
        for j in range(1, m):
            acumulado[i, j] = costos[i, j] + min(
                acumulado[i - 1, j], acumulado[i, j - 1], acumulado[i - 1, j - 1]
            )
    return float(acumulado[-1, -1] / (n + m))


class PlantillasUsuario:
    """Vocabulario personal: secuencias grabadas y comparadas con DTW.

    Se guarda en disco de forma atómica (``models/senas_usuario.json``) y se
    conserva una copia ``.bak``. Al recargar la página el vocabulario sigue ahí.
    """

    def __init__(self, ruta: Path = RUTA_PLANTILLAS):
        self.ruta = Path(ruta)
        self.ruta_respaldo = self.ruta.with_suffix(self.ruta.suffix + ".bak")
        self.datos = {"version": 1, "palabras": {}}
        self._lock = threading.RLock()
        self._mtime = None
        self.cargar()

    def _leer(self, ruta: Path):
        datos = json.loads(ruta.read_text(encoding="utf-8"))
        if not isinstance(datos, dict):
            raise ValueError("El archivo de vocabulario no tiene el formato esperado.")
        datos.setdefault("palabras", {})
        return datos

    def cargar(self):
        with self._lock:
            if not self.ruta.exists():
                self.datos = {"version": 1, "palabras": {}}
                self._mtime = None
                return self
            try:
                self.datos = self._leer(self.ruta)
            except Exception:
                # Si el archivo se corrompió, se recupera la copia de seguridad.
                try:
                    self.datos = self._leer(self.ruta_respaldo)
                except Exception:
                    self.datos = {"version": 1, "palabras": {}}
            self._mtime = self.ruta.stat().st_mtime
            return self

    def refrescar(self):
        """Recarga el archivo si otra petición o proceso lo modificó."""
        with self._lock:
            if self.ruta.exists():
                mtime = self.ruta.stat().st_mtime
                if self._mtime is None or mtime > self._mtime + 1e-6:
                    self.cargar()
            return self

    def guardar(self):
        with self._lock:
            self.ruta.parent.mkdir(parents=True, exist_ok=True)
            self.datos["actualizado"] = time.strftime("%Y-%m-%d %H:%M:%S")
            self.datos["version"] = int(self.datos.get("version", 1))
            temporal = self.ruta.with_suffix(self.ruta.suffix + ".tmp")
            texto = json.dumps(self.datos, ensure_ascii=False, indent=1)
            temporal.write_text(texto, encoding="utf-8")
            if self.ruta.exists():
                try:
                    shutil.copyfile(self.ruta, self.ruta_respaldo)
                except OSError:
                    pass
            os.replace(temporal, self.ruta)
            self._mtime = self.ruta.stat().st_mtime
            return self.ruta

    def agregar(self, palabra: str, secuencia):
        palabra = palabra.strip().lower()
        if not palabra:
            raise ValueError("La palabra está vacía.")
        seq = normalizar_secuencia(secuencia, largo=24, escalar=True)
        with self._lock:
            self.refrescar()
            entradas = self.datos["palabras"].setdefault(palabra, [])
            entradas.append({"seq": seq.round(4).tolist(), "creado": time.time()})
            if len(entradas) > 8:
                del entradas[:-8]
            # Recalibra el umbral con las distancias entre ejemplos de la misma palabra.
            if len(entradas) >= 2:
                mallas = [np.asarray(e["seq"], dtype=np.float32) for e in entradas]
                distancias = [
                    _dtw(mallas[i], mallas[j])
                    for i in range(len(mallas)) for j in range(i + 1, len(mallas))
                ]
                mediana = float(np.median(distancias)) if distancias else UMBRAL_PLANTILLA
                umbral = round(min(1.2, max(0.32, mediana * 1.8)), 3)
                for entrada in entradas:
                    entrada["umbral"] = umbral
            self.guardar()
            return {
                "ejemplos": len(entradas),
                "umbral": entradas[-1].get("umbral"),
                "guardado_en": str(self.ruta),
                "actualizado": self.datos.get("actualizado"),
            }

    def olvidar(self, palabra: str):
        with self._lock:
            self.refrescar()
            self.datos["palabras"].pop(palabra.strip().lower(), None)
            self.guardar()

    def listar(self):
        with self._lock:
            self.refrescar()
            return {
                palabra: len(entradas)
                for palabra, entradas in sorted(self.datos["palabras"].items())
            }

    def total(self):
        with self._lock:
            self.refrescar()
            return sum(len(v) for v in self.datos["palabras"].values())

    def ruta_texto(self):
        return str(self.ruta)

    def reconocer(self, seq, sensibilidad: float = 1.0):
        with self._lock:
            self.refrescar()
            plantillas = {
                palabra: [dict(e) for e in entradas]
                for palabra, entradas in self.datos["palabras"].items()
            }
        candidatas = []
        resumen = np.concatenate([seq.mean(axis=0), seq.std(axis=0)])
        for palabra, entradas in plantillas.items():
            for entrada in entradas:
                plantilla = np.asarray(entrada["seq"], dtype=np.float32)
                plantilla_resumen = np.concatenate(
                    [plantilla.mean(axis=0), plantilla.std(axis=0)]
                )
                # Filtro barato: solo las plantillas más parecidas pasan a DTW.
                distancia_resumen = float(np.linalg.norm(resumen - plantilla_resumen))
                candidatas.append((distancia_resumen, palabra, plantilla, entrada))
        if not candidatas:
            return None
        candidatas.sort(key=lambda x: x[0])
        evaluadas = []
        for _, palabra, plantilla, entrada in candidatas[:14]:
            distancia = _dtw(seq, plantilla)
            umbral = float(entrada.get("umbral", UMBRAL_PLANTILLA))
            umbral *= max(0.4, min(2.0, float(sensibilidad)))
            evaluadas.append((distancia, palabra, umbral))
        if not evaluadas:
            return None
        evaluadas.sort(key=lambda x: x[0])
        distancia, palabra, umbral = evaluadas[0]
        if distancia > umbral:
            return None
        confianza = float(
            max(0.5, min(0.99, 1.1 - 0.6 * (distancia / max(umbral, 1e-6))))
        )
        # Alternativas: otras palabras que también quedan dentro de su umbral,
        # para poder corregir la oración con un toque.
        alternativas = []
        vistas = {palabra}
        for dist_alt, palabra_alt, umbral_alt in evaluadas[1:]:
            if palabra_alt in vistas or dist_alt > umbral_alt:
                continue
            vistas.add(palabra_alt)
            alternativas.append(
                {
                    "palabra": palabra_alt,
                    "confianza": round(
                        float(max(0.4, min(0.99, 1.1 - 0.6 * (dist_alt / max(umbral_alt, 1e-6))))),
                        3,
                    ),
                }
            )
            if len(alternativas) >= 3:
                break
        return {
            "palabra": palabra,
            "distancia": round(distancia, 4),
            "umbral": round(umbral, 3),
            "confianza": round(confianza, 3),
            "origen": "personalizada",
            "alternativas": alternativas,
        }


class MotorPalabras:
    """Combina las señas entrenadas con videos, el modelo preentrenado y las
    plantillas personales del usuario (la prioridad es personal > video > 77)."""

    def __init__(self):
        self.modelo = RedPalabras()
        self.plantillas = PlantillasUsuario()
        self.video = None
        self.error_video = None
        self.error_modelo = None
        try:
            self.modelo.cargar()
        except Exception as exc:  # el modo personalizado sigue funcionando
            self.error_modelo = f"{type(exc).__name__}: {exc}"
        try:
            from .palabras_video import ClasificadorPalabrasVideo

            self.video = ClasificadorPalabrasVideo().cargar()
        except Exception as exc:
            self.error_video = f"{type(exc).__name__}: {exc}"

    def _predicciones_video(self, bruto, top: int):
        if self.video is None:
            return [], None
        try:
            p, orden = self.video.predecir(bruto, top=max(top, 5))
            filas = []
            for indice in orden:
                clase = self.video.clases[int(indice)]
                filas.append(
                    {
                        "etiqueta": clase,
                        "palabra": PALABRAS_ES.get(clase.lower(), clase),
                        "prob": round(float(p[int(indice)]), 4),
                    }
                )
            aceptada, confianza, margen = self.video.evaluar_confianza(p)
            return filas, {
                "aceptada": bool(aceptada),
                "confianza": round(confianza, 4),
                "margen": round(margen, 4),
                "umbral": self.video.umbral,
                "margen_umbral": self.video.margen,
                "clases": len(self.video.clases),
                "clases_validas": len(self.video.clases_validas),
                "exactitud": self.video.exactitud,
                "falsos_positivos": self.video.falsos_positivos,
            }
        except Exception as exc:
            self.error_video = f"{type(exc).__name__}: {exc}"
            return [], None

    def reconocer(self, seq, usar_modelo: bool = True, top: int = 5, sensibilidad: float = 1.0):
        inicio = time.perf_counter()
        bruto = np.asarray(seq, dtype=np.float32)
        if bruto.ndim != 2 or bruto.shape[1] < 126:
            raise ValueError("La secuencia debe tener forma (cuadros, 126).")
        manos = np.any(bruto.reshape(len(bruto), 2, 63) != 0, axis=2)
        cobertura = float(manos.any(axis=1).mean()) if len(bruto) else 0.0
        if cobertura < 0.5:
            return {
                "ok": True,
                "personalizada": None,
                "top": [],
                "modelo": self.error_modelo is None,
                "modelo_videos": self.video is not None,
                "plantillas": self.plantillas.total(),
                "palabra": None,
                "motivo": "sin_manos",
                "cobertura": round(cobertura, 2),
                "ms": round((time.perf_counter() - inicio) * 1000, 1),
            }

        normalizada = normalizar_secuencia(bruto, escalar=False)
        para_dtw = normalizar_secuencia(bruto, escalar=True)
        personalizada = self.plantillas.reconocer(para_dtw, sensibilidad)
        video_top, video_info = self._predicciones_video(bruto, top)

        predicciones = []
        if usar_modelo and self.error_modelo is None:
            p, orden = self.modelo.predecir(normalizada, top=max(top, 5))
            for i in orden:
                clase = self.modelo.clases[int(i)]
                predicciones.append(
                    {
                        "etiqueta": clase,
                        "palabra": PALABRAS_ES.get(clase.lower(), clase),
                        "prob": round(float(p[int(i)]), 4),
                    }
                )

        resultado = {
            "ok": True,
            "personalizada": personalizada,
            "top": video_top or predicciones,
            "top_modelo": predicciones,
            "video": video_info,
            "modelo": self.error_modelo is None,
            "modelo_videos": self.video is not None,
            "error_video": self.error_video,
            "plantillas": self.plantillas.total(),
            "guardado_en": self.plantillas.ruta_texto(),
            "ms": round((time.perf_counter() - inicio) * 1000, 1),
        }

        if personalizada:
            resultado.update(personalizada)
        elif video_info and video_info["aceptada"] and video_top:
            primero = video_top[0]
            alternativas = [
                {"palabra": fila["palabra"], "confianza": fila["prob"]}
                for fila in video_top[1:4]
                if fila["prob"] >= 0.08
            ]
            resultado.update(
                {
                    "palabra": primero["palabra"],
                    "etiqueta": primero["etiqueta"],
                    "confianza": primero["prob"],
                    "origen": "video",
                    "alternativas": alternativas,
                }
            )
        elif len(predicciones) >= 2:
            # El modelo experimental de 77 signos solo decide cuando NO hay
            # modelo de videos. Si el modelo de videos está cargado, su rechazo
            # calibrado es autoritativo: dejar que el experimental invente una
            # palabra convertiría señas desconocidas (p. ej. "dog") en letras
            # sueltas con alta confianza.
            video_disponible = self.video is not None and self.error_video is None
            primero, segundo = predicciones[0], predicciones[1]
            if (
                not video_disponible
                and primero["prob"] >= UMBRAL_MODELO
                and primero["prob"] - segundo["prob"] >= MARGEN_MODELO
            ):
                resultado.update(
                    {
                        "palabra": primero["palabra"],
                        "etiqueta": primero["etiqueta"],
                        "confianza": primero["prob"],
                        "origen": "preentrenada",
                    }
                )
        return resultado
