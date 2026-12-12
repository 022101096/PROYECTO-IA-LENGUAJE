"""Detección y recorte de la mano con MediaPipe Hand Landmarker (API Tasks).

Se usa igual en la preparación de datos (fase 3), en la evaluación con fotos propias (fase 5)
y en la aplicación en tiempo real (fase 6), para que el modelo siempre vea recortes del mismo tipo.
"""
import time
import urllib.request
from pathlib import Path

import numpy as np
from PIL import Image

from . import config

URL_MODELO = ("https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
              "hand_landmarker/float16/latest/hand_landmarker.task")
RUTA_MODELO = config.MODELOS / "hand_landmarker.task"


def descargar_modelo_mano(ruta=RUTA_MODELO):
    """Descarga el modelo de MediaPipe (unos 8 MB) la primera vez."""
    ruta = Path(ruta)
    if not ruta.exists():
        ruta.parent.mkdir(parents=True, exist_ok=True)
        print(f"Descargando modelo de MediaPipe en {ruta} ...")
        urllib.request.urlretrieve(URL_MODELO, ruta)
    return ruta


def quitar_borde(img, px=config.BORDE_PX):
    """Elimina el marco de color de las imágenes del dataset (hallazgo de la fase 2)."""
    w, h = img.size
    return img.crop((px, px, w - px, h - px))


def caja_cuadrada(puntos_xy, ancho, alto, margen=config.MARGEN_MANO):
    """Caja cuadrada (x0, y0, x1, y1) en píxeles alrededor de los puntos, con margen, dentro de la imagen."""
    xs, ys = puntos_xy[:, 0] * ancho, puntos_xy[:, 1] * alto
    cx, cy = (xs.min() + xs.max()) / 2, (ys.min() + ys.max()) / 2
    lado = max(xs.max() - xs.min(), ys.max() - ys.min()) * (1 + 2 * margen)
    lado = max(lado, 32)
    lado = min(lado, max(ancho, alto))
    x0, y0 = cx - lado / 2, cy - lado / 2
    x0 = min(max(0, x0), max(0, ancho - lado)); y0 = min(max(0, y0), max(0, alto - lado))
    x1, y1 = min(ancho, x0 + lado), min(alto, y0 + lado)
    return int(x0), int(y0), int(x1), int(y1)


class RecortadorMano:
    """Envuelve el HandLandmarker de MediaPipe.

    modo="imagen": cada imagen es independiente (preparación y evaluación).
    modo="video":  usa seguimiento entre cuadros (aplicación en tiempo real).
    """

    def __init__(self, modo="imagen", confianza=0.3):
        import mediapipe as mp
        from mediapipe.tasks import python as mp_python
        from mediapipe.tasks.python import vision
        self.mp = mp
        ruta = descargar_modelo_mano()
        modo_mp = vision.RunningMode.VIDEO if modo == "video" else vision.RunningMode.IMAGE
        opciones = vision.HandLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=str(ruta)),
            running_mode=modo_mp, num_hands=1,
            min_hand_detection_confidence=confianza,
            min_hand_presence_confidence=confianza,
            min_tracking_confidence=confianza)
        self.detector = vision.HandLandmarker.create_from_options(opciones)
        self.modo = modo
        self._t0 = time.monotonic()
        self._ultimo_ts = -1

    def detectar(self, rgb):
        """rgb: arreglo uint8 (alto, ancho, 3). Devuelve los 21 puntos normalizados (21, 2) o None."""
        rgb = np.ascontiguousarray(rgb, dtype=np.uint8)
        imagen = self.mp.Image(image_format=self.mp.ImageFormat.SRGB, data=rgb)
        if self.modo == "video":
            ts = int((time.monotonic() - self._t0) * 1000)
            ts = max(ts, self._ultimo_ts + 1); self._ultimo_ts = ts
            res = self.detector.detect_for_video(imagen, ts)
        else:
            res = self.detector.detect(imagen)
        if not res.hand_landmarks:
            return None
        return np.array([[p.x, p.y] for p in res.hand_landmarks[0]], dtype=np.float32)

    def recortar(self, img, margen=config.MARGEN_MANO):
        """img: PIL RGB. Devuelve (recorte PIL, caja o None, puntos o None).
        Si no hay mano, devuelve la imagen completa y caja None."""
        arr = np.asarray(img.convert("RGB"))
        puntos = self.detectar(arr)
        if puntos is None:
            return img, None, None
        caja = caja_cuadrada(puntos, img.width, img.height, margen)
        return img.crop(caja), caja, puntos

    def cerrar(self):
        self.detector.close()


def preparar_imagen(img, recortador=None, quitar_marco=True, tam=config.TAM_GUARDADO):
    """Pipeline común: quitar marco -> recortar mano (si hay recortador) -> cuadrado -> redimensionar.
    Devuelve (imagen PIL tam x tam, mano_detectada: bool)."""
    img = img.convert("RGB")
    if quitar_marco:
        img = quitar_borde(img)
    detectada = False
    if recortador is not None:
        img, caja, _ = recortador.recortar(img)
        detectada = caja is not None
    if img.width != img.height:  # centrar en cuadrado sin deformar
        lado = min(img.width, img.height)
        x0, y0 = (img.width - lado) // 2, (img.height - lado) // 2
        img = img.crop((x0, y0, x0 + lado, y0 + lado))
    return img.resize((tam, tam), Image.BILINEAR), detectada
