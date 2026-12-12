"""Fase 6: aplicación en tiempo real con la cámara web (demostración principal).

Uso (desde la carpeta del proyecto):
    python app/app_camara.py                      # PyTorch, usa la GPU si existe
    python app/app_camara.py --motor onnx         # modelo exportado a ONNX
    python app/app_camara.py --motor openvino --dispositivo NPU

Teclas:  V = leer el texto en voz alta · C = limpiar · BACKSPACE = borrar letra · ESC = salir
Señas especiales: «space» agrega un espacio y «del» borra la última letra.
"""
import argparse
import sys
import threading
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.inferencia import Estabilizador, Predictor  # noqa: E402

ANCHO_PANEL = 420
FONDO, TEXTO, ACENTO, NARANJA, GRIS = (15, 30, 51), (234, 241, 248), (60, 194, 176), (242, 139, 102), (169, 188, 211)


def fuente(tam, negrita=False):
    candidatos = (["arialbd.ttf", "C:/Windows/Fonts/arialbd.ttf", "DejaVuSans-Bold.ttf"] if negrita
                  else ["arial.ttf", "C:/Windows/Fonts/arial.ttf", "DejaVuSans.ttf"])
    for c in candidatos:
        try:
            return ImageFont.truetype(c, tam)
        except OSError:
            continue
    return ImageFont.load_default()


F = {"titulo": fuente(22, True), "letra": fuente(120, True), "normal": fuente(20), "chica": fuente(16), "texto": fuente(34, True)}


def hablar(texto):
    def _h():
        try:
            import pyttsx3
            motor = pyttsx3.init()
            for v in motor.getProperty("voices"):
                if any(k in (v.name + str(v.languages)).lower() for k in ("spanish", "español", "es_", "es-", "sabina", "helena", "pablo")):
                    motor.setProperty("voice", v.id); break
            motor.say(texto.lower()); motor.runAndWait()
        except Exception as e:
            print("No se pudo usar la voz:", e)
    threading.Thread(target=_h, daemon=True).start()


def panel(alto, res, est, fps):
    img = Image.new("RGB", (ANCHO_PANEL, alto), FONDO); d = ImageDraw.Draw(img)
    d.text((24, 20), "Lengua de señas → texto", font=F["titulo"], fill=TEXTO)
    d.text((24, 52), f"{fps:.0f} cuadros/s", font=F["chica"], fill=GRIS)
    letra = res["letra"]
    if letra == "nothing":
        d.text((24, 100), "Muestra tu mano a la cámara", font=F["normal"], fill=GRIS)
    else:
        d.text((24, 80), letra, font=F["letra"] if len(letra) == 1 else F["texto"], fill=ACENTO)
        d.text((200, 110), f"{res['confianza']*100:.0f} %", font=F["texto"], fill=TEXTO)
        y = 160
        for l, p in res["top3"][1:]:
            d.text((200, y), f"{l}: {p*100:.0f} %", font=F["chica"], fill=GRIS); y += 22
    # barra de avance hacia la aceptación de la letra
    d.rectangle((24, 230, ANCHO_PANEL - 24, 244), outline=GRIS)
    d.rectangle((24, 230, 24 + int((ANCHO_PANEL - 48) * est.progreso()), 244), fill=NARANJA)
    d.text((24, 270), "Texto:", font=F["normal"], fill=GRIS)
    texto = est.texto[-28:] + "_"
    d.text((24, 300), texto, font=F["texto"], fill=TEXTO)
    y = alto - 120
    for t in ["V: leer en voz alta    C: limpiar", "BACKSPACE: borrar    ESC: salir", "Seña «space» = espacio, «del» = borrar"]:
        d.text((24, y), t, font=F["chica"], fill=GRIS); y += 26
    return cv2.cvtColor(np.asarray(img), cv2.COLOR_RGB2BGR)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--motor", default="torch", choices=["torch", "onnx", "openvino"])
    ap.add_argument("--dispositivo", default=None, help="cuda/cpu (torch) o CPU/GPU/NPU (openvino)")
    ap.add_argument("--camara", type=int, default=0)
    a = ap.parse_args()
    print("Cargando el modelo..."); pred = Predictor(a.motor, dispositivo=a.dispositivo)
    est = Estabilizador()
    cap = cv2.VideoCapture(a.camara)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 960); cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    if not cap.isOpened():
        sys.exit("No se pudo abrir la cámara.")
    t_prev, fps = time.time(), 0.0
    while True:
        ok, cuadro = cap.read()
        if not ok:
            break
        cuadro = cv2.flip(cuadro, 1)
        res = pred.predecir_cuadro(cv2.cvtColor(cuadro, cv2.COLOR_BGR2RGB))
        aceptada = est.actualizar(res["letra"], res["confianza"])
        if aceptada:
            print("Letra aceptada:", aceptada, "| texto:", repr(est.texto))
        if res["caja"]:
            x0, y0, x1, y1 = res["caja"]
            cv2.rectangle(cuadro, (x0, y0), (x1, y1), (176, 194, 60), 3)
        if res["puntos"] is not None:
            h, w = cuadro.shape[:2]
            for x, y in res["puntos"]:
                cv2.circle(cuadro, (int(x * w), int(y * h)), 3, (102, 139, 242), -1)
        ahora = time.time(); fps = 0.9 * fps + 0.1 / max(1e-6, ahora - t_prev); t_prev = ahora
        vista = np.hstack([cuadro, panel(cuadro.shape[0], res, est, fps)])
        cv2.imshow("Sistema inteligente Transformer - Lengua de señas", vista)
        k = cv2.waitKey(1) & 0xFF
        if k == 27:
            break
        if k in (ord("c"), ord("C")):
            est.limpiar()
        elif k == 8:
            est.texto = est.texto[:-1]
        elif k in (ord("v"), ord("V")) and est.texto.strip():
            hablar(est.texto)
    cap.release(); cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
