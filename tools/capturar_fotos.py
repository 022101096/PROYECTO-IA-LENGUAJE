"""Toma fotos propias con la cámara para evaluar el modelo con imágenes reales (fase 5).

Uso:  python tools/capturar_fotos.py [--camara 0]

Teclas: A-Z guarda la foto en la carpeta de esa letra · 1 = del · 2 = nothing · 3 = space · ESC = salir.
Se guarda el cuadro COMPLETO (sin recortar) en data/propias/<clase>/; la evaluación aplica después
el mismo recorte de la mano que en el entrenamiento. Recomendado: 5 a 10 fotos por letra, de varias personas.
"""
import argparse
import sys
import time
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src import config  # noqa: E402

ESPECIALES = {ord("1"): "del", ord("2"): "nothing", ord("3"): "space"}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--camara", type=int, default=0); a = ap.parse_args()
    cap = cv2.VideoCapture(a.camara)
    if not cap.isOpened():
        sys.exit("No se pudo abrir la cámara.")
    mensaje, hasta = "", 0
    while True:
        ok, cuadro = cap.read()
        if not ok:
            break
        cuadro = cv2.flip(cuadro, 1)  # efecto espejo, más natural
        vista = cuadro.copy()
        cv2.putText(vista, "A-Z: guardar letra | 1 del | 2 nothing | 3 space | ESC salir", (10, 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        if time.time() < hasta:
            cv2.putText(vista, mensaje, (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
        cv2.imshow("Captura de fotos propias", vista)
        k = cv2.waitKey(1) & 0xFF
        if k == 27:
            break
        clase = ESPECIALES.get(k) or (chr(k).upper() if chr(k).isalpha() else None)
        if clase in config.IDX:
            carpeta = config.DATA_PROPIAS / clase; carpeta.mkdir(parents=True, exist_ok=True)
            ruta = carpeta / f"{clase}_{int(time.time()*1000)}.jpg"
            cv2.imwrite(str(ruta), cuadro)
            n = len(list(carpeta.glob("*.jpg")))
            mensaje, hasta = f"Guardada {clase} ({n} fotos)", time.time() + 1.2
    cap.release(); cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
