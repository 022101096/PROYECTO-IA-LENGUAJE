"""Calibra el rechazo del modelo de palabras entrenado con videos.

El modelo se entrenó con 68 clases: las palabras de la aplicación y 18 palabras
ajenas que solo sirven como negativas. En inferencia nunca se debe devolver una
palabra ajena: se filtra el vocabulario válido y se exige que la mejor palabra
válida supere un umbral y un margen frente a cualquier otra clase (incluidas las
ajenas).

Este script reconstruye las predicciones out-of-fold (cada video se evalúa con
el pliegue que no lo vio), separa videos de palabras válidas y ajenas, y elige
umbral/margen maximizando la cobertura de palabras válidas con una tasa de
falsos positivos controlada. Después actualiza el checkpoint.

Uso:
    python tools/calibrar_palabras_videos.py
    python tools/calibrar_palabras_videos.py --fp-max 0.08 --precision-min 0.90
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

RAIZ = Path(__file__).resolve().parent.parent
if str(RAIZ) not in sys.path:
    sys.path.insert(0, str(RAIZ))

from src.palabras import PALABRAS_ES  # noqa: E402
from src.palabras_video import DIM_ENTRADA, LARGO, _red  # noqa: E402
from tools.entrenar_palabras_videos import (  # noqa: E402
    asignar_pliegues,
    cargar_videos,
    crear_muestras,
    preparar,
)


def variantes(seq, largo=LARGO):
    """Las mismas tres ventanas solapadas que usa la inferencia en vivo."""
    seq = np.asarray(seq, dtype=np.float32)
    n = len(seq)
    tamano = max(8, int(round(n * 0.88)))
    if tamano >= n:
        return np.stack([preparar(seq, largo)])
    salida = []
    for k in range(3):
        desplazamiento = int(round((n - tamano) * k / 2))
        salida.append(preparar(seq[desplazamiento:desplazamiento + tamano], largo))
    return np.stack(salida)


@torch.no_grad()
def probabilidades(red, x, dispositivo, batch=256):
    red.eval()
    salidas = []
    for i in range(0, len(x), batch):
        logits = red(torch.from_numpy(x[i:i + batch]).to(dispositivo)).float()
        salidas.append(torch.softmax(logits, dim=1).cpu().numpy())
    return np.concatenate(salidas)


def predicciones_oof(redes, videos, dispositivo):
    """Predice cada video con el pliegue que no lo vio, con TTA temporal."""
    asignar_pliegues(videos, len(redes))
    acumulado = {}
    for pliegue, red in enumerate(redes):
        test = [v for v in videos if v["pliegue"] == pliegue]
        for video in test:
            trozos = variantes(video["frames"])
            x = np.stack([preparar(t, LARGO) for t in trozos])
            p = probabilidades(red, x, dispositivo).mean(axis=0)
            acumulado.setdefault(video["clave"], []).append((video["clase"], p))
    claves, etiquetas, probs = [], [], []
    for clave, lista in acumulado.items():
        # Cada video puede aparecer una sola vez (su pliegue), pero se promedia
        # por si se añaden ventanas en el futuro.
        etiqueta = lista[0][0]
        p = np.mean([fila[1] for fila in lista], axis=0)
        claves.append(clave)
        etiquetas.append(etiqueta)
        probs.append(p)
    return claves, np.asarray(etiquetas), np.stack(probs)


def ajustar(probs, etiquetas, clases, validas, fp_max, precision_min):
    indices_validas = [clases.index(c) for c in validas]
    indices_otras = [i for i in range(len(clases)) if i not in set(indices_validas)]
    p_validas = probs[:, indices_validas]
    orden = np.argsort(-p_validas, axis=1)
    mejor = p_validas[np.arange(len(p_validas)), orden[:, 0]]
    segunda = (
        p_validas[np.arange(len(p_validas)), orden[:, 1]]
        if p_validas.shape[1] > 1
        else np.zeros(len(p_validas))
    )
    prediccion = np.asarray(validas)[orden[:, 0]]
    otras = probs[:, indices_otras].max(axis=1) if indices_otras else np.zeros(len(probs))
    competidor = np.maximum(segunda, otras)
    margen_real = mejor - competidor
    es_valida = np.isin(etiquetas, validas)
    acierto = prediccion == etiquetas

    filas = []
    for umbral in np.arange(0.20, 0.951, 0.01):
        for margen in np.arange(0.0, 0.601, 0.01):
            aceptada = (mejor >= umbral) & (margen_real >= margen)
            validas_aceptadas = aceptada & es_valida
            ajenas_aceptadas = aceptada & ~es_valida
            if validas_aceptadas.sum() < 10:
                continue
            cobertura = float(validas_aceptadas.mean() / max(es_valida.mean(), 1e-9))
            precision = float(acierto[validas_aceptadas].mean())
            fp = float(ajenas_aceptadas.sum() / max((~es_valida).sum(), 1))
            filas.append(
                {
                    "umbral": round(float(umbral), 3),
                    "margen": round(float(margen), 3),
                    "cobertura": cobertura,
                    "precision": precision,
                    "fp_desconocidas": fp,
                    "aceptadas": int(aceptada.sum()),
                }
            )
    if not filas:
        raise SystemExit("No hay combinaciones de umbral/margen válidas.")

    def elegir(grupo):
        return max(grupo, key=lambda f: f["cobertura"]) if grupo else None

    candidatas = [
        f for f in filas
        if f["fp_desconocidas"] <= fp_max and f["precision"] >= precision_min
    ]
    mejor_fila = elegir(candidatas)
    if mejor_fila is None:
        # Sin candidatas ideales: se relaja la precisión y luego el FP.
        for precision in (precision_min - 0.02, 0.86, 0.83, 0.80):
            candidatas = [
                f for f in filas
                if f["fp_desconocidas"] <= max(fp_max, 0.10)
                and f["precision"] >= precision
            ]
            mejor_fila = elegir(candidatas)
            if mejor_fila:
                break
    if mejor_fila is None:
        mejor_fila = max(filas, key=lambda f: f["cobertura"] * f["precision"])
    return mejor_fila, filas


def principal():
    ap = argparse.ArgumentParser()
    ap.add_argument("--modelo", default="models/asl_palabras_videos.pt")
    ap.add_argument("--datos", default="reports/wlasl_landmarks_v2.json")
    ap.add_argument("--reporte", default="reports/palabras_videos_calibrado.json")
    ap.add_argument("--fp-max", type=float, default=0.08)
    ap.add_argument("--precision-min", type=float, default=0.90)
    ap.add_argument("--por-video", type=int, default=3)
    args = ap.parse_args()

    ruta = RAIZ / args.modelo
    if not ruta.exists():
        raise SystemExit(f"No existe {ruta}.")
    datos = torch.load(ruta, map_location="cpu", weights_only=False)
    clases = [str(c) for c in datos["clases"]]
    dispositivo = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    redes = []
    for estado in datos.get("estados") or [datos["estado"]]:
        red = _red(len(clases), int(datos.get("dim_entrada", DIM_ENTRADA)))
        red.load_state_dict(estado)
        red.to(dispositivo).eval()
        redes.append(red)
    print(f"modelos: {len(redes)} · clases: {len(clases)}")

    videos, descartados = cargar_videos(RAIZ / args.datos)
    videos = [v for v in videos if v["clase"] in clases]
    print(f"videos OOF: {len(videos)} · descartados: {descartados}")

    claves, etiquetas, probs = predicciones_oof(redes, videos, dispositivo)
    validas = [c for c in clases if c.lower() in PALABRAS_ES]
    print(f"palabras válidas: {len(validas)} · ajenas: {len(clases) - len(validas)}")

    indices_validas = [clases.index(c) for c in validas]
    p_validas = probs[:, indices_validas]
    orden = np.argsort(-p_validas, axis=1)
    predicha = np.asarray(validas)[orden[:, 0]]
    conocidas = np.isin(etiquetas, validas)
    top1 = float(np.mean(predicha[conocidas] == etiquetas[conocidas]))
    top5 = float(np.mean([
        etiquetas[i] in np.asarray(validas)[orden[i, :5]]
        for i in range(len(etiquetas)) if conocidas[i]
    ]))
    print(
        f"OOF con vocabulario válido (solo conocidas, n={int(conocidas.sum())}): "
        f"top1={top1:.3f} top5={top5:.3f}"
    )

    elegido, filas = ajustar(
        probs, etiquetas, clases, validas, args.fp_max, args.precision_min
    )
    print(
        f"elegido: umbral={elegido['umbral']:.2f} margen={elegido['margen']:.2f} "
        f"cobertura={elegido['cobertura']:.1%} precisión={elegido['precision']:.1%} "
        f"falsos ajenos={elegido['fp_desconocidas']:.1%}"
    )
    # Puntos de operación de referencia.
    for fp in (0.03, 0.05, 0.08, 0.10, 0.15):
        grupo = [f for f in filas if f["fp_desconocidas"] <= fp and f["precision"] >= 0.88]
        if grupo:
            f = max(grupo, key=lambda x: x["cobertura"])
            print(
                f"  fp<={fp:.0%}: umbral={f['umbral']:.2f} margen={f['margen']:.2f} "
                f"cobertura={f['cobertura']:.1%} precisión={f['precision']:.1%}"
            )

    recall = {}
    for clase in validas:
        mascara = etiquetas == clase
        if mascara.sum():
            recall[clase] = round(float(np.mean(predicha[mascara] == clase)), 3)
    print("recall:", {k: recall[k] for k in ("eat", "hello", "drink", "help") if k in recall})

    datos["clases_validas"] = validas
    datos["umbral"] = float(elegido["umbral"])
    datos["margen"] = float(elegido["margen"])
    datos["exactitud_oof_valida"] = top1
    datos["top5_oof_valida"] = top5
    datos["cobertura_calibrada"] = float(elegido["cobertura"])
    datos["precision_calibrada"] = float(elegido["precision"])
    datos["falsos_positivos_desconocidas"] = float(elegido["fp_desconocidas"])
    torch.save(datos, ruta)

    reporte = {
        "modelo": "cnn_bigru_atencion (ensemble)",
        "videos_oof": len(videos),
        "clases_entrenadas": len(clases),
        "clases_validas": len(validas),
        "oof_top1_validas": top1,
        "oof_top5_validas": top5,
        "umbral": float(elegido["umbral"]),
        "margen": float(elegido["margen"]),
        "cobertura": float(elegido["cobertura"]),
        "precision": float(elegido["precision"]),
        "fp_desconocidas": float(elegido["fp_desconocidas"]),
        "recall_por_clase": recall,
        "puntos_operacion": [
            f for f in filas
            if f["umbral"] in (0.4, 0.5, 0.6, 0.7, 0.8, 0.9) and f["margen"] in (0.0, 0.1, 0.2, 0.3)
        ][:200],
    }
    (RAIZ / args.reporte).write_text(
        json.dumps(reporte, ensure_ascii=False, indent=1), encoding="utf-8"
    )
    print("checkpoint actualizado:", ruta)
    print("reporte:", RAIZ / args.reporte)


if __name__ == "__main__":
    principal()
