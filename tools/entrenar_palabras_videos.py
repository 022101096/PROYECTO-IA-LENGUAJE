"""Entrena el reconocimiento de señas completas (palabras ASL) con videos.

Entrada: ``reports/wlasl_landmarks_v2.json`` (landmarks de 21 puntos por mano
extraídos de los videos de WLASL con el mismo MediaPipe que usa el navegador).

Modelo: CNN 1D + BiGRU + atención sobre la secuencia de landmarks normalizada,
con velocidad explícita (252 valores por cuadro). Se entrena un *ensemble* de
4 modelos con validación cruzada estratificada por video; las métricas que se
reportan son out-of-fold (cada video se evalúa con un modelo que no lo vio),
así que son honestas pese a que WLASL tiene pocos videos por palabra.

Uso:
    python tools/entrenar_palabras_videos.py
    python tools/entrenar_palabras_videos.py --epocas 90 --pliegues 4
    python tools/entrenar_palabras_videos.py --datos reports/wlasl_landmarks_v2.json
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
from torch import nn

RAIZ = Path(__file__).resolve().parent.parent
if str(RAIZ) not in sys.path:
    sys.path.insert(0, str(RAIZ))

from src.palabras import PALABRAS_ES  # noqa: E402
from src.palabras_video import (  # noqa: E402
    DIM_ENTRADA,
    LARGO,
    _red,
    preparar_para_modelo,
)


# ---------------------------------------------------------------------------
# Datos
# ---------------------------------------------------------------------------
def _presencia(frame: np.ndarray) -> bool:
    return bool(np.any(np.abs(frame) > 1e-6))


def recortar(frames: np.ndarray, hueco_max: int = 3) -> np.ndarray | None:
    """Recorta la racha más larga de cuadros con alguna mano visible."""
    presentes = [_presencia(f) for f in frames]
    if not any(presentes):
        return None
    mejor = (0, -1)
    inicio = None
    ultimo = None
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
    if fin - ini < 4:
        return None
    return frames[ini:fin + 1]


def ventanas(frames: np.ndarray, cantidad: int = 3, fraccion: float = 0.88):
    """Varias ventanas temporales por video (inicio, medio y final de la seña)."""
    n = len(frames)
    largo = max(8, int(round(n * fraccion)))
    if largo >= n:
        return [frames]
    salida = []
    for k in range(cantidad):
        offset = 0 if cantidad == 1 else int(round((n - largo) * k / (cantidad - 1)))
        salida.append(frames[offset:offset + largo])
    return salida


def preparar(seq: np.ndarray, largo: int = LARGO, escalar: bool = True) -> np.ndarray:
    """Normaliza y añade velocidad. Devuelve (largo, 252)."""
    return preparar_para_modelo(seq, largo)


def espejo(seq: np.ndarray) -> np.ndarray:
    """Intercambia manos y refleja x (simula una persona zurda)."""
    salida = seq.copy()
    salida[:, :63], salida[:, 63:] = seq[:, 63:].copy(), seq[:, :63].copy()
    salida[:, 0::3] *= -1
    return salida


def aumentar(seq: np.ndarray, rng: random.Random) -> np.ndarray:
    """Aumento temporal y espacial sobre la secuencia cruda (T, 126)."""
    n = len(seq)
    # Recorte temporal aleatorio (65-100 % de la seña).
    if n > 10 and rng.random() < 0.85:
        fraccion = rng.uniform(0.65, 1.0)
        largo = max(8, int(round(n * fraccion)))
        ini = rng.randint(0, n - largo)
        seq = seq[ini:ini + largo]
        n = len(seq)
    # Velocidad variable: remuestrea a otra longitud antes de fijar 32 cuadros.
    if n > 6 and rng.random() < 0.75:
        objetivo = max(6, int(round(n * rng.uniform(0.70, 1.35))))
        indices = np.linspace(0, n - 1, objetivo)
        seq = np.stack([seq[int(round(i))] for i in indices])

    salida = seq.copy()
    # Espejo (mano izquierda / cámara invertida).
    if rng.random() < 0.5:
        salida = espejo(salida)

    for mano in (slice(0, 63), slice(63, 126)):
        pts = salida[:, mano].reshape(len(salida), 21, 3).copy()
        presente = np.any(np.abs(pts) > 1e-6, axis=(1, 2))
        if not presente.any():
            continue
        # Rotación en el plano de la imagen.
        angulo = np.deg2rad(rng.uniform(-20, 20))
        c, s = np.cos(angulo), np.sin(angulo)
        x, y = pts[..., 0].copy(), pts[..., 1].copy()
        pts[..., 0] = c * x - s * y
        pts[..., 1] = s * x + c * y
        # Escala global y anisotropía leve.
        pts *= rng.uniform(0.85, 1.15)
        pts[..., 0] *= rng.uniform(0.90, 1.10)
        pts[..., 1] *= rng.uniform(0.90, 1.10)
        pts[..., 2] *= rng.uniform(0.82, 1.18)
        # Ruido de detección.
        ruido = np.array(
            [rng.gauss(0, 0.005), rng.gauss(0, 0.005), rng.gauss(0, 0.009)],
            dtype=np.float32,
        )
        pts += ruido
        pts[~presente] = 0
        salida[:, mano] = pts.reshape(len(salida), -1)

    # Pérdidas puntuales de detección (simulan cuadros sin mano).
    if rng.random() < 0.35:
        for _ in range(rng.randint(1, 4)):
            i = rng.randrange(len(salida))
            if rng.random() < 0.5:
                salida[i, :63] = 0
            else:
                salida[i, 63:] = 0
    return salida


# ---------------------------------------------------------------------------
# Entrenamiento
# ---------------------------------------------------------------------------
def fijar_semilla(semilla: int):
    random.seed(semilla)
    np.random.seed(semilla)
    torch.manual_seed(semilla)
    torch.cuda.manual_seed_all(semilla)


def cargar_videos(ruta: Path):
    datos = json.loads(ruta.read_text(encoding="utf-8"))
    videos = []
    descartados = 0
    for registro in datos:
        if registro.get("error") or not registro.get("frames"):
            descartados += 1
            continue
        frames = np.asarray([f["v"] for f in registro["frames"]], dtype=np.float32)
        if frames.ndim != 2 or frames.shape[1] < 126:
            descartados += 1
            continue
        recortado = recortar(frames[:, :126])
        if recortado is None:
            descartados += 1
            continue
        videos.append(
            {
                "clave": f"{registro['label']}/{registro['archivo']}",
                "clase": registro["label"],
                "frames": recortado,
                "ancho": registro.get("ancho"),
                "alto": registro.get("alto"),
            }
        )
    return videos, descartados


def asignar_pliegues(videos, n_pliegues: int, semilla: int = 42):
    rng = random.Random(semilla)
    por_clase = defaultdict(list)
    for video in videos:
        por_clase[video["clase"]].append(video)
    for clase, lista in por_clase.items():
        rng.shuffle(lista)
        for i, video in enumerate(lista):
            video["pliegue"] = i % n_pliegues
    return por_clase


def crear_muestras(videos, aumentar_datos: bool, rng: random.Random | None, por_video: int = 3):
    xs, ys, claves = [], [], []
    for video in videos:
        trozos = ventanas(video["frames"], por_video)
        for trozo in trozos:
            seq = aumentar(trozo, rng) if aumentar_datos else trozo
            xs.append(preparar(seq))
            ys.append(video["clase"])
            claves.append(video["clave"])
    return np.stack(xs), ys, claves


@torch.no_grad()
def predecir(redes, x: np.ndarray, dispositivo, batch: int = 256) -> np.ndarray:
    """Promedia las probabilidades de todas las redes del ensemble."""
    acumulado = None
    for red in redes:
        red.eval()
        salidas = []
        for i in range(0, len(x), batch):
            xb = torch.from_numpy(x[i:i + batch]).to(dispositivo)
            logits = red(xb).float()
            salidas.append(torch.softmax(logits, dim=1).cpu().numpy())
        p = np.concatenate(salidas)
        acumulado = p if acumulado is None else acumulado + p
    return acumulado / max(len(redes), 1)


def metricas(p, y, clases):
    orden = np.argsort(-p, axis=1)
    aciertos1 = float(np.mean([clases[i] == c for i, c in zip(orden[:, 0], y)]))
    aciertos5 = float(np.mean([c in [clases[j] for j in orden[i, :5]] for i, c in enumerate(y)]))
    recall = {}
    confusion = defaultdict(Counter)
    for i, verdad in enumerate(y):
        pred = clases[orden[i, 0]]
        recall.setdefault(verdad, [0, 0])
        recall[verdad][1] += 1
        if pred == verdad:
            recall[verdad][0] += 1
        if pred != verdad:
            confusion[verdad][pred] += 1
    recall = {c: v[0] / max(v[1], 1) for c, v in sorted(recall.items())}
    return aciertos1, aciertos5, recall, {c: dict(v.most_common(5)) for c, v in confusion.items()}


def elegir_umbral(p, y, clases):
    """Umbral y margen que maximizan precisión con buena cobertura."""
    orden = np.argsort(-p, axis=1)
    maxp = p[np.arange(len(p)), orden[:, 0]]
    seg = p[np.arange(len(p)), orden[:, 1]] if p.shape[1] > 1 else np.zeros(len(p))
    correcto = np.array([clases[i] == c for i, c in zip(orden[:, 0], y)])
    margen = maxp - seg
    mejor = (0.0, 0.0, -1.0, 0.0, 0.0)
    for umbral in np.arange(0.25, 0.96, 0.02):
        for m in np.arange(0.0, 0.36, 0.02):
            aceptado = (maxp >= umbral) & (margen >= m)
            if aceptado.sum() < 3:
                continue
            precision = float(correcto[aceptado].mean())
            cobertura = float(aceptado.mean())
            if precision >= 0.90:
                puntaje = cobertura
            else:
                puntaje = 2 * precision * cobertura / max(precision + cobertura, 1e-6) - 1.0
            if puntaje > mejor[2]:
                mejor = (float(umbral), float(m), puntaje, precision, cobertura)
    return mejor


def principal():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datos", default="reports/wlasl_landmarks_v2.json")
    ap.add_argument("--salida", default="models/asl_palabras_videos.pt")
    ap.add_argument("--reporte", default="reports/palabras_videos.json")
    ap.add_argument("--epocas", type=int, default=110)
    ap.add_argument("--pliegues", type=int, default=4)
    ap.add_argument("--batch", type=int, default=48)
    ap.add_argument("--por-video", type=int, default=3)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--mixup", type=float, default=0.2)
    args = ap.parse_args()

    ruta = RAIZ / args.datos
    if not ruta.exists():
        raise SystemExit(
            f"No existe {ruta}. Ejecuta antes tools/extraer_palabras_videos.py"
        )
    videos, descartados = cargar_videos(ruta)
    print(f"videos utilizables: {len(videos)} · descartados: {descartados}")
    if len(videos) < 20:
        raise SystemExit("Muy pocos videos con manos detectadas.")

    clases = sorted({v["clase"] for v in videos})
    print(f"clases ({len(clases)}): {', '.join(clases)}")
    conteo = Counter(v["clase"] for v in videos)
    print("videos por clase:", dict(sorted(conteo.items())))
    minimo = min(conteo.values())
    n_pliegues = max(2, min(args.pliegues, minimo))
    print("pliegues:", n_pliegues)
    asignar_pliegues(videos, n_pliegues)

    dispositivo = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("dispositivo:", dispositivo)
    redes, oof_p, oof_y, oof_claves = [], {}, {}, {}
    historial = []
    for pliegue in range(n_pliegues):
        train = [v for v in videos if v["pliegue"] != pliegue]
        test = [v for v in videos if v["pliegue"] == pliegue]
        print(
            f"\n--- pliegue {pliegue + 1}/{n_pliegues}: "
            f"train {len(train)} videos · test {len(test)} videos"
        )
        rng = random.Random(1000 + pliegue)
        fijar_semilla(42 + pliegue)
        x_train, y_train, _ = crear_muestras(train, True, rng, args.por_video)
        x_test, y_test, claves_test = crear_muestras(test, False, None, args.por_video)
        if len(x_train) == 0 or len(x_test) == 0:
            print("  pliegue vacío; se omite")
            continue
        clases_idx = {c: i for i, c in enumerate(clases)}
        y_train_idx = np.array([clases_idx[c] for c in y_train])
        y_test_idx = np.array([clases_idx[c] for c in y_test])
        conteo_train = Counter(y_train)
        pesos = torch.tensor(
            [
                (len(y_train) / (len(clases) * max(conteo_train.get(c, 1), 1))) ** 0.75
                for c in clases
            ],
            dtype=torch.float32,
            device=dispositivo,
        )
        red = _red(len(clases)).to(dispositivo)
        criterio = nn.CrossEntropyLoss(weight=pesos, label_smoothing=0.1)
        optimo = torch.optim.AdamW(red.parameters(), lr=args.lr, weight_decay=2e-3)
        plan = torch.optim.lr_scheduler.CosineAnnealingLR(optimo, T_max=args.epocas)
        for epoca in range(1, args.epocas + 1):
            red.train()
            x_aug, y_aug, _ = crear_muestras(train, True, rng, args.por_video)
            y_aug_idx = np.array([clases_idx[c] for c in y_aug])
            perm = np.random.permutation(len(x_aug))
            perdida_total, aciertos, total = 0.0, 0, 0
            for i in range(0, len(perm), args.batch):
                idx = perm[i:i + args.batch]
                xb = torch.from_numpy(x_aug[idx]).to(dispositivo)
                yb = torch.from_numpy(y_aug_idx[idx]).to(dispositivo)
                optimo.zero_grad()
                if args.mixup > 0 and random.random() < 0.5:
                    # Mezcla dos secuencias del lote: regulariza fuerte con
                    # pocos videos por palabra.
                    lam = float(np.random.beta(args.mixup, args.mixup))
                    barajado = torch.randperm(len(xb), device=xb.device)
                    xb_mezcla = lam * xb + (1.0 - lam) * xb[barajado]
                    logits = red(xb_mezcla)
                    perdida = (
                        lam * criterio(logits, yb)
                        + (1.0 - lam) * criterio(logits, yb[barajado])
                    )
                else:
                    logits = red(xb)
                    perdida = criterio(logits, yb)
                perdida.backward()
                torch.nn.utils.clip_grad_norm_(red.parameters(), 5.0)
                optimo.step()
                perdida_total += float(perdida.detach()) * len(idx)
                aciertos += int((logits.argmax(1) == yb).sum())
                total += len(idx)
            plan.step()
            if epoca % 10 == 0 or epoca == 1:
                p = predecir([red], x_test, dispositivo)
                acc1, acc5, _, _ = metricas(p, y_test, clases)
                print(
                    f"  época {epoca:3d} pérdida={perdida_total / max(total,1):.3f} "
                    f"train={aciertos / max(total,1):.3f} test-video={acc1:.3f} top5={acc5:.3f}"
                )
                historial.append(
                    {"pliegue": pliegue + 1, "epoca": epoca,
                     "perdida": perdida_total / max(total, 1),
                     "train": aciertos / max(total, 1),
                     "test": acc1, "top5": acc5}
                )
        redes.append(red)
        p = predecir([red], x_test, dispositivo)
        # Agrega por video: promedia las ventanas del mismo video.
        for i, clave in enumerate(claves_test):
            oof_p.setdefault(clave, []).append(p[i])
            oof_y[clave] = y_test[i]
            oof_claves[clave] = y_test[i]

    if not redes:
        raise SystemExit("No se entrenó ningún pliegue.")

    # Evaluación out-of-fold a nivel de video.
    p_video, y_video = [], []
    for clave, lista in oof_p.items():
        p_video.append(np.mean(lista, axis=0))
        y_video.append(oof_y[clave])
    p_video = np.stack(p_video)
    y_video = np.asarray(y_video)
    acc1, acc5, recall, confusion = metricas(p_video, y_video, clases)
    validas = [c for c in clases if c.lower() in PALABRAS_ES]
    indices_validas = [clases.index(c) for c in validas]
    p_validas = p_video[:, indices_validas]
    orden_validas = np.argsort(-p_validas, axis=1)
    predicha_valida = np.asarray(validas)[orden_validas[:, 0]]
    conocidas = np.isin(y_video, validas)
    acc1_valida = float(np.mean(predicha_valida[conocidas] == y_video[conocidas]))
    top5_valida = float(np.mean([
        y_video[i] in np.asarray(validas)[orden_validas[i, :5]]
        for i in range(len(y_video)) if conocidas[i]
    ]))
    print(f"\nOOF (todas las clases): top1={acc1:.3f} top5={acc5:.3f}")
    print(
        f"OOF (solo palabras de la app, n={int(conocidas.sum())}): "
        f"top1={acc1_valida:.3f} top5={top5_valida:.3f}"
    )

    # Umbral/margen iniciales; tools/calibrar_palabras_videos.py los afina con
    # TTA y los guarda en el checkpoint.
    umbral, margen, precision, cobertura, falsos = 0.5, 0.0, None, None, None
    try:
        from tools.calibrar_palabras_videos import ajustar

        elegido, _ = ajustar(p_video, y_video, clases, validas, 0.08, 0.90)
        umbral = float(elegido["umbral"])
        margen = float(elegido["margen"])
        precision = float(elegido["precision"])
        cobertura = float(elegido["cobertura"])
        falsos = float(elegido["fp_desconocidas"])
        print(
            f"umbral={umbral:.2f} margen={margen:.2f} · "
            f"precisión={precision:.3f} cobertura={cobertura:.3f} "
            f"falsos ajenos={falsos:.3f}"
        )
    except Exception as exc:
        print("no se pudo calibrar en el entrenamiento:", exc)

    desconocidas = []

    salida = RAIZ / args.salida
    salida.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "clases": clases,
            "clases_validas": validas,
            "estados": [r.state_dict() for r in redes],
            "arquitectura": "cnn_bigru_atencion_ligera",
            "largo": LARGO,
            "dim_entrada": DIM_ENTRADA,
            "con_velocidad": True,
            "normalizacion": "muneca + escala nudillo medio + velocidad",
            "umbral": umbral,
            "margen": margen,
            "exactitud_oof": float(acc1),
            "top5_oof": float(acc5),
            "exactitud_oof_valida": float(acc1_valida),
            "top5_oof_valida": float(top5_valida),
            "cobertura_calibrada": cobertura,
            "precision_calibrada": precision,
            "falsos_positivos_desconocidas": falsos,
            "pliegues": len(redes),
            "epocas": args.epocas,
            "mixup": args.mixup,
            "fecha": time.strftime("%Y-%m-%d %H:%M"),
            "fuente": "WLASL (Voxel51/WLASL) — landmarks MediaPipe",
            "videos": len(videos),
        },
        salida,
    )
    reporte = {
        "modelo": "cnn_bigru_atencion_ligera (ensemble)",
        "fuente": "WLASL (Voxel51/WLASL)",
        "videos_utilizables": len(videos),
        "videos_descartados": descartados,
        "clases": len(clases),
        "clases_validas": len(validas),
        "videos_por_clase": dict(sorted(conteo.items())),
        "pliegues": len(redes),
        "oof_top1": acc1,
        "oof_top5": acc5,
        "oof_top1_validas": acc1_valida,
        "oof_top5_validas": top5_valida,
        "umbral": umbral,
        "margen": margen,
        "precision_umbral": precision,
        "cobertura_umbral": cobertura,
        "falsos_positivos_desconocidas": falsos,
        "recall_por_clase": recall,
        "confusiones": confusion,
        "historial": historial,
    }
    (RAIZ / args.reporte).write_text(
        json.dumps(reporte, ensure_ascii=False, indent=1), encoding="utf-8"
    )
    print("guardado:", salida)
    print("reporte:", RAIZ / args.reporte)


if __name__ == "__main__":
    principal()
