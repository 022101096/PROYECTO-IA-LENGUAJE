"""Entrena el clasificador de letras a partir de landmarks de la mano.

Entrena un *ensemble* de varias semillas. Cada red guarda su mejor época según
la validación y la predicción final promedia las probabilidades de todas, con
TTA ligera (igual que en vivo). El reporte incluye exactitud top-1/top-3 del
ensemble y recall por letra sobre el conjunto de test.

Uso:
    python tools/entrenar_letras_manos.py --datos reports/letras_landmarks_full2.json
    python tools/entrenar_letras_manos.py --semillas 3 --epocas 220
"""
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
sys.path.insert(0, str(RAIZ))
from src.letras_manos import normalizar_mano, _red, _variantes  # noqa: E402


def fijar_semilla(s=42):
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)
    torch.cuda.manual_seed_all(s)


def aumentar(landmarks, rng):
    pts = np.asarray(landmarks, dtype=np.float32).reshape(21, 3).copy()
    if not np.any(pts):
        return pts.reshape(-1)
    pts = pts - pts[0]
    escala = float(np.linalg.norm(pts[9, :2])) or 1.0
    pts = pts / escala
    angulo = np.deg2rad(rng.uniform(-12, 12))
    c, s = np.cos(angulo), np.sin(angulo)
    x, y = pts[:, 0].copy(), pts[:, 1].copy()
    pts[:, 0] = c * x - s * y
    pts[:, 1] = s * x + c * y
    pts *= rng.uniform(0.90, 1.10)
    # Variación leve de la relación de aspecto: simula cámaras con distinta
    # proporción y pequeños errores al corregir el encuadre.
    pts[:, 0] *= rng.uniform(0.92, 1.08)
    pts[:, 2] *= rng.uniform(0.85, 1.15)
    pts[:, 0] += np.array([rng.gauss(0, 0.006) for _ in range(21)], dtype=np.float32)
    pts[:, 1] += np.array([rng.gauss(0, 0.006) for _ in range(21)], dtype=np.float32)
    pts[:, 2] += np.array([rng.gauss(0, 0.010) for _ in range(21)], dtype=np.float32)
    return normalizar_mano(pts)


def cargar(datos):
    por_clase = defaultdict(list)
    for muestra in datos:
        clase = muestra.get("clase")
        split = muestra.get("split")
        puntos = muestra.get("landmarks")
        if not clase or not puntos or split not in ("train", "test"):
            continue
        por_clase[clase].append((split, puntos))
    return por_clase


def dividir(por_clase, semilla=42):
    rng = random.Random(semilla)
    train, val, test = [], [], []
    for clase, muestras in sorted(por_clase.items()):
        tr = [m for s, m in muestras if s == "train"]
        te = [m for s, m in muestras if s == "test"]
        rng.shuffle(tr)
        corte = max(1, int(len(tr) * 0.85)) if len(tr) >= 3 else len(tr)
        for puntos in tr[:corte]:
            train.append((clase, puntos))
        for puntos in tr[corte:]:
            val.append((clase, puntos))
        for puntos in te:
            test.append((clase, puntos))
    return train, val, test


def tensor_muestras(muestras, clases, aumentar_datos=False, rng=None):
    xs, ys = [], []
    for clase, puntos in muestras:
        if clase not in clases:
            continue
        if aumentar_datos:
            vector = aumentar(puntos, rng)
        else:
            vector = normalizar_mano(puntos)
        xs.append(vector)
        ys.append(clases.index(clase))
    return torch.from_numpy(np.stack(xs)), torch.tensor(ys, dtype=torch.long)


@torch.no_grad()
def probabilidades(redes, x, dispositivo):
    """Promedia las probabilidades de todas las redes."""
    acumulado = None
    for red in redes:
        red.eval()
        salidas = []
        for i in range(0, len(x), 512):
            logits = red(x[i:i + 512].to(dispositivo)).float()
            logits = logits - logits.max(dim=1, keepdim=True).values
            salidas.append(torch.softmax(logits, dim=1).cpu())
        p = torch.cat(salidas)
        acumulado = p if acumulado is None else acumulado + p
    return (acumulado / max(len(redes), 1)).numpy()


def exactitudes(p, y):
    orden = np.argsort(-p, axis=1)
    y = np.asarray(y)
    top1 = float(np.mean(orden[:, 0] == y))
    top3 = float(np.mean([y[i] in orden[i, :3] for i in range(len(y))]))
    return top1, top3, orden


def evaluar(redes, x, y, dispositivo):
    p = probabilidades(redes, x, dispositivo)
    top1, top3, _ = exactitudes(p, y)
    return top1, top3


def tensor_tta(muestras, clases):
    """Expande cada muestra en sus variantes TTA (rotaciones y escalas)."""
    xs, ys, indices = [], [], []
    for j, (clase, puntos) in enumerate(muestras):
        if clase not in clases:
            continue
        pts = np.asarray(puntos, dtype=np.float32).reshape(21, 3)
        for variante in _variantes(pts):
            xs.append(normalizar_mano(variante))
            ys.append(clases.index(clase))
            indices.append(j)
    return (
        torch.from_numpy(np.stack(xs)),
        torch.tensor(ys, dtype=torch.long),
        np.asarray(indices),
    )


def evaluar_tta(redes, muestras, clases, dispositivo):
    """Exactitud del ensemble con TTA; las variantes de una muestra se promedian."""
    x, _, indices = tensor_tta(muestras, clases)
    p = probabilidades(redes, x, dispositivo)
    p_muestra = np.stack(
        [p[indices == j].mean(axis=0) for j in range(len(muestras))]
    )
    y_muestra = np.asarray([clases.index(clase) for clase, _ in muestras])
    return p_muestra, y_muestra


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datos", default="reports/letras_landmarks_full2.json")
    ap.add_argument("--salida", default="models/letras_manos.pt")
    ap.add_argument("--reporte", default="reports/letras_manos_final.json")
    ap.add_argument("--epocas", type=int, default=220)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--semillas", type=int, default=3)
    ap.add_argument("--semilla-base", type=int, default=42)
    args = ap.parse_args()

    ruta = RAIZ / args.datos
    if not ruta.exists():
        raise SystemExit(f"No existe {ruta}.")
    datos = json.loads(ruta.read_text(encoding="utf-8"))
    por_clase = cargar(datos)
    if not por_clase:
        raise SystemExit("No hay muestras válidas.")
    clases = sorted(por_clase)
    train, val, test = dividir(por_clase)
    print(f"clases ({len(clases)}): {clases}")
    print(f"train={len(train)} val={len(val)} test={len(test)}")
    print("por clase train/test:", {
        c: (sum(1 for x in train if x[0] == c), sum(1 for x in test if x[0] == c))
        for c in clases
    })

    x_train, y_train = tensor_muestras(train, clases)
    x_val, y_val = tensor_muestras(val, clases)
    x_test, y_test = tensor_muestras(test, clases)
    if len(x_val) == 0:
        x_val, y_val = x_train, y_train
    print(f"tensores: train={tuple(x_train.shape)} val={tuple(x_val.shape)} test={tuple(x_test.shape)}")

    dispositivo = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    conteo = Counter(c for c, _ in train)
    pesos = torch.tensor(
        [len(train) / (len(clases) * max(conteo.get(c, 1), 1)) for c in clases],
        dtype=torch.float32,
        device=dispositivo,
    )
    criterio = nn.CrossEntropyLoss(weight=pesos, label_smoothing=0.05)

    redes, semillas = [], []
    for s in range(args.semillas):
        semilla = args.semilla_base + s
        semillas.append(semilla)
        fijar_semilla(semilla)
        rng = random.Random(1000 + semilla)
        red = _red(len(clases), int(x_train.shape[1])).to(dispositivo)
        optimo = torch.optim.AdamW(red.parameters(), lr=2e-3, weight_decay=1e-4)
        plan = torch.optim.lr_scheduler.CosineAnnealingLR(optimo, T_max=args.epocas)
        mejor = (-1.0, None, -1)
        inicio = time.time()
        print(f"\n=== semilla {semilla} ({s + 1}/{args.semillas}) ===")
        for epoca in range(1, args.epocas + 1):
            red.train()
            # Cada época ve una versión aumentada distinta de cada ejemplo.
            x_aug, y_aug = tensor_muestras(train, clases, True, rng)
            perm = torch.randperm(len(x_aug))
            total, aciertos = 0, 0
            for i in range(0, len(x_aug), args.batch):
                idx = perm[i:i + args.batch]
                xb = x_aug[idx].to(dispositivo)
                yb = y_aug[idx].to(dispositivo)
                optimo.zero_grad()
                logits = red(xb)
                perdida = criterio(logits, yb)
                perdida.backward()
                optimo.step()
                aciertos += (logits.argmax(1) == yb).sum().item()
                total += len(yb)
            plan.step()
            acc_val, acc3_val = evaluar([red], x_val, y_val, dispositivo)
            if acc_val > mejor[0]:
                mejor = (
                    acc_val,
                    {k: v.detach().clone() for k, v in red.state_dict().items()},
                    epoca,
                )
            if epoca % 40 == 0 or epoca == 1:
                print(
                    f"época {epoca:3d} train={aciertos / max(total,1):.3f} "
                    f"val={acc_val:.3f} top3={acc3_val:.3f}"
                )
        if mejor[1] is not None:
            red.load_state_dict(mejor[1])
        red.eval()
        acc_test, acc3_test = evaluar([red], x_test, y_test, dispositivo)
        print(
            f"MEJOR VAL: época {mejor[2]} acc={mejor[0]:.3f} · "
            f"TEST top1={acc_test:.3f} top3={acc3_test:.3f} "
            f"({time.time() - inicio:.0f} s)"
        )
        redes.append(red)

    # Ensemble (promedio de probabilidades) sin y con TTA.
    acc_sin_tta, top3_sin_tta = evaluar(redes, x_test, y_test, dispositivo)
    p_tta, y_tta = evaluar_tta(redes, test, clases, dispositivo)
    acc_tta, top3_tta, orden = exactitudes(p_tta, y_tta)
    print(
        f"\nENSEMBLE ({len(redes)} semillas): "
        f"sin TTA top1={acc_sin_tta:.3f} top3={top3_sin_tta:.3f} · "
        f"con TTA top1={acc_tta:.3f} top3={top3_tta:.3f}"
    )

    pred = orden[:, 0]
    recall, errores = {}, {}
    for i, clase in enumerate(clases):
        mascara = y_tta == i
        if mascara.sum() == 0:
            continue
        recall[clase] = round(float(np.mean(pred[mascara] == i)), 3)
        fallos = Counter(clases[j] for j in pred[mascara] if j != i)
        if fallos:
            errores[clase] = dict(fallos.most_common(5))
    print("recall por clase:")
    for clase, valor in recall.items():
        print(f"  {clase:5s} n={int((y_tta == clases.index(clase)).sum()):3d} recall={valor:.3f}")

    salida = RAIZ / args.salida
    salida.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "clases": clases,
            "estado": redes[0].state_dict(),      # compatibilidad
            "estados": [r.state_dict() for r in redes],
            "dim_entrada": int(x_train.shape[1]),
            "exactitud": float(acc_tta),
            "exactitud_top3": float(top3_tta),
            "exactitud_sin_tta": float(acc_sin_tta),
            "semillas": semillas,
            "epochs": args.epocas,
            "fuente": args.datos,
            "normalizacion": "muneca + escala nudillo medio + geometricas + TTA",
            "fecha": time.strftime("%Y-%m-%d %H:%M"),
        },
        salida,
    )
    reporte = {
        "modelo": "landmarks MediaPipe (21 puntos) + caracteristicas geometricas + TTA",
        "ensemble": len(redes),
        "semillas": semillas,
        "muestras_train": len(train),
        "muestras_test": len(test),
        "clases": len(clases),
        "top1": float(acc_tta),
        "top3": float(top3_tta),
        "top1_sin_tta": float(acc_sin_tta),
        "recall_por_clase": recall,
        "errores_principales": errores,
    }
    (RAIZ / args.reporte).write_text(
        json.dumps(reporte, ensure_ascii=False, indent=1), encoding="utf-8"
    )
    print("guardado:", salida)
    print("reporte:", RAIZ / args.reporte)


if __name__ == "__main__":
    main()
