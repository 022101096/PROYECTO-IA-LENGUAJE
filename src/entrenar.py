"""Fase 4 de CRISP-DM: modelado (entrenamiento con transfer learning).

Modos:
  online  (por defecto para el ViT): cada época pasa las imágenes con aumento de datos por el backbone
          congelado y entrena solo la cabeza.
  cache   (rápido, para la comparación con ResNet50): extrae una vez las características de todas las
          imágenes y entrena la cabeza sobre ellas, sin aumento de datos.

Uso:  python -m src.entrenar --backbone vit
      python -m src.entrenar --backbone resnet50 --modo cache
"""
import argparse
import json
import math
import os
import random
import time

import numpy as np
import pandas as pd
import torch
from torch import nn

from . import config
from .datos import cargadores
from .modelo import (
    construir_backbone,
    construir_cabeza,
    contar_parametros,
    guardar_cabeza,
)


def guardar_estado(datos):
    ruta = config.REPORTES / "entrenamiento_estado.json"
    ruta.parent.mkdir(parents=True, exist_ok=True)
    temporal = ruta.with_suffix(".tmp")
    with open(temporal, "w", encoding="utf-8") as fp:
        json.dump(datos, fp, ensure_ascii=False, indent=2)
    os.replace(temporal, ruta)


def fijar_semilla(s=config.SEMILLA):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)


def dispositivo_disponible():
    if torch.cuda.is_available():
        torch.backends.cudnn.benchmark = True
        return torch.device("cuda")
    print("AVISO: no se detectó GPU con CUDA; el entrenamiento en CPU será muy lento.")
    return torch.device("cpu")


def _autocast(disp):
    return torch.autocast(device_type="cuda", dtype=torch.float16) if disp.type == "cuda" else torch.autocast(device_type="cpu", enabled=False)


@torch.no_grad()
def extraer(backbone, x, disp):
    with _autocast(disp):
        return backbone(x.to(disp, non_blocking=True)).float()


def _programador(opt, pasos_totales, calentamiento):
    def f(paso):
        if paso < calentamiento:
            return (paso + 1) / calentamiento
        prog = (paso - calentamiento) / max(1, pasos_totales - calentamiento)
        return 0.5 * (1 + math.cos(math.pi * prog))
    return torch.optim.lr_scheduler.LambdaLR(opt, f)


def _evaluar_cabeza(cabeza, lotes, criterio):
    cabeza.eval(); perdida = aciertos = total = 0
    with torch.no_grad():
        for f, y in lotes:
            logits = cabeza(f)
            perdida += criterio(logits, y).item() * len(y)
            aciertos += (logits.argmax(1) == y).sum().item(); total += len(y)
    return perdida / total, aciertos / total


@torch.no_grad()
def _evaluar_clasificador(backbone, cabeza, lotes, criterio, disp):
    backbone.eval(); cabeza.eval()
    perdida = aciertos = total = 0
    for x, y in lotes:
        y = y.to(disp, non_blocking=True)
        with _autocast(disp):
            logits = cabeza(backbone(x.to(disp, non_blocking=True)))
        perdida += criterio(logits.float(), y).item() * len(y)
        aciertos += (logits.argmax(1) == y).sum().item()
        total += len(y)
    return perdida / total, aciertos / total


def afinar_vit(epocas=4, batch=16, workers=config.NUM_WORKERS, bloques=2, paciencia=2,
               lr_backbone=1e-5, lr_cabeza=1e-4):
    """Reanuda desde el mejor checkpoint y ajusta los últimos bloques usando solo train/val."""
    if epocas < 1 or batch < 1 or bloques < 1:
        raise ValueError("Épocas, batch y bloques deben ser positivos.")
    fijar_semilla(); config.asegurar_carpetas()
    ruta_checkpoint = config.ruta_checkpoint("vit")
    if not ruta_checkpoint.is_file():
        raise FileNotFoundError(f"No existe el checkpoint para reanudar: {ruta_checkpoint}")

    ck = torch.load(ruta_checkpoint, map_location="cpu", weights_only=True)
    if ck.get("backbone") != "vit" or ck.get("clases") != config.CLASES:
        raise ValueError("El checkpoint no corresponde al clasificador ViT de las 29 clases actuales.")

    disp = dispositivo_disponible()
    gpu = torch.cuda.get_device_name(0) if disp.type == "cuda" else "cpu"
    backbone = construir_backbone("vit").to(disp)
    if "backbone_state" in ck:
        backbone.load_state_dict(ck["backbone_state"])
    cabeza = construir_cabeza(ck["dim"], len(ck["clases"])).to(disp)
    cabeza.load_state_dict(ck["cabeza"])

    for parametro in backbone.parameters():
        parametro.requires_grad = False
    capas = backbone.vit.encoder.layer
    if bloques > len(capas):
        raise ValueError(f"Se solicitaron {bloques} bloques, pero el ViT solo tiene {len(capas)}.")
    for capa in capas[-bloques:]:
        for parametro in capa.parameters():
            parametro.requires_grad = True
    for parametro in backbone.vit.layernorm.parameters():
        parametro.requires_grad = True

    dl = cargadores("vit", batch=batch, workers=workers, aumentar=True)
    df_manifest = pd.read_csv(config.DATA_PROC / "manifiesto.csv")
    muestras = {nombre: int(len(loader.dataset)) for nombre, loader in dl.items()}
    muestras_por_fuente = {}
    if "fuente" in df_manifest:
        for (fuente, conjunto), cantidad in df_manifest.groupby(
            ["fuente", "conjunto"]
        ).size().items():
            muestras_por_fuente.setdefault(str(fuente), {})[str(conjunto)] = int(cantidad)
    guardar_estado({
        "estado": "validando", "backbone": "vit", "modo": "afinamiento",
        "epocas": epocas, "epoca": 0, "paso": 0,
        "pasos_epoca": len(dl["train"]), "gpu": gpu,
        "muestras": muestras, "muestras_por_fuente": muestras_por_fuente,
        "preprocesamiento": ck.get("extra", {}).get("preprocesamiento", "sin MediaPipe"),
        "historial": [],
    })
    criterio = nn.CrossEntropyLoss(label_smoothing=config.LABEL_SMOOTHING)
    inicio = time.time()
    val_perdida_base, val_base = _evaluar_clasificador(
        backbone, cabeza, dl["val"], criterio, disp
    )
    mejor = val_base
    params_backbone = [p for p in backbone.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(
        [
            {"params": params_backbone, "lr": lr_backbone},
            {"params": cabeza.parameters(), "lr": lr_cabeza},
        ],
        weight_decay=config.WEIGHT_DECAY,
    )
    pasos_epoca = len(dl["train"])
    sched = _programador(
        opt, pasos_epoca * epocas, calentamiento=min(200, pasos_epoca)
    )
    scaler = torch.amp.GradScaler("cuda", enabled=disp.type == "cuda")
    historial = []
    sin_mejora = 0
    temporal_checkpoint = ruta_checkpoint.with_name("asl_vit_cabeza_candidato.pt")
    guardar_estado({
        "estado": "entrenando", "backbone": "vit", "modo": "afinamiento",
        "epocas": epocas, "epoca": 0, "paso": 0, "pasos_epoca": pasos_epoca,
        "perdida_train": None, "exactitud_train": None,
        "exactitud_val": val_base, "perdida_val": val_perdida_base,
        "exactitud_val_base": val_base, "gpu": gpu,
        "preprocesamiento": ck.get("extra", {}).get("preprocesamiento", "sin MediaPipe"),
        "bloques_descongelados": bloques, "historial": historial,
        "muestras": muestras, "muestras_por_fuente": muestras_por_fuente,
    })
    print(
        f"Afinamiento ViT: {bloques} bloques | batch {batch} | "
        f"validación inicial {val_base:.4f} | GPU {gpu}",
        flush=True,
    )

    for ep in range(1, epocas + 1):
        backbone.train(); cabeza.train()
        t0 = time.time()
        perdida = aciertos = total = 0
        for paso, (x, y) in enumerate(dl["train"], 1):
            x = x.to(disp, non_blocking=True)
            y = y.to(disp, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with _autocast(disp):
                logits = cabeza(backbone(x))
                loss = criterio(logits.float(), y)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(
                params_backbone + list(cabeza.parameters()), max_norm=1.0
            )
            scaler.step(opt); scaler.update(); sched.step()
            perdida += loss.item() * len(y)
            aciertos += (logits.detach().argmax(1) == y).sum().item()
            total += len(y)

            if paso % max(1, pasos_epoca // 50) == 0 or paso == pasos_epoca:
                guardar_estado({
                    "estado": "entrenando", "backbone": "vit", "modo": "afinamiento",
                    "epocas": epocas, "epoca": ep, "paso": paso,
                    "pasos_epoca": pasos_epoca, "perdida_train": perdida / total,
                    "exactitud_train": aciertos / total,
                    "exactitud_val": historial[-1]["exactitud_val"] if historial else val_base,
                    "gpu": gpu, "bloques_descongelados": bloques,
                    "preprocesamiento": ck.get("extra", {}).get(
                        "preprocesamiento", "sin MediaPipe"
                    ),
                    "historial": historial, "muestras": muestras,
                    "muestras_por_fuente": muestras_por_fuente,
                })

        vl, va = _evaluar_clasificador(backbone, cabeza, dl["val"], criterio, disp)
        fila = {
            "epoca": ep, "perdida_train": perdida / total,
            "exactitud_train": aciertos / total, "perdida_val": vl,
            "exactitud_val": va, "segundos": time.time() - t0,
        }
        historial.append(fila)
        mejorado = va > mejor
        if mejorado:
            mejor = va
            guardar_cabeza(
                cabeza, "vit", backbone.dim,
                extra={
                    "epoca": ep, "exactitud_val": va, "modo": "afinamiento",
                    "bloques_descongelados": bloques,
                    "preprocesamiento": ck.get("extra", {}).get(
                        "preprocesamiento", "sin MediaPipe"
                    ),
                },
                ruta=temporal_checkpoint,
                backbone_state=backbone.state_dict(),
            )
            os.replace(temporal_checkpoint, ruta_checkpoint)
            sin_mejora = 0
        else:
            sin_mejora += 1
        guardar_estado({
            "estado": "validando", "backbone": "vit", "modo": "afinamiento",
            "epocas": epocas, "epoca": ep, "paso": pasos_epoca,
            "pasos_epoca": pasos_epoca, "perdida_train": fila["perdida_train"],
            "exactitud_train": fila["exactitud_train"], "perdida_val": vl,
            "exactitud_val": va, "exactitud_val_base": val_base,
            "mejor_exactitud_val": mejor, "gpu": gpu,
            "bloques_descongelados": bloques, "historial": historial,
            "muestras": muestras, "muestras_por_fuente": muestras_por_fuente,
        })
        print(
            f"Afinamiento época {ep}/{epocas}: train {fila['exactitud_train']:.4f} | "
            f"val {va:.4f} | mejor {mejor:.4f}"
            f"{' (checkpoint guardado)' if mejorado else ''}",
            flush=True,
        )
        if sin_mejora >= paciencia:
            print(f"Parada temprana: validación sin mejorar durante {paciencia} épocas.", flush=True)
            break

    resumen = {
        "backbone": "vit", "modo": "afinamiento",
        "epocas_solicitadas": epocas, "epocas_ejecutadas": len(historial),
        "bloques_descongelados": bloques, "batch": batch,
        "lr_backbone": lr_backbone, "lr_cabeza": lr_cabeza,
        "exactitud_val_base": val_base, "mejor_exactitud_val": mejor,
        "mejora_validacion": mejor > val_base,
        "minutos": (time.time() - inicio) / 60,
        "gpu": gpu, "preprocesamiento": ck.get("extra", {}).get(
            "preprocesamiento", "sin MediaPipe"
        ),
        "muestras": muestras, "muestras_por_fuente": muestras_por_fuente,
    }
    pd.DataFrame(historial).to_csv(
        config.TABLAS / "historial_afinamiento_vit.csv", index=False
    )
    with open(config.REPORTES / "entrenamiento_afinamiento_vit.json", "w", encoding="utf-8") as fp:
        json.dump(resumen, fp, ensure_ascii=False, indent=2)
    guardar_estado({
        "estado": "completado", "backbone": "vit", "modo": "afinamiento",
        "epocas": len(historial), "epoca": len(historial), "paso": pasos_epoca,
        "pasos_epoca": pasos_epoca, "gpu": gpu, "resumen": resumen,
        "perdida_train": historial[-1]["perdida_train"],
        "exactitud_train": historial[-1]["exactitud_train"],
        "perdida_val": historial[-1]["perdida_val"],
        "exactitud_val": historial[-1]["exactitud_val"],
        "exactitud_val_base": val_base, "mejor_exactitud_val": mejor,
        "preprocesamiento": resumen["preprocesamiento"], "historial": historial,
        "muestras": muestras, "muestras_por_fuente": muestras_por_fuente,
    })
    print(f"Resumen afinamiento: {json.dumps(resumen, ensure_ascii=False)}", flush=True)
    return pd.DataFrame(historial), resumen


def entrenar(backbone="vit", modo="online", epocas=None, batch=config.BATCH, lr=config.LR, workers=config.NUM_WORKERS):
    fijar_semilla(); config.asegurar_carpetas()
    ruta_manifiesto = config.DATA_PROC / "manifiesto.csv"
    if ruta_manifiesto.exists():
        columnas = pd.read_csv(ruta_manifiesto, nrows=0).columns
        if "preprocesamiento" in columnas:
            modos = pd.read_csv(ruta_manifiesto, usecols=["preprocesamiento"])["preprocesamiento"].dropna().unique()
            preprocesamiento = modos[0] if len(modos) == 1 else "mixto/no especificado"
        else:
            preprocesamiento = "no registrado"
    else:
        preprocesamiento = "desconocido"
    disp = dispositivo_disponible()
    epocas = epocas or (config.EPOCAS if modo == "online" else config.EPOCAS_CACHE)
    gpu = torch.cuda.get_device_name(0) if disp.type == "cuda" else "cpu"
    inicio = time.time()
    guardar_estado({"estado": "cargando_modelo", "backbone": backbone, "modo": modo, "epocas": epocas,
                    "epoca": 0, "paso": 0, "pasos_epoca": 0, "perdida_train": None,
                    "exactitud_train": None, "exactitud_val": None, "gpu": gpu,
                    "preprocesamiento": preprocesamiento, "historial": []})
    print(f"Backbone: {backbone} | modo: {modo} | épocas: {epocas} | dispositivo: {disp}"
          + (f" ({gpu})" if disp.type == "cuda" else ""))

    bb = construir_backbone(backbone).to(disp)
    cabeza = construir_cabeza(bb.dim).to(disp)
    tot_bb, _ = contar_parametros(bb); tot_c, entr_c = contar_parametros(cabeza)
    print(f"Parámetros del backbone (congelados): {tot_bb:,}")
    print(f"Parámetros de la cabeza (entrenables): {entr_c:,}  ->  {100*entr_c/(tot_bb+tot_c):.3f} % del total")

    dl = cargadores(backbone, batch=batch, workers=workers, aumentar=(modo == "online"))
    guardar_estado({"estado": "entrenando", "backbone": backbone, "modo": modo, "epocas": epocas,
                    "epoca": 0, "paso": 0, "pasos_epoca": len(dl["train"]), "perdida_train": None,
                    "exactitud_train": None, "exactitud_val": None, "gpu": gpu,
                    "preprocesamiento": preprocesamiento,
                    "muestras": {k: len(v.dataset) for k, v in dl.items()}, "historial": []})
    criterio = nn.CrossEntropyLoss(label_smoothing=config.LABEL_SMOOTHING)
    opt = torch.optim.AdamW(cabeza.parameters(), lr=lr, weight_decay=config.WEIGHT_DECAY)

    # Validación: características fijas (se calculan una vez)
    t0 = time.time()
    val = [(extraer(bb, x, disp), y.to(disp)) for x, y in dl["val"]]
    print(f"Características de validación extraídas en {time.time()-t0:.0f} s")

    if modo == "cache":
        t0 = time.time()
        feats, ys = [], []
        for x, y in dl["train"]:
            feats.append(extraer(bb, x, disp)); ys.append(y.to(disp))
        F, Y = torch.cat(feats), torch.cat(ys)
        print(f"Características de entrenamiento extraídas en {time.time()-t0:.0f} s: {tuple(F.shape)}")
        pasos_epoca = math.ceil(len(Y) / batch)
    else:
        pasos_epoca = len(dl["train"])
    sched = _programador(opt, pasos_epoca * epocas, calentamiento=min(200, pasos_epoca))

    historial, mejor, t_total = [], -1.0, time.time()
    for ep in range(1, epocas + 1):
        cabeza.train(); t0 = time.time(); perd = acie = tot = 0
        if modo == "cache":
            perm = torch.randperm(len(Y), device=disp)
            iterador = ((F[perm[i:i+batch]], Y[perm[i:i+batch]]) for i in range(0, len(Y), batch))
        else:
            iterador = ((extraer(bb, x, disp), y.to(disp, non_blocking=True)) for x, y in dl["train"])
        for i, (f, y) in enumerate(iterador, 1):
            logits = cabeza(f); loss = criterio(logits, y)
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); sched.step()
            perd += loss.item() * len(y); acie += (logits.argmax(1) == y).sum().item(); tot += len(y)
            if i % max(1, pasos_epoca // 50) == 0 or i == pasos_epoca:
                guardar_estado({"estado": "entrenando", "backbone": backbone, "modo": modo,
                                "epocas": epocas, "epoca": ep, "paso": i, "pasos_epoca": pasos_epoca,
                                "perdida_train": perd / tot, "exactitud_train": acie / tot,
                                "exactitud_val": historial[-1]["exactitud_val"] if historial else None,
                                "perdida_val": historial[-1]["perdida_val"] if historial else None,
                                "gpu": gpu, "preprocesamiento": preprocesamiento, "historial": historial})
            if modo == "online" and i % 200 == 0:
                print(f"   época {ep} paso {i}/{pasos_epoca}  pérdida {perd/tot:.4f}  exactitud {acie/tot:.4f}", flush=True)
        vl, va = _evaluar_cabeza(cabeza, val, criterio)
        fila = {"epoca": ep, "perdida_train": perd / tot, "exactitud_train": acie / tot,
                "perdida_val": vl, "exactitud_val": va, "segundos": time.time() - t0}
        historial.append(fila)
        guardar_estado({"estado": "validando", "backbone": backbone, "modo": modo, "epocas": epocas,
                        "epoca": ep, "paso": pasos_epoca, "pasos_epoca": pasos_epoca,
                        "perdida_train": fila["perdida_train"], "exactitud_train": fila["exactitud_train"],
                        "perdida_val": vl, "exactitud_val": va, "gpu": gpu,
                        "preprocesamiento": preprocesamiento, "historial": historial})
        marca = ""
        if va > mejor:
            mejor = va
            guardar_cabeza(cabeza, backbone, bb.dim, extra={"epoca": ep, "exactitud_val": va, "modo": modo})
            marca = "  <- mejor, guardado"
        print(f"Época {ep}/{epocas}: train {acie/tot:.4f} | val {va:.4f} | pérdida val {vl:.4f} | {fila['segundos']:.0f} s{marca}", flush=True)

    h = pd.DataFrame(historial)
    h.to_csv(config.TABLAS / f"historial_{backbone}.csv", index=False)
    resumen = {"backbone": backbone, "modo": modo, "epocas": epocas, "batch": batch, "lr": lr,
               "mejor_exactitud_val": mejor, "minutos": (time.time() - t_total) / 60,
               "parametros_backbone": tot_bb, "parametros_entrenables": entr_c,
               "preprocesamiento": preprocesamiento,
               "gpu": gpu}
    with open(config.REPORTES / f"entrenamiento_{backbone}.json", "w", encoding="utf-8") as fp:
        json.dump(resumen, fp, ensure_ascii=False, indent=2)
    graficar_historial(h, backbone)
    guardar_estado({"estado": "completado", "backbone": backbone, "modo": modo, "epocas": epocas,
                    "epoca": epocas, "paso": pasos_epoca, "pasos_epoca": pasos_epoca,
                    "perdida_train": historial[-1]["perdida_train"],
                    "exactitud_train": historial[-1]["exactitud_train"],
                    "perdida_val": historial[-1]["perdida_val"],
                    "exactitud_val": historial[-1]["exactitud_val"], "gpu": gpu,
                    "preprocesamiento": preprocesamiento,
                    "muestras": {k: len(v.dataset) for k, v in dl.items()}, "historial": historial,
                    "resumen": resumen, "segundos_total": time.time() - inicio})
    print(f"Mejor exactitud de validación: {mejor:.4f} | tiempo total {resumen['minutos']:.1f} min")
    return h, resumen


def graficar_historial(h, backbone):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
    ax[0].plot(h.epoca, h.perdida_train, "o-", label="Entrenamiento"); ax[0].plot(h.epoca, h.perdida_val, "o-", label="Validación")
    ax[0].set_title("Pérdida"); ax[0].set_xlabel("Época"); ax[0].legend()
    ax[1].plot(h.epoca, h.exactitud_train, "o-", label="Entrenamiento"); ax[1].plot(h.epoca, h.exactitud_val, "o-", label="Validación")
    ax[1].set_title("Exactitud"); ax[1].set_xlabel("Época"); ax[1].legend()
    for a in ax: a.grid(alpha=.3); a.spines[["top", "right"]].set_visible(False)
    plt.suptitle(f"Curvas de entrenamiento ({backbone})"); plt.tight_layout()
    plt.savefig(config.FIGURAS / f"fase4_curvas_{backbone}.png", dpi=150)
    return fig


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--backbone", default="vit", choices=list(config.BACKBONES))
    ap.add_argument("--modo", default=None, choices=["online", "cache"])
    ap.add_argument("--epocas", type=int, default=None)
    ap.add_argument("--batch", type=int, default=None)
    ap.add_argument("--workers", type=int, default=config.NUM_WORKERS)
    ap.add_argument(
        "--afinar", action="store_true",
        help="reanuda el checkpoint ViT y ajusta sus últimos bloques usando train/validación",
    )
    ap.add_argument("--bloques", type=int, default=2)
    ap.add_argument("--lr-backbone", type=float, default=1e-5)
    ap.add_argument("--lr-cabeza", type=float, default=1e-4)
    ap.add_argument("--paciencia", type=int, default=2)
    a = ap.parse_args()
    if a.afinar:
        if a.backbone != "vit":
            ap.error("--afinar solo está disponible para el backbone vit")
        afinar_vit(
            epocas=a.epocas or 4, batch=a.batch or 16,
            workers=a.workers, bloques=a.bloques, paciencia=a.paciencia,
            lr_backbone=a.lr_backbone, lr_cabeza=a.lr_cabeza,
        )
        raise SystemExit(0)
    modo = a.modo or ("online" if a.backbone == "vit" else "cache")
    entrenar(a.backbone, modo, a.epocas, a.batch or config.BATCH, workers=a.workers)
