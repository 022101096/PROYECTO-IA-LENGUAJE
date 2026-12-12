"""Fase 5 de CRISP-DM: evaluación.

- Métricas en el conjunto de prueba (división por bloques): exactitud, precisión, exhaustividad, F1 macro.
- Matriz de confusión, F1 por clase, confusiones más frecuentes y ejemplos mal clasificados.
- Prueba original de Kaggle (28 imágenes) y fotos propias tomadas con la cámara (si existen).
- Latencia y cuadros por segundo.
- Mapas de atención del ViT.
- Comparación ViT vs. ResNet50 y verificación de los criterios de éxito de la fase 1.

Uso:  python -m src.evaluar --backbone vit
"""
import argparse
import json
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, precision_recall_fscore_support
from torch.utils.data import DataLoader

from . import config
from .datos import ASLDataset, ListaImagenes, transformaciones
from .modelo import cargar_modelo
from .preparar_datos import cargar_manifiesto

CRITERIOS = {"exactitud_test": 0.90, "f1_macro_test": 0.90, "fps_total": 15}


def _disp():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


@torch.no_grad()
def predecir(modelo, loader, disp):
    ys, ps, probs = [], [], []
    for x, y in loader:
        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=disp.type == "cuda"):
            logits = modelo(x.to(disp))
        pr = logits.float().softmax(1).cpu()
        ys.append(torch.as_tensor(y)); ps.append(pr.argmax(1)); probs.append(pr)
    return torch.cat(ys).numpy(), torch.cat(ps).numpy(), torch.cat(probs).numpy()


def metricas(y, p):
    pr, rc, f1, _ = precision_recall_fscore_support(y, p, average="macro", zero_division=0)
    return {"exactitud": float(accuracy_score(y, p)), "precision_macro": float(pr),
            "exhaustividad_macro": float(rc), "f1_macro": float(f1), "n": int(len(y))}


def fig_confusion(y, p, backbone):
    cm = confusion_matrix(y, p, labels=range(config.NUM_CLASES), normalize="true")
    fig, ax = plt.subplots(figsize=(10, 9))
    im = ax.imshow(cm, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(config.NUM_CLASES)); ax.set_xticklabels(config.CLASES, rotation=90, fontsize=8)
    ax.set_yticks(range(config.NUM_CLASES)); ax.set_yticklabels(config.CLASES, fontsize=8)
    ax.set_xlabel("Clase predicha"); ax.set_ylabel("Clase real")
    ax.set_title(f"Matriz de confusión normalizada en el conjunto de prueba ({backbone})")
    plt.colorbar(im, fraction=0.046); plt.tight_layout()
    plt.savefig(config.FIGURAS / f"fase5_confusion_{backbone}.png", dpi=150)
    return fig


def fig_f1_por_clase(reporte, backbone):
    f1 = [reporte[c]["f1-score"] for c in config.CLASES]
    fig, ax = plt.subplots(figsize=(12, 3.6))
    ax.bar(config.CLASES, f1, color=["#E76F51" if v < 0.9 else "#2A9D8F" for v in f1])
    ax.axhline(0.9, color="black", ls="--", lw=0.8); ax.set_ylim(0, 1.02)
    ax.set_ylabel("F1"); ax.set_title(f"F1 por clase en el conjunto de prueba ({backbone}); línea = meta 0,90")
    ax.spines[["top", "right"]].set_visible(False); plt.xticks(rotation=60); plt.tight_layout()
    plt.savefig(config.FIGURAS / f"fase5_f1_por_clase_{backbone}.png", dpi=150)
    return fig


def fig_errores(df_test, y, p, probs, backbone, n=12):
    errores = np.where(y != p)[0]
    if len(errores) == 0:
        print("No hay errores en el conjunto de prueba.")
        return None
    rng = np.random.default_rng(config.SEMILLA)
    sel = rng.choice(errores, min(n, len(errores)), replace=False)
    fig, axes = plt.subplots(2, 6, figsize=(14, 5.4))
    for ax in axes.flat: ax.axis("off")
    for ax, i in zip(axes.flat, sel):
        ax.imshow(Image.open(config.DATA_PROC / df_test.ruta.iloc[i]))
        ax.set_title(f"real {config.CLASES[y[i]]} -> {config.CLASES[p[i]]}\n({probs[i, p[i]]*100:.0f} %)", fontsize=9)
    plt.suptitle(f"Ejemplos mal clasificados ({backbone})"); plt.tight_layout()
    plt.savefig(config.FIGURAS / f"fase5_errores_{backbone}.png", dpi=130)
    return fig


def cargar_externas(carpeta, quitar_marco, desde_nombre=False, usar_mano=True):
    """Prepara imágenes externas con el mismo pipeline que el manifiesto."""
    from .mano import RecortadorMano, preparar_imagen
    rec = RecortadorMano(modo="imagen", confianza=0.3) if usar_mano else None
    imgs, etiquetas, det = [], [], 0
    rutas = sorted(Path(carpeta).glob("*.jpg")) if desde_nombre else sorted(Path(carpeta).glob("*/*.*"))
    for r in rutas:
        clase = r.stem.replace("_test", "") if desde_nombre else r.parent.name
        if clase not in config.IDX or r.suffix.lower() not in (".jpg", ".jpeg", ".png"):
            continue
        img, d = preparar_imagen(Image.open(r), rec, quitar_marco=quitar_marco)
        imgs.append(img); etiquetas.append(config.IDX[clase]); det += d
    if rec is not None:
        rec.cerrar()
    return imgs, etiquetas, det


@torch.no_grad()
def medir_latencia(modelo, disp, repeticiones=100):
    x = torch.randn(1, 3, config.TAM_ENTRADA, config.TAM_ENTRADA, device=disp)
    for _ in range(10):
        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=disp.type == "cuda"):
            modelo(x)
    if disp.type == "cuda": torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(repeticiones):
        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=disp.type == "cuda"):
            modelo(x)
    if disp.type == "cuda": torch.cuda.synchronize()
    return (time.perf_counter() - t0) / repeticiones * 1000


def medir_mano(n=50):
    from .mano import RecortadorMano
    df = cargar_manifiesto(); df = df[df.conjunto == "test"].sample(n, random_state=config.SEMILLA)
    rec = RecortadorMano(modo="imagen")
    imgs = [np.asarray(Image.open(config.DATA_PROC / r).convert("RGB").resize((640, 480))) for r in df.ruta]
    t0 = time.perf_counter()
    for a in imgs: rec.detectar(a)
    rec.cerrar()
    return (time.perf_counter() - t0) / n * 1000


def evaluar(backbone="vit", workers=config.NUM_WORKERS):
    config.asegurar_carpetas(); disp = _disp()
    modelo, ck = cargar_modelo(backbone, disp)
    print(f"Modelo cargado: {backbone} (época {ck['extra'].get('epoca')}, exactitud val {ck['extra'].get('exactitud_val', 0):.4f}) en {disp}")
    df = cargar_manifiesto()
    if "preprocesamiento" not in df:
        raise RuntimeError("El manifiesto no registra el preprocesamiento; vuelve a preparar los datos.")
    modos = df["preprocesamiento"].dropna().unique()
    if len(modos) != 1 or modos[0] not in ("MediaPipe", "sin MediaPipe"):
        raise RuntimeError("El manifiesto contiene un modo de preprocesamiento mixto o desconocido.")
    preprocesamiento = modos[0]
    usar_mano = preprocesamiento == "MediaPipe"
    df_test = df[df.conjunto == "test"].reset_index(drop=True)
    dl = DataLoader(ASLDataset(df_test, transformaciones(backbone)), batch_size=32, num_workers=workers)
    t0 = time.time(); y, p, probs = predecir(modelo, dl, disp)
    res = {"backbone": backbone, "preprocesamiento": preprocesamiento, "test": metricas(y, p)}
    print(f"Prueba ({len(y):,} imágenes, {time.time()-t0:.0f} s): {json.dumps(res['test'], ensure_ascii=False)}")

    rep = classification_report(y, p, labels=range(config.NUM_CLASES), target_names=config.CLASES,
                                output_dict=True, zero_division=0)
    pd.DataFrame(rep).T.round(4).to_csv(config.TABLAS / f"reporte_clasificacion_{backbone}.csv")
    cm = confusion_matrix(y, p, labels=range(config.NUM_CLASES))
    conf = [(config.CLASES[i], config.CLASES[j], int(cm[i, j])) for i in range(config.NUM_CLASES)
            for j in range(config.NUM_CLASES) if i != j and cm[i, j] > 0]
    conf.sort(key=lambda t: -t[2]); res["confusiones_top"] = conf[:10]
    pd.DataFrame(conf, columns=["real", "predicha", "cantidad"]).to_csv(config.TABLAS / f"confusiones_{backbone}.csv", index=False)
    print("Confusiones más frecuentes:", conf[:10])
    fig_confusion(y, p, backbone); fig_f1_por_clase(rep, backbone); fig_errores(df_test, y, p, probs, backbone)
    plt.close("all")

    tf = transformaciones(backbone)
    if config.TEST_RAW.exists():
        imgs, et, det = cargar_externas(
            config.TEST_RAW, quitar_marco=True, desde_nombre=True, usar_mano=usar_mano
        )
        yk, pk, _ = predecir(modelo, DataLoader(ListaImagenes(imgs, et, tf), batch_size=32), disp)
        res["kaggle_test"] = metricas(yk, pk) | {"manos_detectadas": int(det)}
        print(f"Prueba original de Kaggle: {json.dumps(res['kaggle_test'], ensure_ascii=False)}")
    if config.DATA_PROPIAS.exists() and any(config.DATA_PROPIAS.glob("*/*")):
        imgs, et, det = cargar_externas(config.DATA_PROPIAS, quitar_marco=False, usar_mano=usar_mano)
        if imgs:
            yp, pp, _ = predecir(modelo, DataLoader(ListaImagenes(imgs, et, tf), batch_size=32), disp)
            res["fotos_propias"] = metricas(yp, pp) | {"manos_detectadas": int(det)}
            print(f"Fotos propias: {json.dumps(res['fotos_propias'], ensure_ascii=False)}")
    else:
        print(f"No hay fotos propias en {config.DATA_PROPIAS} (usa tools/capturar_fotos.py para tomarlas).")

    ms_modelo = medir_latencia(modelo, disp)
    ms_mano = medir_mano() if usar_mano else 0.0
    res["latencia"] = {"ms_modelo": ms_modelo, "ms_mediapipe": ms_mano,
                       "fps_total": 1000 / (ms_modelo + ms_mano), "dispositivo": str(disp)}
    print(f"Latencia: modelo {ms_modelo:.1f} ms + MediaPipe {ms_mano:.1f} ms -> {res['latencia']['fps_total']:.1f} cuadros/s")
    with open(config.REPORTES / f"evaluacion_{backbone}.json", "w", encoding="utf-8") as fp:
        json.dump(res, fp, ensure_ascii=False, indent=2)
    return res


def mapas_atencion(n=8):
    from .explicabilidad import attention_rollout, superponer
    disp = _disp(); modelo, _ = cargar_modelo("vit", disp, eager=True)
    df = cargar_manifiesto(); df = df[df.conjunto == "test"]
    rng = np.random.default_rng(config.SEMILLA)
    clases = rng.choice(config.CLASES[:26], n, replace=False)
    tf = transformaciones("vit")
    fig, axes = plt.subplots(2, n, figsize=(2.2 * n, 4.8))
    for k, c in enumerate(clases):
        fila = df[df.clase == c].sample(1, random_state=config.SEMILLA).iloc[0]
        img = Image.open(config.DATA_PROC / fila.ruta).convert("RGB")
        mapa, logits = attention_rollout(modelo, tf(img).unsqueeze(0).to(disp))
        pred = config.CLASES[int(logits.argmax())]
        axes[0, k].imshow(img.resize((224, 224))); axes[0, k].set_title(f"real {c}", fontsize=10)
        axes[1, k].imshow(superponer(img, mapa)); axes[1, k].set_title(f"pred {pred}", fontsize=10)
        axes[0, k].axis("off"); axes[1, k].axis("off")
    plt.suptitle("Mapas de atención del Vision Transformer (attention rollout)"); plt.tight_layout()
    plt.savefig(config.FIGURAS / "fase5_mapas_atencion.png", dpi=140)
    return fig


def comparar():
    filas = []
    for bb in config.BACKBONES:
        ruta = config.REPORTES / f"evaluacion_{bb}.json"
        if ruta.exists():
            r = json.load(open(ruta, encoding="utf-8"))
            e = {}
            rt = config.REPORTES / f"entrenamiento_{bb}.json"
            if rt.exists(): e = json.load(open(rt, encoding="utf-8"))
            filas.append({"modelo": bb, "exactitud_test": r["test"]["exactitud"], "f1_macro_test": r["test"]["f1_macro"],
                          "exactitud_kaggle": r.get("kaggle_test", {}).get("exactitud"),
                          "exactitud_propias": r.get("fotos_propias", {}).get("exactitud"),
                          "ms_modelo": r["latencia"]["ms_modelo"], "fps_total": r["latencia"]["fps_total"],
                          "minutos_entrenamiento": e.get("minutos"), "parametros_entrenables": e.get("parametros_entrenables")})
    t = pd.DataFrame(filas)
    if len(t):
        t.to_csv(config.TABLAS / "comparacion_modelos.csv", index=False)
        fig, ax = plt.subplots(figsize=(7, 3.6))
        x = np.arange(len(t)); w = 0.35
        ax.bar(x - w/2, t.exactitud_test, w, label="Exactitud", color="#1F3A5F")
        ax.bar(x + w/2, t.f1_macro_test, w, label="F1 macro", color="#2A9D8F")
        for i, v in enumerate(t.exactitud_test): ax.text(i - w/2, v + 0.01, f"{v:.3f}", ha="center", fontsize=9)
        for i, v in enumerate(t.f1_macro_test): ax.text(i + w/2, v + 0.01, f"{v:.3f}", ha="center", fontsize=9)
        ax.set_xticks(x); ax.set_xticklabels(t.modelo); ax.set_ylim(0, 1.1); ax.legend()
        ax.set_title("Comparación en el conjunto de prueba"); ax.spines[["top", "right"]].set_visible(False)
        plt.tight_layout(); plt.savefig(config.FIGURAS / "fase5_comparacion_modelos.png", dpi=150)
    return t


def verificar_criterios(backbone="vit"):
    r = json.load(open(config.REPORTES / f"evaluacion_{backbone}.json", encoding="utf-8"))
    valores = {"exactitud_test": r["test"]["exactitud"], "f1_macro_test": r["test"]["f1_macro"],
               "fps_total": r["latencia"]["fps_total"]}
    filas = [{"criterio": k, "meta": f">= {m}", "obtenido": round(valores[k], 4), "cumple": valores[k] >= m}
             for k, m in CRITERIOS.items()]
    if "fotos_propias" in r:
        filas.append({"criterio": "exactitud_fotos_propias", "meta": "orientativa 0.70",
                      "obtenido": round(r["fotos_propias"]["exactitud"], 4), "cumple": r["fotos_propias"]["exactitud"] >= 0.70})
    t = pd.DataFrame(filas); t.to_csv(config.TABLAS / "criterios_exito.csv", index=False)
    return t


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--backbone", default="vit", choices=list(config.BACKBONES))
    ap.add_argument("--workers", type=int, default=config.NUM_WORKERS)
    a = ap.parse_args()
    evaluar(a.backbone, a.workers)
    if a.backbone == "vit":
        mapas_atencion()
    print(comparar().to_string(index=False))
    print(verificar_criterios("vit").to_string(index=False) if (config.REPORTES / "evaluacion_vit.json").exists() else "")
