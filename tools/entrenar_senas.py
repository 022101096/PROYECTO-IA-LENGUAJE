"""Entrena el modelo de señas completas (src/senas.py) con ASL Citizen + WLASL.

La partición de ASL Citizen separa personas: val y test son gente que el modelo
nunca vio, así que la cifra se parece a lo que pasará con un usuario nuevo.

    python tools/entrenar_senas.py --prueba          # mide (entrena con train)
    python tools/entrenar_senas.py --final           # guarda models/senas_v3.pt
"""
import argparse, csv, json, math, sys, time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import torch
from torch import nn

RAIZ = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(RAIZ), str(RAIZ / "tools")]
from src.senas import (DIM, LARGO, POR_MANO, a_rasgos, crear_red, ordenar_manos, rellenar, remuestrear, tramo)  # noqa: E402

DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
TAM = 96


def preparar(ruta):
    x = np.load(ruta)["x"].astype(np.float32)
    x = rellenar(ordenar_manos(x))
    t = tramo(x)
    if t is None or t[1] - t[0] < 5: return None
    a, b = max(0, t[0] - 12), min(len(x), t[1] + 12)   # contexto para recortes y clase «ninguna»
    r = a_rasgos(x[a:b]); ini, fin = t[0] - a, t[1] - a
    if len(r) > TAM:
        e = (TAM - 1) / (len(r) - 1); r = remuestrear(r, TAM); ini, fin = int(ini * e), max(int(math.ceil(fin * e)), int(ini * e) + 4)
    s = np.zeros((TAM, DIM), np.float16); s[:len(r)] = r
    return s, len(r), ini, min(fin, len(r))


def cargar(refrescar=False):
    cache = RAIZ / "data/senas_v3.npz"
    if cache.exists() and not refrescar:
        d = np.load(cache, allow_pickle=True); return {k: d[k] for k in d}
    from descargar_asl_citizen import glosas, seleccionar
    vocab = json.loads((RAIZ / "src/vocabulario.json").read_text(encoding="utf-8"))
    ids = [s["id"] for s in vocab["senas"]]
    dec = {g: i for i, s in enumerate(vocab["senas"]) for g in s["citizen"]}
    elegidos, prueba = set(seleccionar(vocab)), set(vocab["negativas_solo_prueba"])
    filas = []
    for arch, per, g, parte in glosas():
        if arch not in elegidos: continue
        y = dec.get(g, len(ids)); parte = "neg_prueba" if g in prueba else parte
        filas.append((RAIZ / "data/senas" / f"citizen__{Path(arch).stem}.npz", y, parte, per, g))
    for ruta, i in json.loads((RAIZ / "data/wlasl_v2/lista.json").read_text()):
        filas.append((RAIZ / "data/senas" / f"wlasl__{Path(ruta).stem}.npz", ids.index(i), "wlasl", "W", i))
    filas = [f for f in filas if f[0].exists()]
    with ProcessPoolExecutor(10) as ex: r = list(ex.map(preparar, [f[0] for f in filas], chunksize=64))
    ok = [(f, q) for f, q in zip(filas, r) if q is not None]
    print(len(filas), "con puntos;", len(ok), "útiles", flush=True)
    d = {"x": np.stack([q[0] for _, q in ok]), "t": np.array([q[1:] for _, q in ok]), "y": np.array([f[1] for f, _ in ok]),
         "parte": np.array([f[2] for f, _ in ok]), "per": np.array([f[3] for f, _ in ok]), "g": np.array([f[4] for f, _ in ok]),
         "ids": np.array(ids)}
    np.savez(cache, **d); return d


ESP = None
def espejo(x):
    """Refleja: intercambia manos y codos y cambia el signo de las x (para zurdos)."""
    global ESP
    if ESP is None:
        perm = list(range(POR_MANO, 2 * POR_MANO)) + list(range(POR_MANO)) + [DIM - 2, DIM - 1, DIM - 4, DIM - 3]
        s = np.ones(DIM, np.float32)
        for o in (0, POR_MANO):
            s[o:o + 63:3] = -1; s[o + 63:o + 75:2] = -1
        s[DIM - 4] = s[DIM - 2] = -1
        ESP = torch.tensor(perm, device=DEV), torch.tensor(s, device=DEV)
    return x[..., ESP[0]] * ESP[1]


def ventana(X, ini, fin):
    """Remuestreo diferenciable por lotes de [ini, fin) -> LARGO cuadros."""
    pos = ini[:, None] + (fin - 1 - ini)[:, None] * torch.linspace(0, 1, LARGO, device=DEV)
    pos = pos.clamp(min=0); a = pos.floor().long().clamp(max=TAM - 1); b = (a + 1).clamp(max=TAM - 1)
    i = torch.arange(len(X), device=DEV)[:, None]; w = (pos - a)[..., None]
    A, B = X[i, a], X[i, b]; S = A * (1 - w) + B * w; C = torch.where(w < .5, A, B)
    for o in (0, POR_MANO):
        m = A[..., o + 75] != B[..., o + 75]
        S[..., o:o + POR_MANO] = torch.where(m[..., None], C[..., o:o + POR_MANO], S[..., o:o + POR_MANO])
    return S


def lote(X, T, Y, i, nada):
    x, (n, a, b), y = X[i].float(), T[i].float().T, Y[i].clone()
    N = len(i); u = lambda lo, hi: torch.rand(N, device=DEV) * (hi - lo) + lo
    L = b - a
    ini = (a + L * u(-.18, .16)).clamp(min=0); fin = torch.minimum(b + L * u(-.16, .18), n)
    # «Ninguna»: solo el comienzo o el final de una seña, como ocurre en vivo.
    trozo = torch.rand(N, device=DEV) < .07; lado = torch.rand(N, device=DEV) < .5
    f = u(.15, .33)
    ini = torch.where(trozo & ~lado, b - L * f, torch.where(trozo, (a - L * .3).clamp(min=0), ini))
    fin = torch.where(trozo & lado, a + L * f, torch.where(trozo, n, fin)); fin = torch.maximum(fin, ini + 3)
    y = torch.where(trozo, torch.full_like(y, nada), y)
    x = ventana(x, ini, fin)
    # Velocidad no uniforme dentro de la seña.
    g = torch.linspace(0, 1, LARGO, device=DEV)[None] ** u(.75, 1.33)[:, None] * (LARGO - 1)
    ia = g.floor().long(); ib = (ia + 1).clamp(max=LARGO - 1); w = (g - ia)[..., None]; k = torch.arange(N, device=DEV)[:, None]
    x = torch.where(w < .5, x[k, ia], x[k, ib])
    m = torch.rand(N, device=DEV) < .5; x = torch.where(m[:, None, None], espejo(x), x)
    for o in (0, POR_MANO):
        p = x[..., o + 75:o + 76]
        F = x[..., o:o + 63].reshape(N, LARGO, 21, 3)
        for (c1, c2), ga in (((0, 1), 13), ((0, 2), 16), ((1, 2), 12)):
            t = torch.deg2rad(u(-ga, ga))[:, None, None]; q1, q2 = F[..., c1].clone(), F[..., c2].clone()
            F = F.clone(); F[..., c1] = t.cos() * q1 - t.sin() * q2; F[..., c2] = t.sin() * q1 + t.cos() * q2
        F = F * torch.stack([u(.9, 1.1), u(.9, 1.1), u(.6, 1.4)], 1)[:, None, None] + torch.randn_like(F) * .025
        Q = x[..., o + 63:o + 75].reshape(N, LARGO, 6, 2)
        Q = Q * u(.85, 1.18)[:, None, None, None] + torch.stack([u(-.1, .1), u(-.1, .1)], 1)[:, None, None] + torch.randn_like(Q) * .015
        # Cuadros sin detección de la mano.
        ve = (torch.rand(N, LARGO, 1, device=DEV) > .06 * (torch.rand(N, 1, 1, device=DEV) < .6)).float() * p
        x = torch.cat([x[..., :o], F.reshape(N, LARGO, 63) * ve, Q.reshape(N, LARGO, 12) * ve, ve, x[..., o + POR_MANO:]], -1)
    return x, y


def entrenar(X, T, Y, peso, nada, epocas, semilla, lr=1.2e-3, bs=256):
    torch.manual_seed(semilla)
    red = crear_red(nada + 1).to(DEV); ema = crear_red(nada + 1).to(DEV); ema.load_state_dict(red.state_dict())
    pasos = epocas * int((peso > 0).sum().item() // bs)
    opt = torch.optim.AdamW(red.parameters(), lr, weight_decay=.05)
    plan = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=pasos, pct_start=.15)
    crit = nn.CrossEntropyLoss(label_smoothing=.1); t0 = time.time(); ac = 0.
    for p in range(pasos):
        x, y = lote(X, T, Y, torch.multinomial(peso, bs, replacement=True), nada)
        with torch.autocast(DEV.type, torch.float16, enabled=False):
            s = red(x); L = crit(s, y)
        opt.zero_grad(); L.backward(); nn.utils.clip_grad_norm_(red.parameters(), 2.); opt.step(); plan.step()
        with torch.no_grad():
            d = min(.998, (p + 1) / (p + 10))
            for e, r in zip(ema.state_dict().values(), red.state_dict().values()):
                if e.is_floating_point(): e.lerp_(r, 1 - d)
                else: e.copy_(r)
        ac = .99 * ac + .01 * (s.argmax(1) == y).float().mean().item()
        if (p + 1) % max(1, pasos // 8) == 0: print(f"  paso {p+1}/{pasos} acierto_tren~{ac:.3f} {time.time()-t0:.0f}s", flush=True)
    return ema.eval()


@torch.no_grad()
def predecir(redes, X, T, idx, desfase=0.):
    sal = []
    for i in torch.tensor(idx, device=DEV).split(512):
        n, a, b = T[i].float().T; L = b - a
        x = ventana(X[i].float(), (a - L * desfase).clamp(min=0), torch.minimum(b + L * desfase, n))
        sal.append(sum(r(x).softmax(1) for r in redes) / len(redes))
    return torch.cat(sal).cpu().numpy()


def informe(p, y, nada):
    q = p.copy(); q[:, nada] = 0
    o = np.argsort(-q, 1)
    return {"n": len(y), "top1": round(float((o[:, 0] == y).mean()), 4), "top5": round(float((o[:, :5] == y[:, None]).any(1).mean()), 4)}


def guardar(redes, ids, rep, nombre):
    torch.save({"ids": ids, "umbral": rep["umbral"], "metricas": rep,
                "estados": [{k: v.half().cpu() if v.is_floating_point() else v.cpu() for k, v in r.state_dict().items()} for r in redes]},
               RAIZ / "models" / nombre)
    (RAIZ / "reports/senas_v3.json").write_text(json.dumps(rep, ensure_ascii=False, indent=1), encoding="utf-8")
    print("guardado", nombre, flush=True)


def principal():
    ap = argparse.ArgumentParser(); ap.add_argument("--epocas", type=int, default=120); ap.add_argument("--redes", type=int, default=1)
    ap.add_argument("--final", action="store_true"); ap.add_argument("--solo-final", action="store_true"); ap.add_argument("--refrescar", action="store_true"); ap.add_argument("--max-datos", type=int, default=0)
    a = ap.parse_args()
    d = cargar(a.refrescar); ids = [str(i) for i in d["ids"]]; nada = len(ids)
    X, T, Y = torch.tensor(d["x"], device=DEV), torch.tensor(d["t"], device=DEV), torch.tensor(d["y"], device=DEV)
    parte = d["parte"]; print(Counter(parte), "clases", nada, flush=True)
    def peso(masc):
        c = Counter(d["y"][masc]); w = np.zeros(len(parte))
        for i in np.flatnonzero(masc): w[i] = c[d["y"][i]] ** -.5
        tot = w[d["y"] != nada].sum(); ne = d["y"] == nada
        if w[ne].sum(): w[ne] *= .13 * tot / w[ne].sum()
        return torch.tensor(w, device=DEV)
    if a.solo_final:                          # reutiliza la medición ya hecha
        rep = torch.load(RAIZ / "models/senas_medicion.pt", weights_only=False)["metricas"]
        redes = [entrenar(X, T, Y, peso(np.ones(len(parte), bool)), nada, a.epocas, 10 + s) for s in range(a.redes)]
        guardar(redes, ids, rep, "senas_v3.pt")
        return
    tren = np.isin(parte, ["train", "wlasl"])
    redes = [entrenar(X, T, Y, peso(tren), nada, a.epocas, s) for s in range(a.redes)]
    pv, pt = (predecir(redes, X, T, np.flatnonzero((parte == k) & (d["y"] != nada))) for k in ("val", "test"))
    yv, yt = (d["y"][(parte == k) & (d["y"] != nada)] for k in ("val", "test"))
    pnv = predecir(redes, X, T, np.flatnonzero((parte == "val") & (d["y"] == nada)))
    pn = predecir(redes, X, T, np.flatnonzero(parte == "neg_prueba"))
    rep = {"val": informe(pv, yv, nada), "test_personas_nuevas": informe(pt, yt, nada)}
    # Umbral elegido en val: el que mejor equilibra aciertos y falsos avisos.
    def medir(p, y, u):
        q = p[:, :nada]; m = q.max(1) >= u; ok = (q.argmax(1) == y) & m
        return ok.mean(), ok.sum() / max(m.sum(), 1), m.mean()
    u = max(np.arange(.2, .9, .02), key=lambda u: medir(pv, yv, u)[0] - 2 * (medir(pv, yv, u)[2] - medir(pv, yv, u)[0]) - .5 * (pnv[:, :nada].max(1) >= u).mean())
    ac, pre, cob = medir(pt, yt, u)
    rep.update(umbral=round(float(u), 2), test_aceptadas=round(float(cob), 4), test_precision_aceptadas=round(float(pre), 4),
               test_acierto_con_umbral=round(float(ac), 4), falsos_en_senas_nunca_vistas=round(float((pn[:, :nada].max(1) >= u).mean()), 4))
    pr = pt[:, :nada].argmax(1); rec = {ids[c]: round(float((pr[yt == c] == c).mean()), 2) for c in range(nada) if (yt == c).any()}
    rep["peores"] = dict(sorted(rec.items(), key=lambda q: q[1])[:30])
    rep["confusiones"] = [f"{ids[i]}→{ids[j]} ({n})" for (i, j), n in Counter((i, j) for i, j in zip(yt, pr) if i != j).most_common(25)]
    print(json.dumps(rep, ensure_ascii=False, indent=1), flush=True)
    guardar(redes, ids, rep, "senas_medicion.pt")       # sin personas de prueba: para tools/simular_vivo.py
    if a.final:
        print("Entrenando con todas las personas…", flush=True)
        redes = [entrenar(X, T, Y, peso(np.ones(len(parte), bool)), nada, a.epocas, 10 + s) for s in range(a.redes)]
        guardar(redes, ids, rep, "senas_v3.pt")


if __name__ == "__main__":
    principal()
