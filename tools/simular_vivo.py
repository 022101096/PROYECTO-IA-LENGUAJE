"""Mide el motor en vivo completo (src/en_vivo.py) con personas nuevas.

Pasa los videos cuadro a cuadro, como lo haría la cámara, y mide:
  palabras   cada video entero, con el reposo del comienzo y del final
  oraciones  3 a 5 señas de una misma persona encadenadas sin bajar las manos
Usa un modelo entrenado SIN las personas de prueba (models/senas_medicion.pt).

    python tools/simular_vivo.py --n 600
"""
import argparse, json, sys
from collections import defaultdict
from pathlib import Path
import numpy as np

RAIZ = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(RAIZ), str(RAIZ / "tools")]
from descargar_asl_citizen import glosas  # noqa: E402
from src.en_vivo import Ajustes, MisSenas, Sesion  # noqa: E402
from src.senas import CRUDO, ClasificadorSenas, alta, tramo, ordenar_manos, vocabulario  # noqa: E402


class MotorPrueba:
    def __init__(self, ruta):
        self.senas = ClasificadorSenas(ruta); self.mias = MisSenas(self.senas, RAIZ / "data/no_existe.json"); self.letras = None


def clips(parte):
    dec = {g: s["id"] for s in vocabulario() for g in s["citizen"]}
    sal = []
    for a, per, g, p in glosas():
        f = RAIZ / "data/senas" / f"citizen__{Path(a).stem}.npz"
        if p == parte and g in dec and f.exists(): sal.append((f, dec[g], per))
    return sal


def abrir(f): return np.load(f)["x"].astype(np.float32)


def reposo(x, n):
    """Cuadros con las manos fuera de la vista, para cerrar la seña."""
    q = np.repeat(x[-1:], n, 0).copy(); q[:, :126] = np.nan; return q


def pasar(motor, modo, x):
    s = Sesion(motor, modo); ev = []
    for i, v in enumerate(x): ev += s.recibir(1000 + i * 1000 / 15, v)
    return ev


def alinear(x, ref):
    """Lleva el cuerpo de un video al encuadre de otro (misma persona, otra toma)."""
    c = lambda a: np.nanmedian(a[:, 126:].reshape(-1, 7, 2), 0)
    A, B = c(x), c(ref); ha, hb = (A[2] + A[3]) / 2, (B[2] + B[3]) / 2
    k = np.linalg.norm(B[2] - B[3]) / max(np.linalg.norm(A[2] - A[3]), 1e-3)
    y = x.copy()
    for o in list(range(0, 126, 3)) + list(range(126, 140, 2)):
        y[:, o] = (x[:, o] - ha[0]) * k + hb[0]; y[:, o + 1] = (x[:, o + 1] - ha[1]) * k + hb[1]
    y[:, 2:126:3] *= k; return y


def encadenar(lista, rng):
    """Une señas con 3-5 cuadros de transición interpolada entre manos."""
    out, ref = [], None
    for f in lista:
        x = ordenar_manos(abrir(f)); t = tramo(x)
        if t is None or t[1] - t[0] < 6: return None
        L = t[1] - t[0]; c = int(L * .12); x = x[t[0] + c:t[1] - c]
        if ref is None: ref = x
        else:
            x = alinear(x, ref); n = int(rng.integers(3, 6)); a, b = out[-1][-1], x[0]
            w = np.linspace(0, 1, n + 2)[1:-1, None]; m = a * (1 - w) + b * w
            for l in (0, 63):
                if not np.isfinite(a[l]) and np.isfinite(b[l]): m[:, l:l + 63] = np.nan
            out.append(m.astype(np.float32))
        out.append(x)
    y = np.concatenate(out); return np.concatenate([reposo(y[:1], 6), y, reposo(y, 24)])


def distancia(a, b):
    d = np.arange(len(b) + 1)
    for i, p in enumerate(a, 1):
        q = d.copy(); d[0] = i
        for j, r in enumerate(b, 1): d[j] = min(q[j] + 1, d[j - 1] + 1, q[j - 1] + (p != r))
    return int(d[-1])


def oraciones(motor, secs):
    err = tot = ok = ins = 0
    for x, y in secs:
        fin = [e for e in pasar(motor, "oraciones", x) if e["tipo"] == "oracion" and e["final"]]
        h = [s["id"] for e in fin for s in e["senas"]]
        err += distancia(y, h); tot += len(y); ok += h == y; ins += max(0, len(h) - len(y))
    return {"oraciones": len(secs), "error_por_sena": round(err / tot, 3), "exactas": round(ok / len(secs), 3), "sobrantes": round(ins / tot, 3)}


def secuencias(parte, n, semilla):
    rng = np.random.default_rng(semilla); por = defaultdict(list)
    for f, y, p in clips(parte): por[p].append((f, y))
    sal = []; pers = [p for p in por if len(por[p]) > 30]
    while len(sal) < n:
        l = por[pers[rng.integers(len(pers))]]; q = [l[i] for i in rng.choice(len(l), rng.integers(3, 6), replace=False)]
        if any(a[1] == b[1] for a, b in zip(q, q[1:])): continue
        x = encadenar([f for f, _ in q], rng)
        if x is not None: sal.append((x, [y for _, y in q]))
    return sal


def principal():
    ap = argparse.ArgumentParser(); ap.add_argument("--n", type=int, default=600); ap.add_argument("--modelo", default="models/senas_medicion.pt")
    ap.add_argument("--calibrar", action="store_true"); a = ap.parse_args()
    m = MotorPrueba(RAIZ / a.modelo); rep = {}
    if a.calibrar:
        val = secuencias("val", 150, 1); mejor = None
        for th in (.2, .3, .4, .5):
            for al in (0., .35, .7, 1.):
                Ajustes.theta, Ajustes.alfa = th, al; r = oraciones(m, val); print(th, al, r, flush=True)
                if mejor is None or r["error_por_sena"] < mejor[0]: mejor = (r["error_por_sena"], th, al)
        print("mejor (val)", mejor); Ajustes.theta, Ajustes.alfa = mejor[1:]; rep["theta"], rep["alfa"] = mejor[1:]
    rng = np.random.default_rng(5); cl = clips("test"); cl = [cl[i] for i in rng.permutation(len(cl))[:a.n]]
    c = defaultdict(int)
    for f, y, _ in cl:
        x = abrir(f); ev = pasar(m, "palabras", np.concatenate([x, reposo(x, 10)]))
        d = [e for e in ev if e["tipo"] in ("palabra", "duda")]; pal = [e for e in d if e["tipo"] == "palabra"]
        vistas = [e["sena"]["id"] for e in pal]
        c["acierto"] += vistas == [y]; c["incluye"] += y in vistas; c["equivocada"] += bool(vistas) and y not in vistas
        c["duda"] += not vistas and bool(d); c["nada"] += not d; c["de_mas"] += len(vistas) > 1
        c["opciones"] += any(y in [o["id"] for o in e["otras"]] + ([e["sena"]["id"]] if e["tipo"] == "palabra" else []) for e in d)
    rep["palabras"] = {k: round(v / len(cl), 3) for k, v in c.items()}
    print("PALABRAS", len(cl), rep["palabras"], flush=True)
    rep["oraciones"] = oraciones(m, secuencias("test", a.n // 3, 2)); print("ORACIONES", rep["oraciones"])
    (RAIZ / "reports/simulacion_vivo.json").write_text(json.dumps(rep, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    principal()
