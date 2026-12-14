"""Comprueba la lógica del modo Letras: secuencias, letras dobles y trazos de J y Z."""
import json, sys
from pathlib import Path
import numpy as np
RAIZ = Path(__file__).resolve().parent.parent; sys.path.insert(0, str(RAIZ))
from src.en_vivo import Sesion
from src.letras_manos import ClasificadorLetrasManos

class M: letras = ClasificadorLetrasManos().cargar(); senas = mias = None
D = {}
for d in json.loads((RAIZ / "data/letras_extra.json").read_text()):
    if d["persona"] == "HG_P9": D.setdefault(d["clase"], []).append(np.array(d["landmarks"], np.float32))
rng = np.random.default_rng(0)
CUERPO = np.array([.65, .25, .65, .33, .85, .6, .45, .6, .95, .9, .35, .9, .65, 1.2], np.float32)

def mano(c, dx=0., dy=0.):
    p = D[c][rng.integers(len(D[c]))] if isinstance(c, str) else c
    p = p - p[0]; p = p / np.linalg.norm(p[9, :2]) * .13
    return p + np.array([.4 + dx, .5 + dy, 0], np.float32)

def cuadro(p):
    v = np.full(140, np.nan, np.float32); v[126:] = CUERPO
    if p is not None: v[:63] = (p + rng.normal(0, .0012, p.shape)).ravel()
    return v

def escribir(palabra):
    fr = [cuadro(None)] * 3; previa = None; x = 0.
    for c in palabra:
        if c == previa: x += .14
        q = mano({"J": "I", "Z": "D"}.get(c, c), x)
        if previa:
            for w in np.linspace(0, 1, 5)[1:-1]: fr.append(cuadro(ult * (1 - w) + q * w))
        if c == "J":
            for _ in range(3): fr.append(cuadro(q))
            for w in np.linspace(0, 1, 9):      # baja y gira como un gancho
                t = w * 1.5; r = (q - q[0]); s = r.copy()
                s[:, 0] = np.cos(t) * r[:, 0] - np.sin(t) * r[:, 1]; s[:, 1] = np.sin(t) * r[:, 0] + np.cos(t) * r[:, 1]
                q2 = s + q[0] + np.array([0, .09 * w, 0], np.float32); fr.append(cuadro(q2))
            q = q2
        elif c == "Z":
            for a, b in (((0, 0), (.13, 0)), ((.13, 0), (0, .12)), ((0, .12), (.13, .12))):
                for w in np.linspace(0, 1, 5): fr.append(cuadro(q + np.array([a[0] + (b[0] - a[0]) * w, a[1] + (b[1] - a[1]) * w, 0], np.float32)))
            q = q + np.array([.13, .12, 0], np.float32)
        else:
            for _ in range(12): fr.append(cuadro(q))
        ult, previa = q, c
    fr += [cuadro(None)] * 20
    s = Sesion(M, "letras"); ev = []
    for i, v in enumerate(fr): ev += s.recibir(500 + i * 1000 / 15, v)
    return [e for e in ev if e["tipo"] == "deletreada"]

bien = 0; L = ["HOLA", "CASA", "PERRO", "MANO", "TU", "JOSE", "PAZ", "LUZ", "BAJO", "GATO", "QUESO", "WIFI", "FOX", "DIA", "KILO", "YO", "VERDE", "ELLA", "HELLO", "MOM", "NIEVE", "JAZZ"]
for p in L:
    r = escribir(p); t = r[0]["texto"].upper() if r else "-"; bien += t == p; print(p, "->", t, "" if t == p else "  <<<", r[0]["sugerencias"] if r else "")
print(f"{bien}/{len(L)}")
