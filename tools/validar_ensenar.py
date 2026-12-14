"""Enseña una seña que el modelo no conoce, «reinicia» y comprueba que la recuerda."""
import sys, tempfile; from pathlib import Path
R = Path(__file__).resolve().parent.parent; sys.path[:0] = [str(R), str(R / "tools")]
import numpy as np, json
from descargar_asl_citizen import glosas
from simular_vivo import abrir, reposo
from src.en_vivo import MisSenas, Sesion
from src.senas import ClasificadorSenas
class M: pass
m = M(); m.letras = None; m.senas = ClasificadorSenas(R / "models/senas_medicion.pt")
ruta = Path(tempfile.mkdtemp()) / "mis.json"; m.mias = MisSenas(m.senas, ruta)
prueba = json.loads((R / "src/vocabulario.json").read_text(encoding="utf-8"))["negativas_solo_prueba"]
por = {}
for a, _, g, _ in glosas():
    f = R / "data/senas" / f"citizen__{Path(a).stem}.npz"
    if g in prueba and f.exists(): por.setdefault(g, []).append(f)
def ver(s, f, t0):
    x = abrir(f); ev = []
    for i, v in enumerate(np.concatenate([reposo(x, 5), x, reposo(x, 12)])): ev += s.recibir(t0 + i * 1000 / 15, v)
    return ev
bien = tot = 0; gl = [g for g in por if len(por[g]) >= 7][:12]
for g in gl:
    s = Sesion(m, "palabras"); s.ensenar = {"es": g.lower(), "en": g.lower(), "van": 0, "total": 4}; n = 0
    for k, f in enumerate(por[g][:5]):
        if s.ensenar is None: break
        n += sum(e["tipo"] == "ejemplo" for e in ver(s, f, 1000 + k * 20000))
    assert n == 4, (g, n)
m.mias = MisSenas(m.senas, ruta)              # como si el servidor se reiniciara
assert len(m.mias.lista()) == len(gl)
for g in gl:
    for f in por[g][5:8]:
        ev = [e for e in ver(Sesion(m, "palabras"), f, 1000) if e["tipo"] == "palabra"]
        tot += 1; bien += any(e["sena"]["es"] == g.lower() for e in ev)
m.mias.olvidar("mia:" + gl[0].lower()); assert len(MisSenas(m.senas, ruta).lista()) == len(gl) - 1
print(f"persistencia y olvido OK; {len(gl)} señas enseñadas, reconocidas en otras personas {bien}/{tot}")
