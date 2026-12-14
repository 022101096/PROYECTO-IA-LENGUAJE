"""Motor de reconocimiento en vivo: una ``Sesion`` por dispositivo conectado.

Recibe cuadros crudos (140 valores, ver src/senas.py) con su marca de tiempo y
devuelve eventos para la interfaz. Tres modos independientes:

  letras     deletreo: la mano debe quedarse quieta; J y Z se deciden por su trazo
  palabras   una seña cada vez que se levantan las manos
  oraciones  señas seguidas; se busca la mejor división de toda la secuencia
"""
from __future__ import annotations

import json
import os
import threading
import time
from pathlib import Path

import numpy as np

from . import config
from .lenguaje import completar, sugerir
from .oraciones import redactar
from .senas import CRUDO, FPS, ClasificadorSenas, a_rasgos, alta, ordenar_manos, rellenar, remuestrear, tramo

RUTA_MIAS = Path(os.environ.get("ASL_MIS_SENAS", config.MODELOS / "mis_senas.json"))
MODOS = ("letras", "palabras", "oraciones")
LARGOS = (8, 11, 14, 18, 23, 29, 37)        # duración de las ventanas (cuadros a 15 fps)


class Ajustes:
    """Valores calibrados con tools/simular_vivo.py sobre personas nuevas."""

    theta = 0.20        # probabilidad que una seña debe superar dentro de una oración
    alfa = 0.70         # peso de la duración
    parecido = 0.62     # seña enseñada por el usuario (tools/calibrar_mis_senas.py)
    fin = 5             # cuadros con las manos abajo para cerrar una palabra
    fin_oracion = 18


class MisSenas:
    """Señas enseñadas desde la web: se comparan por su huella en la red."""

    def __init__(self, modelo: ClasificadorSenas, ruta: Path = RUTA_MIAS):
        self.modelo, self.ruta, self.lock = modelo, Path(ruta), threading.RLock()
        self.datos = []
        for r in (self.ruta, self.ruta.with_suffix(".bak")):
            try:
                self.datos = json.loads(r.read_text(encoding="utf-8"))["senas"]
                break
            except (OSError, ValueError, KeyError):
                continue
        self._indexar()

    def _indexar(self):
        filas, quien = [], []
        for i, s in enumerate(self.datos):
            for e in s["ejemplos"]:
                filas.append(huella(self.modelo, [np.asarray(e, np.float32)])[0])
                quien.append(i)
        self.matriz, self.quien = (np.stack(filas), np.array(quien)) if filas else (None, None)

    def guardar(self):
        tmp = self.ruta.with_suffix(".tmp")
        tmp.write_text(json.dumps({"version": 2, "senas": self.datos}, ensure_ascii=False), encoding="utf-8")
        if self.ruta.exists():
            self.ruta.with_suffix(".bak").write_bytes(self.ruta.read_bytes())
        os.replace(tmp, self.ruta)

    def agregar(self, es, en, rasgos):
        with self.lock:
            clave = "mia:" + es.lower()
            s = next((d for d in self.datos if d["id"] == clave), None)
            if s is None:
                s = {"id": clave, "es": es, "en": en or es, "tipo": "nombre", "ejemplos": []}
                self.datos.append(s)
            s["en"] = en or s["en"]
            s["ejemplos"] = (s["ejemplos"] + [np.round(remuestrear(rasgos), 3).tolist()])[-8:]
            self.guardar()
            self._indexar()
            return len(s["ejemplos"])

    def olvidar(self, clave):
        with self.lock:
            self.datos = [d for d in self.datos if d["id"] != clave]
            self.guardar()
            self.ruta.with_suffix(".bak").unlink(missing_ok=True)   # olvidar es olvidar
            self._indexar()

    def lista(self):
        return [{k: d[k] for k in ("id", "es", "en")} | {"ejemplos": len(d["ejemplos"])} for d in self.datos]

    def buscar(self, ventanas):
        """Mejor seña propia entre varias ventanas: (seña, parecido) o (None, 0)."""
        with self.lock:
            if self.matriz is None:
                return None, 0.0
            s = huella(self.modelo, ventanas) @ self.matriz.T
            j = int(s.max(0).argmax())
            return self.datos[self.quien[j]], float(s.max())


def huella(modelo, ventanas) -> np.ndarray:
    import torch

    x = torch.from_numpy(np.stack([remuestrear(v) for v in ventanas])).to(modelo.disp)
    with torch.no_grad():
        h = torch.cat([torch.nn.functional.normalize(r.rasgo(x), dim=1) for r in modelo.redes], 1)
        return torch.nn.functional.normalize(h, dim=1).cpu().numpy()


def publica(s, p):
    return {"id": s["id"], "es": s["es"], "en": s["en"], "tipo": s["tipo"], "prob": round(float(p), 3)}


class Motor:
    """Modelos compartidos por todas las sesiones."""

    def __init__(self, ruta_mias: Path = RUTA_MIAS):
        from .letras_manos import ClasificadorLetrasManos

        self.senas = ClasificadorSenas()
        self.letras = ClasificadorLetrasManos().cargar()
        self.mias = MisSenas(self.senas, ruta_mias)


class Sesion:
    def __init__(self, motor: Motor, modo: str = "palabras"):
        self.m = motor
        self.ensenar = None
        self.cambiar(modo)

    def cambiar(self, modo):
        self.modo = modo if modo in MODOS else "palabras"
        self.x, self.ultimo_t, self.reloj = [], None, 0.0
        self.palabra, self.hist = "", []
        self._nueva_secuencia()
        self._reiniciar_letra()

    def _nueva_secuencia(self):
        self.activo, self.abajo, self.ini = False, 0, 0
        self.prob, self.contador = {}, 0         # (inicio, fin) -> vector de probabilidades
        self.fijas, self.quieta = [], False

    # ------------------------------------------------------------- entrada
    def recibir(self, t_ms: float, v: np.ndarray) -> list[dict]:
        """Añade un cuadro; lo lleva a 15 cuadros/s aunque la cámara vaya a otro ritmo."""
        v = np.asarray(v, np.float32).reshape(CRUDO)
        t = t_ms / 1000.0
        if self.ultimo_t is None or t - self.ultimo_t > 1.0 or t < self.ultimo_t:
            eventos = self._cerrar() if self.activo and self.ultimo_t is not None else []
            self.x, self.reloj = [], t
            self._nueva_secuencia()
        else:
            eventos = []
        previo, t0 = self.x[-1] if self.x else v, self.ultimo_t
        self.ultimo_t = t
        while self.reloj <= t + 1e-6:
            # Cada instante toma el cuadro real más cercano en el tiempo.
            cerca = previo if t0 is not None and self.reloj - t0 < t - self.reloj else v
            self.reloj += 1.0 / FPS
            eventos += self._paso(cerca)
        return eventos

    def _paso(self, v) -> list[dict]:
        self.x.append(v)
        if self.modo == "letras" and not self.ensenar:
            self.x = self.x[-30:]
            return self._paso_letra()
        arriba = bool(alta(v[None])[0])
        if not self.activo:
            self.x = self.x[-12:]
            if arriba and len(self.x) >= 2 and alta(np.stack(self.x[-2:])).all():
                self._nueva_secuencia()
                self.activo, self.ini = True, max(0, len(self.x) - 3)
                return [{"tipo": "estado", "estado": "leyendo"}]
            return []
        self.abajo = 0 if arriba else self.abajo + 1
        self.contador += 1
        oracion = self.modo == "oraciones" and not self.ensenar
        if self.abajo >= (Ajustes.fin_oracion if oracion else Ajustes.fin):
            return self._cerrar()
        if not oracion:
            ini = self._tramo_activo()
            if self.contador > 12 and self._inmovil(11):
                # Manos arriba pero detenidas: la seña terminó; se espera movimiento.
                if not self.quieta:
                    self.quieta = True
                    return self._cerrar(seguir=True)
                return []
            if self.quieta:
                self.quieta = False
                self.ini, self.contador = len(self.x) - 4, 4
            if len(self.x) > 75:
                self.x = self.x[-75:]
                self.ini = max(0, self.ini - 1)
            if self.contador % 3 or self.contador < 7:
                return []
            return self._hipotesis(ini)
        if self.contador % 3 or self.contador < 7:
            return []
        return self._seguir_oracion()

    def _tramo_activo(self):
        return self.ini

    def _inmovil(self, n):
        a = np.stack(self.x[-n:])
        hay = np.isfinite(a[:, [0, 63]])
        if (hay.any(0) & ~hay.all(0)).any() or not hay.any():
            return False
        ancho = np.nanmedian(np.abs(a[:, 130] - a[:, 132]))
        ancho = ancho if np.isfinite(ancho) and ancho > 1e-3 else 0.4
        puntos = np.concatenate([a[:, [c, c + 1, c + 24, c + 25, c + 60, c + 61]] for c in (0, 63) if hay[0, c // 63]], 1)
        return float(np.ptp(puntos, axis=0).max()) < 0.10 * ancho

    def _rasgos(self, a=0):
        return a_rasgos(rellenar(ordenar_manos(np.stack(self.x[a:]))))

    # ------------------------------------------------------------ palabras
    def _hipotesis(self, ini):
        r = self._rasgos(ini)
        ven = [r] + [r[-n:] for n in (16, 26) if len(r) > n + 3]
        p = self.m.senas.probabilidades(ven)[:, :-1]
        q = p[p.max(1).argmax()]
        return [{"tipo": "hipotesis", "top": self._top(q)}]

    def _top(self, p, n=3):
        return [publica(self.m.senas.info[i], p[i]) for i in np.argsort(-p)[:n]]

    def _cerrar(self, seguir=False):
        """Las manos bajaron (o se detuvieron): decide la seña o la oración."""
        fin = len(self.x) - self.abajo
        oracion = self.modo == "oraciones" and not self.ensenar
        if oracion:
            ev = self._seguir_oracion(final=True)
            self._nueva_secuencia()
            return ev
        seg = np.stack(self.x[self.ini:fin]) if fin - self.ini > 0 else np.zeros((0, CRUDO), np.float32)
        if seguir:
            seg = seg[:-7] if len(seg) > 16 else seg
        else:
            self.activo = False
        if len(seg) < 6:
            return [{"tipo": "estado", "estado": "espera"}] if not seguir else []
        r = a_rasgos(rellenar(ordenar_manos(seg)))
        if self.ensenar:
            e = self.ensenar
            n = self.m.mias.agregar(e["es"], e["en"], r)
            e["van"] += 1
            hecho = e["van"] >= e["total"]
            if hecho:
                self.ensenar = None
            return [{"tipo": "ejemplo", "van": e["van"], "total": e["total"], "guardados": n, "fin": hecho, "es": e["es"]}]
        n = len(r)
        c = max(1, round(n * 0.12))
        ven = [r, r[c:], r[:-c], r[c:-c]] if n >= 12 else [r]
        mia, par = self.m.mias.buscar(ven)
        if mia is not None and par >= Ajustes.parecido:
            return [{"tipo": "palabra", "sena": publica(mia, min(par, 0.99)), "otras": []}]
        p = self.m.senas.probabilidades(ven).mean(0)
        top = self._top(p[:-1], 4)
        if top[0]["prob"] >= self.m.senas.umbral:
            return [{"tipo": "palabra", "sena": top[0], "otras": top[1:]}]
        if p[-1] > 0.75 and seguir:
            return []
        return [{"tipo": "duda", "otras": top}]

    # ----------------------------------------------------------- oraciones
    def _seguir_oracion(self, final=False):
        if len(self.x) - self.ini > 150:                     # ~10 s: se fija lo más antiguo
            sol = self._dividir()
            viejas = [s for s in sol if s[1] < len(self.x) - 60]
            if viejas:
                self.fijas += [s[2] for s in viejas]
                corte = viejas[-1][1]
            else:
                corte = len(self.x) - 100
            self.x = self.x[corte:]
            self.ini, self.prob = 0, {(a - corte, b - corte): p for (a, b), p in self.prob.items() if a >= corte}
        fin = len(self.x) - (self.abajo if final else 0)
        desde = max(self.ini, fin - 60)
        r = self._rasgos(desde)
        claves, ven = [], []
        finales = [fin] if final else [fin - 2, fin]
        for b in finales:
            for n in LARGOS:
                a = b - n
                if a >= desde and (a, b) not in self.prob:
                    claves.append((a, b)); ven.append(r[a - desde:b - desde])
        if final and fin - self.ini >= 6 and fin - self.ini < 45:
            claves.append((self.ini, fin)); ven.append(r[self.ini - desde:] if self.abajo == 0 else r[self.ini - desde:fin - desde])
        if ven:
            p = self.m.senas.probabilidades(ven)
            for k, (a, b) in enumerate(claves):
                i = int(p[k, :-1].argmax())
                s, q = self.m.senas.info[i], float(p[k, i])
                if self.m.mias.matriz is not None:
                    mia, par = self.m.mias.buscar([ven[k]])
                    if par >= Ajustes.parecido:
                        s, q = mia, par
                self.prob[(a, b)] = (publica(s, q), q)
        senas = self.fijas + [s[2] for s in self._dividir()]
        if final and not senas:
            return [{"tipo": "estado", "estado": "espera"}]
        return [{"tipo": "oracion", "final": final, "senas": senas, "texto": redactar(senas)}]

    def _dividir(self):
        """Programación dinámica: subconjunto de ventanas sin solape con mayor puntaje."""
        por_fin = {}
        for (a, b), (s, q) in self.prob.items():
            if q > Ajustes.theta:
                por_fin.setdefault(b, []).append((a, s, (q - Ajustes.theta) * ((b - a) / 15.0) ** Ajustes.alfa))
        n = len(self.x)
        mejor, ult = [0.0] * (n + 1), [None] * (n + 1)
        for j in range(1, n + 1):
            mejor[j] = mejor[j - 1]
            for a, s, g in por_fin.get(j, ()):
                if a >= 0 and mejor[a] + g > mejor[j]:
                    mejor[j], ult[j] = mejor[a] + g, (a, s)
        sol, j = [], n
        while j > 0:
            if ult[j] is None:
                j -= 1
            else:
                a, s = ult[j]; sol.append((a, j, s)); j = a
        sol.reverse()
        limpia = []
        for s in sol:                                        # la misma seña seguida es una sola
            if limpia and limpia[-1][2]["id"] == s[2]["id"]:
                limpia[-1] = (limpia[-1][0], s[1], max(limpia[-1][2], s[2], key=lambda q: q["prob"]))
            else:
                limpia.append(s)
        return limpia

    # -------------------------------------------------------------- letras
    def _reiniciar_letra(self):
        self.suave, self.cuenta, self.actual = None, 0, None
        self.ultima, self.pos_ultima, self.hace = None, None, 99
        self.sin_mano, self.traza, self.libre = 0, [], True

    def _paso_letra(self):
        v = self.x[-1]
        manos = [v[c:c + 63].reshape(21, 3) for c in (0, 63) if np.isfinite(v[c])]
        if manos and alta(v[None])[0]:
            # La mano que deletrea es la más alta; la otra suele descansar.
            mano = min(manos, key=lambda m: m[:, 1].mean())
        else:
            self.sin_mano += 1
            self.traza = []
            self.hace += 1
            if self.sin_mano == 4:
                self.suave, self.cuenta, self.actual, self.libre = None, 0, None, True
            if self.sin_mano == 14 and self.palabra:
                return self.terminar_palabra()
            return [{"tipo": "letra_viva", "top": []}] if self.sin_mano == 4 else []
        self.sin_mano = 0
        self.hace += 1
        esc = float(np.linalg.norm(mano[9] - mano[0])) + 1e-4
        self.traza = (self.traza + [(mano[8, :2].copy(), mano[20, :2].copy(), mano[0, :2].copy(), esc)])[-18:]
        p, _, _ = self.m.letras.predecir([mano])
        self.suave = p if self.suave is None else 0.55 * self.suave + 0.45 * p
        clases = self.m.letras.clases
        orden = np.argsort(-self.suave)[:3]
        letra, conf = clases[orden[0]], float(self.suave[orden[0]])
        ev = []
        esc_m = float(np.median([q[3] for q in self.traza]))
        rec = lambda k, n: np.array([q[k] for q in self.traza[-n:]]) / esc_m
        velocidad = np.linalg.norm(np.diff(rec(2, 4), axis=0), axis=1).mean() if len(self.traza) > 3 else 9.0
        punta = np.linalg.norm(np.diff(rec(0, 4), axis=0), axis=1).mean() if len(self.traza) > 3 else 9.0
        trazo = self._trazo(rec, mano)
        if trazo:
            ev += self._aceptar(trazo, 0.9, mano, esc)
            self.traza, self.cuenta = [], 0
        elif letra == self.actual:
            self.cuenta += 1
        else:
            self.actual, self.cuenta = letra, 1
        if letra != self.ultima and self.cuenta >= 3:
            self.libre = True
        if self.pos_ultima is not None and letra == self.ultima and \
                np.linalg.norm(mano[0, :2] - self.pos_ultima) / esc > 0.7:
            self.libre = True                                # letra doble: la mano se desplaza
        quieta = velocidad < 0.09 and punta < 0.13
        if not quieta:
            self.cuenta = min(self.cuenta, 2)
        salida = letra
        if letra == "J":
            salida = "I"                                     # J y Z solo valen con su trazo
        if not trazo and quieta and self.cuenta >= 6 and conf >= 0.55 and letra != "Z" \
                and (salida != self.ultima or self.libre):
            ev += self._aceptar(salida, conf, mano, esc)
        if self.contador_letra():
            ev.append({"tipo": "letra_viva", "top": [{"letra": clases[i], "prob": round(float(self.suave[i]), 3)} for i in orden],
                       "avance": min(1.0, self.cuenta / 6) if conf >= 0.55 and (salida != self.ultima or self.libre) else 0})
        return ev

    def contador_letra(self):
        self.contador += 1
        return self.contador % 2 == 0

    def _trazo(self, rec, mano):
        if len(self.traza) < 8 or self.hace < 6 and self.ultima != "I":
            return None
        # Dedo extendido: la punta queda mucho más lejos de la muñeca que su nudillo.
        largo = lambda punta, nudillo: np.linalg.norm(mano[punta] - mano[0]) / (np.linalg.norm(mano[nudillo] - mano[0]) + 1e-4)
        indice, medio, anular, menique = largo(8, 5), largo(12, 9), largo(16, 13), largo(20, 17)
        if menique > 1.45 and max(indice, medio, anular) < 1.4 and self.ultima != "J":   # baja y engancha
            q = rec(1, 12); d = q - rec(2, 12)
            if q[-1, 1] - q[0, 1] > 0.35 and np.linalg.norm(d[-1] - d[0]) > 0.55:
                return "J"
        if indice > 1.5 and max(medio, anular, menique) < 1.4 and (self.ultima != "Z" or self.hace > 10):    # dibuja una Z
            q = rec(0, 18)
            dx = np.diff(q[:, 0]); dx = dx[np.abs(dx) > 0.05]
            cambios = int((np.diff(np.sign(dx)) != 0).sum()) if len(dx) > 2 else 0
            if cambios >= 2 and np.ptp(q[:, 0]) > 0.6 and q[-1, 1] - q[:, 1].min() > 0.35:
                return "Z"
        return None

    def _aceptar(self, letra, conf, mano, esc):
        if letra == "J" and self.ultima == "I" and self.hace < 20 and self.palabra.endswith("I"):
            self.palabra = self.palabra[:-1]                 # la I era el comienzo de la J
        if letra == "Z" and self.hace < 20 and self.palabra[-1:] in ("D", "G", "X") and self.palabra:
            self.palabra = self.palabra[:-1]
        self.palabra = (self.palabra + letra)[-24:]
        self.ultima, self.pos_ultima, self.libre, self.hace = letra, mano[0, :2].copy(), False, 0
        return [{"tipo": "letra", "letra": letra, "prob": round(conf, 3), "palabra": self.palabra,
                 "sugerencias": sugerir(self.palabra, 4)}]

    def borrar_letra(self):
        self.palabra = self.palabra[:-1]
        self.ultima, self.libre = None, True
        return [{"tipo": "letra", "letra": None, "palabra": self.palabra, "sugerencias": sugerir(self.palabra, 4) if self.palabra else []}]

    def terminar_palabra(self):
        if not self.palabra:
            return []
        mejor, otras = completar(self.palabra, 4) if len(self.palabra) > 1 else (None, [])
        ev = {"tipo": "deletreada", "texto": self.palabra.lower(), "sugerencias": [o for o in otras if o != self.palabra.lower()][:4]}
        self.palabra = ""
        self._reiniciar_letra()
        return [ev]
