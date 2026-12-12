"""Autocompletado y corrección de palabras para el deletreo en vivo.

El modelo ASL reconoce letras; este módulo convierte esas letras en palabras y
oraciones reales. Usa la frecuencia de uso del español (wordfreq) para ordenar
las candidatas y tolera errores de una o dos letras.
"""
from __future__ import annotations

import difflib
import unicodedata
from functools import lru_cache

from wordfreq import top_n_list, zipf_frequency

# Palabras cotidianas y verbos que deben existir aunque no estén entre las más
# frecuentes del corpus (útiles para la demo de lengua de señas).
EXTRA = """
hola buenos dias buenas tardes buenas noches gracias por favor perdón perdóname
sí no tal vez claro vale okay
yo tú él ella nosotros usted ustedes ellos ellas
mi tu su nuestro mis tus sus
comer beber tomar desayunar almorzar cenar cocinar
ir venir llegar salir entrar caminar correr viajar volver
querer necesitar poder deber saber conocer pensar sentir amar odiar gustar
hablar decir contar preguntar responder escuchar oír ver mirar leer escribir
estudiar aprender enseñar trabajar descansar dormir despertar levantarse bañarse
comprar vender pagar costar ayudar cuidar limpiar lavar cocinar
tener hacer poner dar recibir llevar traer comprar
agua comida pan leche café té jugo fruta manzana arroz pollo carne
casa escuela trabajo oficina tienda hospital baño cocina cuarto calle ciudad
amigo amiga familia madre padre hermano hermana hijo hija esposo esposa
hoy mañana ayer ahora después antes siempre nunca tarde temprano
bien mal feliz triste cansado enfermo contento enojado tranquilo
amor ayuda casa tiempo dinero libro teléfono música película juego
dos tres cuatro cinco seis siete ocho nueve diez
lunes martes miércoles jueves viernes sábado domingo
""".split()

# Formas con tilde que conviene devolver aunque el usuario deletree sin ella.
ACENTOS = {
    "si": "sí",
    "tu": "tú",
    "el": "él",
    "mas": "más",
    "perdon": "perdón",
    "adios": "adiós",
    "manana": "mañana",
    "tambien": "también",
    "despues": "después",
    "aqui": "aquí",
    "alli": "allí",
    "esta": "está",
    "estan": "están",
    "como": "cómo",
    "que": "qué",
    "quien": "quién",
    "donde": "dónde",
    "cuando": "cuándo",
    "porque": "porqué",
    "sabado": "sábado",
    "miercoles": "miércoles",
    "telefono": "teléfono",
    "cafe": "café",
    "dia": "día",
    "papa": "papá",
    "mama": "mamá",
    "nino": "niño",
    "nina": "niña",
    "anos": "años",
    "facil": "fácil",
    "dificil": "difícil",
    "musica": "música",
    "pelicula": "película",
    "proximo": "próximo",
    "proxima": "próxima",
}


def _sin_acentos(texto: str) -> str:
    return "".join(
        c for c in unicodedata.normalize("NFD", texto)
        if unicodedata.category(c) != "Mn"
    )


class _Trie:
    __slots__ = ("hijos", "palabra", "peso")

    def __init__(self):
        self.hijos = {}
        self.palabra = None
        self.peso = 0.0

    def insertar(self, palabra: str, peso: float):
        nodo = self
        for letra in palabra:
            nodo = nodo.hijos.setdefault(letra, _Trie())
        nodo.palabra = palabra
        nodo.peso = peso


@lru_cache(maxsize=1)
def lexico():
    """Devuelve (palabras, trie, mapa sin-acentos -> forma correcta)."""
    palabras = {}

    def agregar(palabra: str, peso: float):
        palabra = palabra.strip().lower()
        if len(palabra) < 1 or len(palabra) > 24:
            return
        if not all(c.isalpha() or c in "áéíóúüñ" for c in palabra):
            return
        clave = _sin_acentos(palabra)
        if not clave:
            return
        if palabra not in palabras or peso > palabras[palabra]:
            palabras[palabra] = float(peso)

    for i, palabra in enumerate(top_n_list("es", 40000)):
        agregar(palabra, 9.0 - i / 5000.0)
    # Un pequeño vocabulario inglés para quien deletree palabras en inglés.
    for i, palabra in enumerate(top_n_list("en", 8000)):
        agregar(palabra, 5.0 - i / 4000.0)

    for palabra in EXTRA:
        agregar(palabra, 7.5 + zipf_frequency(palabra, "es"))

    trie = _Trie()
    mapa = {}
    for palabra, peso in palabras.items():
        forma = ACENTOS.get(_sin_acentos(palabra), palabra)
        trie.insertar(_sin_acentos(palabra), peso)
        mapa.setdefault(_sin_acentos(palabra), forma)
        # Guarda también la forma con tilde si existe.
        mapa.setdefault(_sin_acentos(forma), forma)
    return tuple(sorted(palabras)), trie, mapa


def sugerir(prefijo: str, limite: int = 5):
    """Palabras que empiezan por el prefijo, ordenadas por frecuencia."""
    prefijo = _sin_acentos((prefijo or "").strip().lower())
    if not prefijo:
        return []
    _, trie, mapa = lexico()
    nodo = trie
    for letra in prefijo:
        nodo = nodo.hijos.get(letra)
        if nodo is None:
            return []
    resultados = []

    def recorrer(n, ruta):
        if len(resultados) >= 400:
            return
        if n.palabra is not None:
            forma = mapa.get(n.palabra, n.palabra)
            resultados.append((n.peso + (0.6 if forma == prefijo else 0.0), forma))
        for letra, hijo in n.hijos.items():
            recorrer(hijo, ruta + letra)

    recorrer(nodo, prefijo)
    resultados.sort(key=lambda x: (-x[0], len(x[1])))
    vistos = []
    for _, palabra in resultados:
        if palabra not in vistos:
            vistos.append(palabra)
        if len(vistos) >= limite:
            break
    return vistos


def completar(texto: str, limite: int = 4):
    """Corrige y completa una palabra deletreada; devuelve (mejor, candidatas)."""
    original = (texto or "").strip().lower()
    if not original:
        return None, []
    clave = _sin_acentos(original)
    _, _, mapa = lexico()
    palabras = lexico()[0]

    if clave in mapa:
        mejor = mapa[clave]
        candidatas = [mejor] + [p for p in sugerir(clave, limite + 1) if p != mejor]
        return mejor, candidatas[:limite]

    candidatas = sugerir(clave, limite)
    # Si no hay prefijo, busca palabras parecidas (errores de deletreo).
    if len(candidatas) < limite and len(clave) >= 3:
        parecidas = difflib.get_close_matches(
            clave, [_sin_acentos(p) for p in palabras], n=limite * 3, cutoff=0.62
        )
        for parecida in parecidas:
            forma = mapa.get(parecida, parecida)
            if forma not in candidatas:
                candidatas.append(forma)

    if not candidatas:
        return None, []

    def puntaje(palabra: str):
        base = _sin_acentos(palabra)
        parecido = difflib.SequenceMatcher(None, clave, base).ratio()
        frecuencia = zipf_frequency(palabra, "es")
        # Premia que conserve el prefijo y que no sea mucho más corta.
        premio_prefijo = 0.8 if base.startswith(clave) else 0.0
        castigo_largo = -0.8 if len(base) + 2 < len(clave) else 0.0
        return parecido * 2.0 + frecuencia * 0.35 + premio_prefijo + castigo_largo

    candidatas = sorted(dict.fromkeys(candidatas), key=puntaje, reverse=True)
    return candidatas[0], candidatas[:limite]


def formatear_oracion(texto: str) -> str:
    """Limpia espacios y pone mayúscula inicial."""
    limpio = " ".join((texto or "").split())
    if not limpio:
        return ""
    return limpio[0].upper() + limpio[1:]


def comando(texto: str):
    """Reconoce comandos dictados con letras (space/del) además de botones."""
    return (texto or "").strip().lower()
