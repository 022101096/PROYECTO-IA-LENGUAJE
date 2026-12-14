"""Convierte la secuencia de señas en una oración natural en español y en inglés.

La gramática ASL omite artículos y el verbo ser/estar, y suele dejar la palabra
interrogativa al final (YOUR NAME WHAT). Estas reglas cubren frases cotidianas
cortas; lo que no encaja se deja en el orden en que se hizo.
"""
from __future__ import annotations

PERSONA = {"i": 0, "you": 1, "he / she": 2, "we": 3, "they": 4}
SUJ_ES = ["yo", "tú", "él/ella", "nosotros", "ellos"]
SUJ_EN = ["I", "you", "he/she", "we", "they"]
SER_EN = ["am", "are", "is", "are", "are"]
FUE_EN = ["was", "were", "was", "were", "were"]
ESTAR = ["estoy", "estás", "está", "estamos", "están"]
SER = ["soy", "eres", "es", "somos", "son"]
ESTUVE = ["estuve", "estuviste", "estuvo", "estuvimos", "estuvieron"]
FUI = ["fui", "fuiste", "fue", "fuimos", "fueron"]
IR = ["voy", "vas", "va", "vamos", "van"]
REFLEJO = ["me", "te", "se", "nos", "se"]

# Presente irregular: yo, tú, él, nosotros, ellos.
PRES = {k: v.split() for k, v in {
    "querer": "quiero quieres quiere queremos quieren", "tener": "tengo tienes tiene tenemos tienen",
    "saber": "sé sabes sabe sabemos saben", "entender": "entiendo entiendes entiende entendemos entienden",
    "pensar": "pienso piensas piensa pensamos piensan", "recordar": "recuerdo recuerdas recuerda recordamos recuerdan",
    "ver": "veo ves ve vemos ven", "oír": "oigo oyes oye oímos oyen", "decir": "digo dices dice decimos dicen",
    "ir": "voy vas va vamos van", "venir": "vengo vienes viene venimos vienen", "salir": "salgo sales sale salimos salen",
    "conducir": "conduzco conduces conduce conducimos conducen", "volar": "vuelo vuelas vuela volamos vuelan",
    "jugar": "juego juegas juega jugamos juegan", "dormir": "duermo duermes duerme dormimos duermen",
    "despertar": "despierto despiertas despierta despertamos despiertan", "sentar": "siento sientas sienta sentamos sientan",
    "empezar": "empiezo empiezas empieza empezamos empiezan", "hacer": "hago haces hace hacemos hacen",
    "dar": "doy das da damos dan", "obtener": "obtengo obtienes obtiene obtenemos obtienen",
    "traer": "traigo traes trae traemos traen", "cerrar": "cierro cierras cierra cerramos cierran",
    "encontrar": "encuentro encuentras encuentra encontramos encuentran", "perder": "pierdo pierdes pierde perdemos pierden",
    "poder": "puedo puedes puede podemos pueden", "conocer": "conozco conoces conoce conocemos conocen",
    "reír": "río ríes ríe reímos ríen", "sonreír": "sonrío sonríes sonríe sonreímos sonríen",
    "sentir": "siento sientes siente sentimos sienten", "creer": "creo crees cree creemos creen",
    "mostrar": "muestro muestras muestra mostramos muestran", "enviar": "envío envías envía enviamos envían",
    "elegir": "elijo eliges elige elegimos eligen", "morir": "muero mueres muere morimos mueren"}.items()}
PAS = {k: v.split() for k, v in {
    "querer": "quise quisiste quiso quisimos quisieron", "tener": "tuve tuviste tuvo tuvimos tuvieron",
    "saber": "supe supiste supo supimos supieron", "ver": "vi viste vio vimos vieron",
    "oír": "oí oíste oyó oímos oyeron", "leer": "leí leíste leyó leímos leyeron", "decir": "dije dijiste dijo dijimos dijeron",
    "ir": "fui fuiste fue fuimos fueron", "venir": "vine viniste vino vinimos vinieron",
    "conducir": "conduje condujiste condujo condujimos condujeron", "dormir": "dormí dormiste durmió dormimos durmieron",
    "hacer": "hice hiciste hizo hicimos hicieron", "dar": "di diste dio dimos dieron",
    "obtener": "obtuve obtuviste obtuvo obtuvimos obtuvieron", "traer": "traje trajiste trajo trajimos trajeron",
    "poder": "pude pudiste pudo pudimos pudieron", "reír": "reí reíste rio reímos rieron",
    "sonreír": "sonreí sonreíste sonrió sonreímos sonrieron", "sentir": "sentí sentiste sintió sentimos sintieron",
    "creer": "creí creíste creyó creímos creyeron", "elegir": "elegí elegiste eligió elegimos eligieron",
    "morir": "morí moriste murió morimos murieron"}.items()}
PAS_EN = {"eat": "ate", "drink": "drank", "have": "had", "know": "knew", "understand": "understood", "think": "thought",
          "forget": "forgot", "teach": "taught", "read": "read", "write": "wrote", "see": "saw", "hear": "heard", "say": "said",
          "go": "went", "come": "came", "leave": "left", "run": "ran", "drive": "drove", "fly": "flew", "sleep": "slept",
          "wake up": "woke up", "sit": "sat", "stand": "stood", "make": "made", "give": "gave", "take": "took", "get": "got",
          "bring": "brought", "buy": "bought", "sell": "sold", "pay": "paid", "find": "found", "lose": "lost", "can": "could",
          "meet": "met", "swim": "swam", "draw": "drew", "feel": "felt", "win": "won", "show": "showed", "send": "sent",
          "choose": "chose", "sing": "sang", "look for": "looked for", "stop": "stopped"}
NEGADOS = {"don't like": "like", "don't want": "want", "don't know": "know", "don't understand": "understand", "can't": "can"}
TRAS_TO = {"want", "need", "like", "love", "hate", "try", "start", "learn", "hope", "forget", "remember", "agree", "choose"}
ENLACE = {"learn": "a", "teach": "a", "start": "a", "go": "a", "come": "a", "help": "a", "play": "a", "try": "", "finish": "de"}
MODALES = TRAS_TO | {"can", "go", "come", "help", "finish", "stop", "practice"}
ESTADOS = {"happy", "sad", "angry", "tired", "sick", "hungry", "thirsty", "scared", "bored", "excited", "busy", "ready",
           "surprised", "nervous", "confused", "fine", "dirty", "free", "better", "wrong"}
LUGARES = {"school", "store", "hospital", "restaurant", "bathroom", "kitchen", "city", "church", "office", "university",
           "party", "class", "house", "bed"}
INCONTABLES = {"water", "coffee", "milk", "tea", "bread", "cheese", "meat", "fruit", "chocolate", "ice cream", "money",
               "music", "medicine", "pain", "time", "homework", "breakfast", "lunch", "dinner", "clothes", "shoes", "food",
               "pizza", "snow", "rain", "children", "people", "god", "true", "monday", "friday", "saturday", "sunday", "business"}
FAMILIA = {"mother", "father", "sister", "brother", "son", "daughter", "grandmother", "grandfather", "wife", "husband",
           "baby", "family", "friend", "teacher", "student", "doctor", "boss", "man", "woman", "boy", "girl", "person"}
TIEMPO = {"now", "today", "tomorrow", "yesterday", "morning", "afternoon", "night", "later", "soon", "before",
          "monday", "friday", "saturday", "sunday"}
FRECUENCIA = {"always", "never", "sometimes"}
TIEMPO_ES = {"morning": "en la mañana", "afternoon": "en la tarde", "night": "en la noche", "monday": "el lunes",
             "friday": "el viernes", "saturday": "el sábado", "sunday": "el domingo"}
TIEMPO_EN = {"morning": "in the morning", "afternoon": "in the afternoon", "night": "at night", "monday": "on Monday",
             "friday": "on Friday", "saturday": "on Saturday", "sunday": "on Sunday"}
CORTESIA = {"hello", "goodbye", "please", "thank you", "sorry", "welcome", "yes", "no", "ok", "congratulations",
            "i love you", "excuse me", "maybe"}


def _quitar(inf):
    return (inf[:-2], True) if inf.endswith("se") and inf[-4:-2] in ("ar", "er", "ir") else (inf, False)


def conjugar(inf: str, p: int, pasado: bool = False) -> str:
    partes = inf.split(" ", 1)
    base, refl = _quitar(partes[0])
    tabla = PAS if pasado else PRES
    if base in tabla:
        v = tabla[base][p]
    else:
        r, t = base[:-2], base[-2:].replace("í", "i")
        if pasado:
            f = ["é", "aste", "ó", "amos", "aron"] if t == "ar" else ["í", "iste", "ió", "imos", "ieron"]
            if p == 0 and t == "ar":
                r = r[:-1] + {"c": "qu", "g": "gu", "z": "c"}.get(r[-1], r[-1]) if r[-1] != "u" else r
        else:
            f = {"ar": ["o", "as", "a", "amos", "an"], "er": ["o", "es", "e", "emos", "en"], "ir": ["o", "es", "e", "imos", "en"]}[t]
        v = r + f[p]
    return " ".join(([REFLEJO[p]] if refl else []) + [v] + partes[1:])


def infinitivo(inf: str, p: int) -> str:
    base, refl = _quitar(inf)
    return base + (REFLEJO[p] if refl else "")


def _tercera(v):
    v, _, resto = v.partition(" ")
    v = {"have": "has", "go": "goes", "try": "tries", "fly": "flies", "cry": "cries", "study": "studies", "can": "can"}.get(
        v, v + ("es" if v.endswith(("s", "sh", "ch", "x", "o")) else "s"))
    return v + (" " + resto if resto else "")


def _pasado_en(v):
    if v in PAS_EN:
        return PAS_EN[v]
    v, _, resto = v.partition(" ")
    v = v + "d" if v.endswith("e") else (v[:-1] + "ied" if v.endswith("y") and v[-2] not in "aeiou" else v + "ed")
    return v + (" " + resto if resto else "")


def _femenino(adj):
    return adj[:-1] + "a" if adj.endswith("o") else (adj + "a" if adj.endswith("or") and adj != "mejor" else adj)


def _limpiar(s, pregunta, es):
    s = " ".join(s.split()).replace(" ,", ",").strip(" ,")
    for a, b in ((" a el ", " al "), (" de el ", " del ")):
        s = (" " + s + " ").replace(a, b).strip() if es else s
    if not s:
        return ""
    s = s[0].upper() + s[1:]
    return (("¿" if es else "") + s + "?") if pregunta else s + "."


def _fija(s):
    """Expresiones cuyo orden o verbo cambia del todo entre idiomas."""
    k = [x["id"] for x in s]
    if k[:2] == ["my", "name"] and len(s) >= 3:
        n = " ".join(x["es"] for x in s[2:])
        return "me llamo " + n, "my name is " + n
    if len(k) == 3 and k[0] in PERSONA and k[2] in PERSONA and k[0] != k[2] and s[1]["tipo"] == "v" \
            and k[1] not in ("like", "don't like", "go", "come"):
        p, q = PERSONA[k[0]], PERSONA[k[2]]
        v = conjugar(s[1]["es"].removeprefix("no "), p)
        n = s[1]["en"]
        if p == 2:
            n = n.replace("don't", "doesn't") if k[1] in NEGADOS else _tercera(n)
        return (("" if p in (0, 1, 3) else SUJ_ES[p] + " ") + ("no " if k[1] in NEGADOS else "")
                + ["me", "te", "lo/la", "nos", "los"][q] + " " + v,
                SUJ_EN[p] + " " + n + " " + ["me", "you", "him/her", "us", "them"][q])
    if k in (["help", "i"], ["you", "help", "i"]):
        return "ayúdame", "help me"
    return None


def _cerrar(saludo, final, preg, es, en):
    def montar(cuerpo, idioma):
        a = ", ".join(x[idioma] for x in saludo); z = ", ".join(x[idioma] for x in final)
        c = " ".join(w for w in cuerpo if w)
        if idioma == "es":                               # el verbo ya indica la persona
            for pr in ("yo", "tú", "nosotros"):
                c = (" " + c + " ").replace(f" {pr} ", " ").strip() if " " in c else c
        if c and idioma == "es" and preg:
            return (a[0].upper() + a[1:] + ". " if a else "") + _limpiar(c + (", " + z if z else ""), True, True)
        if c and preg:
            return (a[0].upper() + a[1:] + ". " if a else "") + _limpiar(c + (", " + z if z else ""), True, False)
        return _limpiar(", ".join(p for p in (a, c, z) if p), False, idioma == "es")
    return {"es": montar(es, "es"), "en": montar(en, "en")}


def redactar(senas: list[dict]) -> dict:
    """``senas``: dicts con id, es, en, tipo (las deletreadas usan tipo 'nombre')."""
    s = []
    for x in senas:
        if not s or s[-1]["id"] != x["id"]:
            s.append(x)
    if not s:
        return {"es": "", "en": ""}
    if len(s) == 1:
        preg = s[0]["tipo"] == "q"
        return {"es": _limpiar(s[0]["es"], preg, True), "en": _limpiar(s[0]["en"], preg, False)}
    ids = [x["id"] for x in s]
    saludo = []
    while s and s[0]["id"] in CORTESIA:
        saludo.append(s.pop(0))
    final = []
    while s and s[-1]["id"] in CORTESIA:
        final.insert(0, s.pop())
    fija = _fija(s)
    if fija or (s and saludo and all(x["tipo"] in ("n", "nf") for x in s)):
        es0, en0 = fija or (" ".join(x["es"] for x in s), " ".join(x["en"] for x in s))
        junta = lambda m, i: _limpiar(", ".join([x[i] for x in saludo] + [m] + [x[i] for x in final]), False, i == "es")
        return {"es": junta(es0, "es"), "en": junta(en0, "en")}
    preg = next((x for x in s if x["tipo"] == "q"), None)
    s = [x for x in s if x is not preg]
    tiempo = [x for x in s if x["id"] in TIEMPO and not (preg and len(s) == 1)]
    s = [x for x in s if x not in tiempo]
    pasado, futuro = "yesterday" in ids or "before" in ids, "tomorrow" in ids or "later" in ids or "soon" in ids
    es, en = [], []
    persona, sujeto_puesto, verbo, prev, frec = None, False, None, None, None
    negar = False
    tiene_verbo = any(x["tipo"] == "v" for x in s)
    copula_es = copula_en = None

    def sujeto_de(i):
        """Persona del sujeto al comienzo: pronombre o sustantivo."""
        return PERSONA.get(s[i]["id"], 2)

    for i, x in enumerate(s):
        t, e, n = x["tipo"], x["es"], x["en"]
        k = x["id"]
        sig = s[i + 1] if i + 1 < len(s) else None
        if t == "pron":
            if persona is None or (prev and prev["id"] in ("and", "or", "but", "because", "if")):
                persona, verbo = PERSONA[k], None
                if not (preg and not tiene_verbo):
                    es.append(SUJ_ES[persona]); en.append(SUJ_EN[persona])
            else:
                es.append("a " + ["mí", "ti", "él/ella", "nosotros", "ellos"][PERSONA[k]] if verbo is not None else SUJ_ES[PERSONA[k]])
                en.append(["me", "you", "him/her", "us", "them"][PERSONA[k]])
        elif k == "not" or (k == "no" and tiene_verbo):
            negar = True
        elif k in FRECUENCIA:
            es.append(e); en.append(n)
        elif t == "v":
            if persona is None and prev is not None and prev["tipo"] in ("n", "nf", "nombre"):
                persona = 2
            p = 0 if persona is None else persona
            if prev is not None and prev["tipo"] == "adj" and verbo is None:
                es.append("y"); en.append("and")
            base, nb = k, negar
            inf = e[3:] if e.startswith("no ") and k in NEGADOS else e
            if k in NEGADOS:
                base, nb = NEGADOS[k], not negar
            negar = False
            enbase = base if base in NEGADOS.values() else n
            if verbo is not None and verbo in MODALES:
                en_prep = "" if verbo in ("can", "help") or verbo == "go" and False else "to "
                es.append((ENLACE.get(verbo, "") + " " + ("no " if nb else "") + infinitivo(inf, p)).strip())
                en.append(en_prep + enbase)
            else:
                no_es = "no " if nb else ""
                if inf == "gustar":
                    plural = sig is not None and sig["id"] in ("shoes", "children")
                    pr = ["me", "te", "le", "nos", "les"][p]
                    if es and es[-1] == SUJ_ES[p]:
                        es[-1] = "" if p != 2 else "a él/ella"
                    v = ("gustaron" if plural else "gustó") if pasado else ("gustan" if plural else "gusta")
                    es.append(no_es + pr + " " + v)
                elif futuro:
                    es.append(no_es + IR[p] + " a " + infinitivo(inf, p))
                else:
                    es.append(no_es + conjugar(inf, p, pasado))
                if persona is None and not preg:
                    en.append("I")
                if base == "can":
                    en.append("couldn't" if nb and pasado else "can't" if nb else "could" if pasado else "can")
                elif preg:
                    en.append(enbase)
                elif futuro:
                    en.append(("won't " if nb else "will ") + enbase)
                elif nb:
                    en.append(("didn't " if pasado else "doesn't " if p == 2 else "don't ") + enbase)
                else:
                    en.append(_pasado_en(enbase) if pasado else _tercera(enbase) if p == 2 else enbase)
            verbo = base
        elif t == "adj":
            sustantivo = sig is not None and sig["tipo"] in ("n", "nf")
            if sustantivo:                                # adjetivo antes del nombre
                x2 = dict(sig); fem = sig["tipo"] == "nf"
                es.append(("" if sig["id"] in INCONTABLES else "una " if fem else "un ") + sig["es"] + " " + (_femenino(e) if fem else e))
                en.append(("" if sig["id"] in INCONTABLES else "a " if n[0].lower() not in "aeiou" else "an ") + n + " " + sig["en"])
                sig["_hecho"] = True; x = x2
            else:
                if persona is None and prev is not None and prev["tipo"] in ("n", "nf"):
                    persona = 2
                p = persona
                fem = prev is not None and prev["tipo"] == "nf"
                forma = _femenino(e) if fem else e
                if prev is not None and prev["tipo"] == "adj":
                    es.append("y " + forma); en.append("and " + n)
                elif verbo in (None,) and p is not None:
                    est = k in ESTADOS
                    c = (ESTUVE if est else FUI) if pasado else (ESTAR if est else SER)
                    if k in ("hungry", "thirsty"):
                        h = PAS["tener"] if pasado else PRES["tener"]
                        es.append(("no " if negar else "") + h[p] + (" hambre" if k == "hungry" else " sed"))
                    elif k in ("hot", "cold") and prev is not None and prev["tipo"] == "pron":
                        h = PAS["tener"] if pasado else PRES["tener"]
                        es.append(("no " if negar else "") + h[p] + (" calor" if k == "hot" else " frío"))
                    elif futuro:
                        es.append(("no " if negar else "") + IR[p] + (" a estar " if est else " a ser ") + forma)
                    else:
                        es.append(("no " if negar else "") + c[p] + " " + (forma + "s" if p > 2 and forma[-1] in "aeo" else forma))
                    ser = "will be" if futuro else (FUE_EN if pasado else SER_EN)[p]
                    en.append(ser + (" not " if negar else " ") + n)
                    negar = False
                else:
                    es.append(forma); en.append(n)
        elif t == "pos":
            es.append(e + ("a" if e == "nuestro" and sig is not None and sig["tipo"] == "nf" else "")); en.append(n)
        elif t in ("n", "nf"):
            if x.get("_hecho"):
                prev = x; continue
            fem, pos = t == "nf", prev is not None and prev["tipo"] == "pos"
            if persona is None and verbo is None and not preg:
                persona = 2
            if verbo is None and prev is not None and prev["tipo"] == "pron" and not tiene_verbo:
                es.append((SER[persona]) + " " + e); en.append(SER_EN[persona] + (" a " if n[0] not in "aeiou" else " an ") + n)
            elif pos:
                es.append(e); en.append(n)
            elif k == "home":
                es.append("a casa" if verbo in ("go", "come", "walk", "drive", "run") else "en casa"); en.append("home")
            elif verbo in ("go", "come", "walk", "drive", "run", "travel", "arrive") and k not in INCONTABLES:
                es.append("a " + ("la " if fem else "el ") + e); en.append(("to " if verbo != "arrive" else "at ") + ("" if k == "school" else "the ") + n)
            elif verbo in ("work", "study", "live", "stay", "learn", "sleep", "eat", "wait") and k in LUGARES:
                es.append("en " + ("la " if fem else "el ") + e); en.append("at " + ("" if k == "school" else "the ") + n)
            elif prev is not None and prev["tipo"] == "nombre":
                es.append(e); en.append(n)
            elif verbo is not None and k not in INCONTABLES:
                persona_obj = "a " if k in FAMILIA and verbo not in ("have", "want", "need") else ""
                art = ("la " if fem else "el ") if k in FAMILIA and persona_obj else ("una " if fem else "un ")
                es.append(persona_obj + art + e); en.append(("the " if persona_obj else "an " if n[0] in "aeiou" else "a ") + n)
            elif verbo is not None:
                art = ("la " if fem else "el ") if verbo in ("like", "don't like", "love", "hate") else ""
                es.append(art + e); en.append(n)
            else:
                es.append(("la " if fem else "el ") + e); en.append("the " + n)
        else:
            es.append(e); en.append(n)
        prev = x

    if preg:
        q = preg["id"]
        if tiene_verbo:
            p = 1 if persona is None else persona
            suj = SUJ_EN[p]
            if persona == 2 and not any(x["id"] == "he / she" for x in s):   # el sujeto es un sustantivo
                suj = next((w for w, x in zip(en, s) if x["tipo"] in ("n", "nf", "nombre")), suj)
                i_s = en.index(suj) if suj in en else 0
                suj = " ".join(en[:i_s + 1]); en = en[i_s + 1:]
                es = es[i_s + 1:] + es[:i_s + 1]
            resto_en = [w for w in en if w != suj]
            aux = "can" if resto_en and resto_en[0] in ("can", "can't") else ("did" if pasado else "will" if futuro else "does" if p == 2 else "do")
            if aux == "can":
                aux = resto_en.pop(0)
            if persona is None:
                es = [es_ for es_ in es]
            sust = [w for w in ([] if persona is not None else [])]
            en = [preg["en"], aux, suj] + sust + resto_en
            es = [preg["es"]] + [w for w in es if w not in SUJ_ES]
        else:
            plural = persona in (3, 4)
            p = 2 if persona is None else persona
            nombre = any(x["id"] == "name" for x in s)
            if q == "what" and nombre:
                pos = next((x["id"] for x in s if x["tipo"] == "pos"), "your")
                es = ["cómo", {"my": "me llamo", "your": "te llamas", "our": "nos llamamos"}[pos]]
                en = ["what is", pos, "name"]
            else:
                if any(x["tipo"] == "adj" for x in s) and persona is not None:
                    suj = SUJ_EN[p] if any(x["tipo"] == "pron" for x in s) else None
                    ser = SER_EN[p]
                    cuerpo = " ".join(w for w in en if w != suj)
                    if suj:
                        en = [preg["en"], ser, suj, cuerpo.replace(ser + " ", "", 1)]
                    else:
                        en = [preg["en"], ser, cuerpo.replace(" " + ser + " ", " ", 1)]
                    es = [preg["es"]] + [w for w in es if w not in SUJ_ES]
                    return _cerrar(saludo, final, preg, es + [TIEMPO_ES.get(x["id"], x["es"]) for x in tiempo],
                                   en + [TIEMPO_EN.get(x["id"], x["en"]) for x in tiempo])
                cop = (ESTAR if q in ("where", "how") else SER)[p]
                en = [preg["en"], SER_EN[p]] + ([SUJ_EN[p]] if persona is not None else []) + en
                es = [preg["es"], cop] + es
    ti_es = [TIEMPO_ES.get(x["id"], x["es"]) for x in tiempo]
    ti_en = [TIEMPO_EN.get(x["id"], x["en"]) for x in tiempo]
    if preg:
        es, en = es + ti_es, en + ti_en
    elif es:
        es, en = ti_es + es, en + ti_en
    else:
        es, en = ti_es, ti_en
    return _cerrar(saludo, final, preg, es, en)
