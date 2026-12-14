import sys; from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.oraciones import redactar
from src.senas import vocabulario
V = {s["id"]: s for s in vocabulario()}
P = """i|want|eat
i|want|drink|water|please
hello|your|name|what
hello|my|name|@Ana
bathroom|where
you|go|where
i|go|school|tomorrow
yesterday|i|eat|pizza
i|don't understand
i|happy|today
she|like|coffee
we|need|help
my|mother|sick
you|want|drink|what
i|don't like|milk
i|love|you
you|how
i|learn|sign
they|work|hospital
i|hungry
tomorrow|we|travel
i|can't|sleep
thank you|friend
i|have|big|dog
he|doctor
what|you|want
i|not|know
house|big
help|i|please
yesterday|he|buy|car
i|look for|my|key
when|class|start
i|tired|want|sleep
i|like|eat|fruit
why|you|sad
you|live|where
father|work
i|go|home|now
where|my|phone
my|brother|want|eat
i|hate|rain
you|understand|i
i|not|happy
who|you
my|friend|deaf""".splitlines()
for l in P:
    t = []
    for k in l.split("|"):
        k = {"she": "he / she", "he": "he / she"}.get(k, k)
        t.append({"id": k, "es": k[1:], "en": k[1:], "tipo": "nombre"} if k[0] == "@" else dict(V[k]))
    r = redactar(t); print(f"{l:32s} {r['es']:42s} {r['en']}")
from src.oraciones import conjugar
for s in V.values():
    if s["tipo"] == "v": [conjugar(s["es"].removeprefix("no "), p, q) for p in range(5) for q in (0, 1)]
