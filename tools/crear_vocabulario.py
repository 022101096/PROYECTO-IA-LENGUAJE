"""Genera src/vocabulario.json: señas bilingües y sus glosas en ASL Citizen y WLASL.

Cada línea: inglés | español | glosas ASL Citizen | tipo [| etiquetas WLASL]
Tipos: pron, pos, v (verbo), n/nf (sustantivo masc./fem.), adj, adv, q, x (otros)
"""
import json
import random
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from descargar_asl_citizen import RAIZ, glosas  # noqa: E402

TABLA = """
I|yo|ME|pron|me,i
you|tú|YOU|pron
he / she|él / ella|HE|pron|he,she
we|nosotros|WE,US|pron|we,us
they|ellos|THEY1,THEY2|pron
my|mi|MY,MINE|pos|my,mine
your|tu|YOUR|pos
our|nuestro|OUR|pos
hello|hola|HELLO|x|hello,hi
goodbye|adiós|BYE|x|goodbye,bye
please|por favor|PLEASE|x
thank you|gracias|THANKYOU|x|thank you,thanks
sorry|perdón|SORRY|x
welcome|bienvenido|WELCOME1,WELCOME2|x
yes|sí|YES|x
no|no|NO|x
OK|de acuerdo|OK,ALRIGHT|x|ok
maybe|quizás|MAYBE|adv
congratulations|felicidades|CONGRATULATIONS|x
I love you|te amo|ILOVEYOU|x|i love you
excuse me|disculpa|EXCUSE|x|excuse
what|qué|WHAT1,WHAT2,W.H.A.T|q
who|quién|WHO|q
where|dónde|WHERE|q
when|cuándo|WHEN|q
why|por qué|WHY|q
how|cómo|HOW1,HOW2|q
which|cuál|WHICH|q
eat|comer|EAT1,EAT2|v|eat,food
drink|beber|DRINK1,DRINK2|v
want|querer|WANT1,WANT2|v
need|necesitar|NEED,MUST|v
have|tener|HAVE|v
like|gustar|LIKE|v
don't like|no gustar|DONTLIKE,DISLIKE|v|dislike
don't want|no querer|DONTWANT|v
don't know|no saber|DONTKNOW|v
don't understand|no entender|NOTUNDERSTAND|v
love|amar|LOVE|v
hate|odiar|HATE|v
know|saber|KNOW|v
understand|entender|UNDERSTAND|v
think|pensar|THINK|v
remember|recordar|REMEMBER1,REMEMBER2|v
forget|olvidar|FORGETFUL|v|forget
learn|aprender|LEARN|v
study|estudiar|STUDY|v
teach|enseñar|TEACH1,TEACH2|v
read|leer|READ|v
write|escribir|WRITE|v
see|ver|SEE|v
look|mirar|LOOKAT,WATCH|v|look,look at,watch
hear|oír|HEAR1,HEAR2|v
listen|escuchar|LISTEN|v
talk|hablar|TALK1,TALK2|v|talk,speak
say|decir|TELL|v|tell,say
ask|preguntar|ASK|v
answer|responder|ANSWER|v
sign|hacer señas|SIGN,SIGNLANGUAGE|v|sign,sign language
go|ir|GO|v
come|venir|COME,COMEHERE|v
leave|salir|LEAVE|v
arrive|llegar|ARRIVE|v
walk|caminar|WALK1,WALK2|v
run|correr|RUN1,RUN2|v
drive|conducir|DRIVE|v
travel|viajar|TRAVEL,TRIP1,TRIP2|v
fly|volar|FLY|v
work|trabajar|WORK|v
help|ayudar|HELP|v
play|jugar|PLAY|v
sleep|dormir|SLEEP|v
wake up|despertar|AWAKE|v|wake up,awake
rest|descansar|REST,RELAX1,RELAX2|v|rest,relax
sit|sentarse|SIT|v
stand|pararse|STAND1,STAND2,STAND-UP|v
stop|parar|STOP|v
start|empezar|START|v|start,begin
finish|terminar|FINISH|v
wait|esperar|WAIT|v
stay|quedarse|STAY|v
live|vivir|LIVE1,LIVE2|v
make|hacer|MAKE|v
give|dar|GIVE|v
take|tomar|TAKE|v
get|obtener|GET|v
bring|traer|BRING|v
buy|comprar|BUY|v
sell|vender|SELL|v
pay|pagar|PAY|v
cook|cocinar|COOK|v
clean|limpiar|CLEAN|v
wash|lavar|WASH1,WASH2,WASHHANDS|v
open|abrir|OPEN|v
close|cerrar|CLOSE|v
find|encontrar|FIND|v
look for|buscar|LOOKFOR|v|search,look for
lose|perder|LOST,LOSE|v|lose,lost
use|usar|USE|v
try|intentar|TRY|v
can|poder|CAN1|v
can't|no poder|CANNOT|v|can't,cannot
meet|conocer|MEET|v
visit|visitar|VISIT|v
call|llamar|CALL1,CALL2|v
laugh|reír|LAUGH|v
cry|llorar|CRY1,CRY2,CRY3,CRY4|v
smile|sonreír|SMILE1,SMILE2|v
dance|bailar|DANCE|v
sing|cantar|SING|v
swim|nadar|SWIM1,SWIM2|v
draw|dibujar|DRAW|v
change|cambiar|CHANGE|v
feel|sentir|FEEL|v
hope|desear|HOPE,WISH|v|hope,wish
believe|creer|BELIEVE1,BELIEVE2|v
win|ganar|WIN|v
practice|practicar|PRACTICE|v
show|mostrar|SHOW|v
send|enviar|SEND|v
share|compartir|SHARE|v
fix|arreglar|FIX|v
choose|elegir|SELECT,PICK|v|choose,select,pick
agree|aceptar|AGREEMENT|v|agree
die|morir|DIE,DEATH|v|die,dead,death
happy|feliz|HAPPY|adj
sad|triste|SAD|adj
angry|enojado|ANGRY,MAD|adj|angry,mad
tired|cansado|TIRED|adj
sick|enfermo|SICK|adj
hungry|hambriento|HUNGRY|adj
thirsty|sediento|THIRSTY|adj
scared|asustado|SCARED|adj|scared,afraid
bored|aburrido|BORED1,BORED2|adj
excited|emocionado|EXCITED|adj
busy|ocupado|BUSY|adj
ready|listo|READY|adj
surprised|sorprendido|SURPRISE|adj|surprise
nervous|preocupado|WORRY|adj|worry
confused|confundido|CONFUSED1,CONFUSED2|adj
good|bueno|GOOD|adj
bad|malo|BAD|adj
fine|bien|FINE1,FINE2|adj
better|mejor|BETTER|adj
beautiful|hermoso|PRETTY|adj|beautiful,pretty
ugly|feo|UGLY|adj
big|grande|BIG|adj|big,large
small|pequeño|SMALL,TINY|adj|small
tall|alto|TALL1,TALL2|adj
new|nuevo|NEW|adj
old|viejo|OLD|adj
young|joven|YOUNG|adj
hot|caliente|HOT|adj
cold|frío|COLD|adj
easy|fácil|EASY|adj
difficult|difícil|HARD|adj|hard,difficult
important|importante|IMPORTANT|adj
different|diferente|DIFFERENT|adj
same|igual|SAME1,SAME2,SAMESAME|adj
right|correcto|RIGHT1,RIGHT2,RIGHT3|adj|right,correct
wrong|equivocado|WRONG|adj
fast|rápido|FAST|adj|fast,quick
slow|lento|SLOW|adj
funny|gracioso|FUNNY|adj
smart|inteligente|SMART,INTELLIGENT|adj|smart
strong|fuerte|STRONG|adj
delicious|delicioso|DELICIOUS|adj
clean up dirty|sucio|DIRTY|adj|dirty
expensive|caro|EXPENSIVE|adj
free|libre|FREE,FREEDOM|adj|free
deaf|sordo|DEAF1,DEAF2|adj
hearing|oyente|HEARING|adj
nice|amable|NICE|adj
more|más|MORE|adv
again|otra vez|AGAIN|adv
now|ahora|NOW|adv
today|hoy|TODAY|adv
tomorrow|mañana|TOMORROW|adv
yesterday|ayer|YESTERDAY|adv
always|siempre|ALWAYS|adv
never|nunca|NEVER|adv
sometimes|a veces|SOMETIMES|adv
later|después|LATER|adv|later
before|antes|BEFORE|adv
soon|pronto|SOON1,SOON2|adv
here|aquí|HERE|adv
there|allí|THERE|adv
much|mucho|MUCH,MANY|adv|many,much
all|todo|ALL,EVERYTHING|adv|all
not|no|NOT|adv|not
with|con|WITH|x
without|sin|WITHOUT|x
and|y|AND|x
or|o|OR|x
but|pero|BUT|x
because|porque|BECAUSE|x
if|si|IF|x
for|para|FOR|x
morning|la mañana|MORNING|nf
afternoon|tarde|AFTERNOON|nf
night|noche|NIGHT1,NIGHT2|nf|night,evening
day|día|DAY|n
week|semana|WEEK|nf
month|mes|MONTH|n
year|año|YEAR|n
hour|hora|HOUR|nf
minute|minuto|MINUTE|n
time|tiempo|TIME|n
birthday|cumpleaños|BIRTHDAY|n
Monday|lunes|MONDAY|n|monday
Friday|viernes|FRIDAY|n|friday
Saturday|sábado|SATURDAY|n|saturday
Sunday|domingo|SUNDAY|n|sunday
mother|madre|MOTHER|nf|mother,mom
father|padre|FATHER|n|father,dad
sister|hermana|SISTER|nf
brother|hermano|BROTHER|n
son|hijo|SON|n
daughter|hija|DAUGHTER|nf
grandmother|abuela|GRANDMOTHER|nf
grandfather|abuelo|GRANDFATHER|n
wife|esposa|WIFE|nf
husband|esposo|HUSBAND|n
baby|bebé|BABY1,BABY2|n
family|familia|FAMILY|nf
friend|amigo|FRIEND|n
man|hombre|MAN|n
woman|mujer|WOMAN1,WOMAN2|nf
boy|niño|BOY|n
girl|niña|GIRL|nf
children|niños|CHILDREN,CHILD|n|children,child
person|persona|PERSON|nf
people|gente|PEOPLE|nf
name|nombre|NAME|n
teacher|profesor|TEACHER|n
student|estudiante|STUDENT|n
doctor|doctor|DOCTOR1,DOCTOR2|n
police|policía|POLICEMAN1,POLICEMAN2|n|police
boss|jefe|BOSS|n
home|hogar|HOME|n
house|casa|HOUSE|nf
school|escuela|SCHOOL|nf
university|universidad|UNIVERSITY,COLLEGE|nf|university,college
hospital|hospital|HOSPITAL1,HOSPITAL2|n
store|tienda|SHOP1,SHOP2|nf|store,shop,shopping
restaurant|restaurante|RESTAURANT|n
bathroom|baño|BATHROOM,TOILET|n|bathroom,toilet
kitchen|cocina|KITCHEN|nf
city|ciudad|CITY1,CITY2|nf
world|mundo|WORLD|n
church|iglesia|CHURCH|nf
office|oficina|OFFICE|nf
water|agua|WATER|nf
coffee|café|COFFEE|n
milk|leche|MILK1,MILK2|nf
tea|té|TEA|n
bread|pan|BREAD|n
cheese|queso|CHEESE|n
egg|huevo|EGG|n
meat|carne|MEAT1,MEAT2|nf
pizza|pizza|PIZZA1,PIZZA2|nf
apple|manzana|APPLE|nf
banana|plátano|BANANA1,BANANA2,BANANA3,BANANA4|n
orange|naranja|ORANGE|nf
fruit|fruta|FRUIT|nf
cake|pastel|CAKE|n
cookie|galleta|COOKIE|nf
ice cream|helado|ICECREAM|n|ice cream
chocolate|chocolate|CHOCOLATE|n
breakfast|desayuno|BREAKFAST1,BREAKFAST2|n
lunch|almuerzo|LUNCH1,LUNCH2|n
dinner|cena|DINNER1,DINNER2|nf
dog|perro|DOG1,DOG2,DOG3,DOG4|n
cat|gato|CAT1,CAT2,CAT3|n
bird|pájaro|BIRD|n
fish|pez|FISH|n
horse|caballo|HORSE|n
car|carro|CAR|n
bus|autobús|BUS|n
airplane|avión|AIRPLANE|n
train|tren|TRAIN|n
bicycle|bicicleta|BICYCLE|nf
phone|teléfono|PHONE,CELLPHONE|n|phone,telephone
computer|computadora|COMPUTER|nf
book|libro|BOOK|n
paper|papel|PAPER|n
table|mesa|TABLE|nf
chair|silla|CHAIR|nf
door|puerta|DOOR|nf
bed|cama|BED1,BED2|nf
clothes|ropa|CLOTHES|nf
shoes|zapatos|SHOES|n
shirt|camisa|SHIRT1,SHIRT2|nf
money|dinero|MONEY1,MONEY2|n
key|llave|KEY|nf
medicine|medicina|MEDICINE|nf
pain|dolor|PAIN,HURT|n|pain,hurt
game|juego|GAME|n
music|música|MUSIC|nf
movie|película|MOVIE1,MOVIE2|nf|movie
party|fiesta|PARTY1,PARTY2|nf
problem|problema|PROBLEM1,PROBLEM2|n
idea|idea|IDEA|nf
question|pregunta|QM|nf|question
word|palabra|WORD|nf
story|historia|STORY1,STORY2,STORY3|nf
language|idioma|LANGUAGE|n
homework|tarea|HOMEWORK|nf
class|clase|CLASS|nf
test|examen|TEST|n
job|negocio|BUSINESS|n|business
gift|regalo|GIFT|n
sun|sol|SUN|n
rain|lluvia|RAIN|nf
snow|nieve|SNOW1,SNOW2|nf
tree|árbol|TREE|n
flower|flor|FLOWER|nf
god|dios|GOD|n
life true|verdad|TRUE,TRUTH|nf|true,truth
red|rojo|RED|adj
blue|azul|BLUE|adj
green|verde|GREEN|adj
yellow|amarillo|YELLOW|adj
black|negro|BLACK|adj
white|blanco|WHITE|adj
brown|marrón|BROWN|adj
pink|rosado|PINK|adj
"""
RENOMBRAR = {"clean up dirty": "dirty", "life true": "true", "job": "business"}


def principal():
    hay = Counter(g[2] for g in glosas())
    senas, usadas = [], {}
    for linea in TABLA.strip().splitlines():
        c = [x.strip() for x in linea.split("|")]
        en = RENOMBRAR.get(c[0], c[0])
        cit = c[2].split(",")
        for g in cit:
            if g not in hay:
                raise SystemExit(f"glosa inexistente: {g} ({en})")
            if g in usadas:
                raise SystemExit(f"glosa repetida: {g} en {en} y {usadas[g]}")
            usadas[g] = en
        senas.append({"id": en.lower(), "en": en, "es": c[1], "tipo": c[3], "citizen": cit,
                      "wlasl": [w.strip() for w in (c[4] if len(c) > 4 else en.lower()).split(",")]})
    assert len({s["id"] for s in senas}) == len(senas)
    # Señas ajenas: enseñan a decir «no la conozco». Un grupo aparte solo se usa para medir.
    # Se excluyen glosas emparentadas con las del vocabulario (mismo prefijo).
    raiz = {u.rstrip("0123456789") for u in usadas}
    ajenas = [g for g in sorted(hay) if g not in usadas
              and not any(g.startswith(r) or r.startswith(g) for r in raiz if len(r) > 2)]
    random.Random(7).shuffle(ajenas)
    d = {"senas": senas, "negativas_citizen": ajenas[:420], "negativas_solo_prueba": ajenas[320:420],
         "max_por_negativa": 8}
    ruta = RAIZ / "src" / "vocabulario.json"
    ruta.write_text(json.dumps(d, ensure_ascii=False, indent=1), encoding="utf-8")
    print(len(senas), "señas;", sum(hay[g] for g in usadas), "videos;", len(ajenas), "glosas ajenas posibles")


if __name__ == "__main__":
    principal()
