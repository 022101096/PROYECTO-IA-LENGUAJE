const $ = (id) => document.getElementById(id);
const video = $("video"), lienzo = $("trazos"), ctx = lienzo.getContext("2d");

const PASOS = {
  letras: ["Levanta una mano y forma la letra.", "Mantenla quieta hasta que se llene la barra.", "Baja la mano para terminar la palabra."],
  palabras: ["Levanta las manos y haz una sola seña.", "Baja las manos: aparece la palabra.", "Si me equivoco, toca la opción correcta."],
  oraciones: ["Haz las señas seguidas, sin bajar las manos.", "Baja las manos un segundo para terminar la oración.", "Si sobra una seña, tócala en la lista para quitarla."],
};
const TITULOS = { letras: "Palabras deletreadas", palabras: "Palabras anteriores", oraciones: "Oraciones anteriores" };
const AYUDA_CAMARA = "Deben verse tu cara, tus hombros y tus manos. El video no sale de tu dispositivo.";

function leer(k, d) { try { return { ...d, ...JSON.parse(localStorage.getItem(k) || "{}") }; } catch { return d; } }
const e = {
  modo: "palabras", ws: null, listo: false, espera: 800, manos: null, pose: null, mp: null,
  activa: false, frontal: true, ultimoT: 0, ultimoVideo: -1, cuerpo: null, n: 0, ms: 30, voz: { es: "", en: "" },
  senas: [], actual: null, historial: leer("asl.historial.v3", { letras: [], palabras: [], oraciones: [] }),
  ensenando: false, vistoT: 0, avisado: false, fuente: "camara", recibidos: [],
};
const PRUEBA = new URLSearchParams(location.search).has("prueba");
if (PRUEBA) window.__asl = e;

function guardar() { try { localStorage.setItem("asl.historial.v3", JSON.stringify(e.historial)); } catch { /* modo privado */ } }
function nodo(tag, texto, clase) {
  const n = document.createElement(tag);
  if (texto != null) n.textContent = texto;
  if (clase) n.className = clase;
  return n;
}
const mayus = (s) => (s ? s[0].toUpperCase() + s.slice(1) : s);

// ---------------------------------------------------------------- conexión
function conexion(texto, clase = "") { $("conexion").textContent = texto; $("conexion").className = `conexion ${clase}`; }
function conectar() {
  const ws = new WebSocket(`${location.protocol === "https:" ? "wss" : "ws"}://${location.host}/ws`);
  e.ws = ws;
  ws.onmessage = (m) => recibir(JSON.parse(m.data));
  ws.onclose = () => {
    if (e.ensenando) finEnsenar("Se cortó la conexión. Vuelve a empezar.");
    e.listo = false;
    conexion("Sin conexión. Reintentando…", "mal");
    setTimeout(conectar, e.espera);
    e.espera = Math.min(e.espera * 1.6, 8000);
  };
}
function orden(o) { if (e.listo && e.ws.readyState === 1) e.ws.send(JSON.stringify(o)); }

function recibir(m) {
  if (PRUEBA) e.recibidos.push(m);
  switch (m.tipo) {
    case "listo":
      e.listo = true; e.espera = 800; conexion("Conectado", "ok");
      orden({ orden: "modo", modo: e.modo }); cargarLista(); break;
    case "estado": if (!e.ensenando) $("pista").textContent = m.estado === "leyendo" ? "Leyendo tu seña…" : ""; break;
    case "hipotesis": verHipotesis(m.top); break;
    case "palabra": verPalabra(m.sena, m.otras); break;
    case "duda": verDuda(m.otras); break;
    case "oracion": verOracion(m); break;
    case "letra_viva":
      $("letraViva").textContent = m.top.length && m.top[0].prob > 0.4 ? m.top[0].letra : "–";
      $("avance").style.setProperty("--v", `${Math.round((m.avance || 0) * 100)}%`); break;
    case "letra": verDeletreo(m.palabra, m.sugerencias); break;
    case "deletreada": terminarDeletreo(m); break;
    case "ejemplo": verEjemplo(m); break;
    default:
  }
}

// ---------------------------------------------------------------- modos
function cambiarModo(modo) {
  if (e.ensenando) finEnsenar("");
  e.modo = modo;
  document.body.dataset.modo = modo;
  document.querySelectorAll(".modos button").forEach((b) => b.setAttribute("aria-pressed", String(b.dataset.modo === modo)));
  $("vLetras").hidden = modo !== "letras";
  $("vPalabras").hidden = modo !== "palabras";
  $("vOraciones").hidden = modo !== "oraciones";
  $("pasos").replaceChildren(...PASOS[modo].map((p) => nodo("li", p)));
  $("tituloHistorial").textContent = TITULOS[modo];
  verDeletreo("", []);
  e.voz = { es: "", en: "" };
  orden({ orden: "modo", modo });
  pintarHistorial();
  try { localStorage.setItem("asl.modo", modo); } catch { /* sin almacenamiento */ }
}
document.querySelectorAll(".modos button").forEach((b) => b.addEventListener("click", () => cambiarModo(b.dataset.modo)));

// ---------------------------------------------------------------- palabras
function ponerPalabra(s, provisional = false) {
  const [es, en] = $("palabra").children;
  es.textContent = mayus(s.es); es.className = `es${provisional ? " provisional" : ""}`;
  en.textContent = s.en; en.className = `en${provisional ? " provisional" : ""}`;
}
function verHipotesis(top) {
  if (e.ensenando || top[0].prob <= 0.3) return;
  ponerPalabra(top[0], true);
  $("pista").textContent = "Leyendo tu seña…";
  $("otras").replaceChildren();
}
function fichas(lista, alTocar) {
  return lista.map((s) => {
    const b = nodo("button", null, "ficha");
    b.append(nodo("span", s.es), nodo("small", s.en));
    b.addEventListener("click", () => alTocar(s));
    return b;
  });
}
function verPalabra(s, otras) {
  ponerPalabra(s);
  e.voz = s;
  const item = { es: mayus(s.es), en: s.en };
  e.historial.palabras.unshift(item);
  recortar();
  const probables = (otras || []).filter((o) => o.prob > 0.04);
  $("pista").textContent = `Seguridad: ${Math.round(s.prob * 100)} %${probables.length ? ". ¿Era otra?" : ""}`;
  $("otras").replaceChildren(...fichas(probables, (o) => {
    ponerPalabra(o);
    e.voz = o; item.es = mayus(o.es); item.en = o.en;
    guardar(); pintarHistorial();
    $("otras").replaceChildren();
    $("pista").textContent = "Corregido.";
  }));
}
function verDuda(otras) {
  const [es, en] = $("palabra").children;
  es.textContent = "No estoy seguro"; es.className = "es vacio"; en.textContent = "";
  $("pista").textContent = "Repítela más despacio, o toca la que querías decir:";
  $("otras").replaceChildren(...fichas(otras, (o) => { verPalabra({ ...o, prob: 1 }, []); $("pista").textContent = ""; }));
}

// ---------------------------------------------------------------- oraciones
function verOracion(m) {
  e.senas = m.senas;
  if (m.final) {
    e.actual = { es: m.texto.es, en: m.texto.en };
    e.historial.oraciones.unshift(e.actual);
    recortar();
  }
  pintarOracion(m.texto, !m.final);
}
function pintarOracion(texto, provisional) {
  const lista = e.senas.map((s, i) => {
    const b = fichas([s], () => quitarSena(i))[0];
    b.disabled = provisional;
    b.title = "Quitar esta seña";
    return b;
  });
  $("senas").replaceChildren(...(lista.length ? lista : [nodo("span", "Todavía ninguna", "vacio")]));
  $("orEs").textContent = texto.es || "Haz varias señas seguidas y baja las manos";
  $("orEs").className = `es${texto.es ? "" : " vacio"}${provisional && texto.es ? " provisional" : ""}`;
  $("orEn").textContent = texto.en;
  e.voz = texto;
}
async function quitarSena(i) {
  const item = e.actual;
  e.senas.splice(i, 1);
  const r = await pedir("/api/redactar", { ids: e.senas.map((x) => x.id) });
  pintarOracion(r.texto, false);
  if (!item) return;
  Object.assign(item, r.texto);
  if (!r.texto.es) e.historial.oraciones = e.historial.oraciones.filter((x) => x !== item);
  guardar(); pintarHistorial();
}

// ---------------------------------------------------------------- letras
function verDeletreo(palabra, sugerencias) {
  $("deletreo").textContent = palabra || "Aún no hay letras";
  $("deletreo").className = `deletreo${palabra ? "" : " vacio"}`;
  if (palabra) e.voz = { es: palabra.toLowerCase(), en: palabra.toLowerCase() };
  $("sugerencias").replaceChildren(...(sugerencias || []).map((s) => {
    const b = nodo("button", s, "ficha");
    b.addEventListener("click", () => { anotarDeletreo(s); orden({ orden: "reiniciar" }); });
    return b;
  }));
}
function anotarDeletreo(p) {
  const item = { es: mayus(p), en: "" };
  e.historial.letras.unshift(item);
  recortar();
  verDeletreo("", []);
  $("deletreo").textContent = mayus(p); $("deletreo").className = "deletreo";
  e.voz = { es: p, en: p };
  return item;
}
function terminarDeletreo(m) {
  const item = anotarDeletreo(m.texto);
  $("sugerencias").replaceChildren(...m.sugerencias.map((s) => {
    const b = nodo("button", s, "ficha");
    b.addEventListener("click", () => {
      item.es = mayus(s); guardar(); pintarHistorial();
      $("deletreo").textContent = mayus(s); e.voz = { es: s, en: s };
      $("sugerencias").replaceChildren();
    });
    return b;
  }));
}
$("btnBorrarLetra").addEventListener("click", () => orden({ orden: "borrar" }));
$("btnTerminar").addEventListener("click", () => orden({ orden: "terminar" }));

// ---------------------------------------------------------------- historial y voz
function recortar() {
  for (const k of Object.keys(e.historial)) e.historial[k] = e.historial[k].slice(0, 40);
  guardar(); pintarHistorial();
}
function pintarHistorial() {
  const l = e.historial[e.modo];
  $("historial").replaceChildren(...(l.length ? l.map((h) => {
    const li = nodo("li", h.es);
    if (h.en) li.append(nodo("br"), nodo("small", h.en));
    return li;
  }) : [nodo("li", "Aquí irá quedando lo que digas.", "vacio")]));
  $("btnLimpiar").hidden = !l.length;
}
$("btnLimpiar").addEventListener("click", () => { e.historial[e.modo] = []; guardar(); pintarHistorial(); });
function hablar(texto, lang) {
  if (!texto || !("speechSynthesis" in window)) return;
  const v = new SpeechSynthesisUtterance(texto.replaceAll("/", lang.startsWith("es") ? " o " : " or "));
  v.lang = lang; v.rate = 0.95;
  speechSynthesis.cancel(); speechSynthesis.speak(v);
}
$("vozEs").addEventListener("click", () => hablar(e.voz.es, "es-ES"));
$("vozEn").addEventListener("click", () => hablar(e.voz.en, "en-US"));

// ---------------------------------------------------------------- vocabulario y enseñanza
async function pedir(ruta, cuerpo) {
  const r = await fetch(ruta, cuerpo ? { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(cuerpo) } : undefined);
  if (!r.ok) throw new Error(`Error ${r.status}`);
  return r.json();
}
let vocab = [];
const plano = (s) => s.toLowerCase().normalize("NFD").replace(/[̀-ͯ]/g, "");
async function cargarLista() {
  try {
    const r = await pedir("/api/vocabulario");
    vocab = r.senas.sort((a, b) => a.es.localeCompare(b.es, "es"));
    $("cuantas").textContent = `(${vocab.length})`;
    pintarLista(); pintarMias(r.mias);
  } catch { /* se reintenta al reconectar */ }
}
function pintarLista() {
  const q = plano($("buscar").value.trim());
  const v = vocab.filter((s) => !q || plano(`${s.es} ${s.en}`).includes(q));
  $("lista").replaceChildren(...(v.length ? v.map((s) => {
    const li = nodo("li"), a = nodo("a", `${mayus(s.es)} `);
    a.append(nodo("small", s.en));
    a.href = `https://www.signasl.org/sign/${encodeURIComponent(s.en.split(" / ")[0].toLowerCase().replaceAll(" ", "-").replaceAll("'", ""))}`;
    a.target = "_blank"; a.rel = "noopener"; a.title = "Ver cómo se hace (abre signasl.org)";
    li.append(a);
    return li;
  }) : [nodo("li", "No la conozco todavía. Puedes enseñármela abajo.", "vacio")]));
}
$("buscar").addEventListener("input", pintarLista);
function pintarMias(l) {
  $("mias").replaceChildren(...l.map((s) => {
    const li = nodo("li", `${mayus(s.es)} · ${s.en}`), b = nodo("button", "Olvidar", "texto");
    b.addEventListener("click", async () => pintarMias((await pedir("/api/olvidar_sena", { id: s.id })).mias));
    li.append(b);
    return li;
  }));
}
$("btnEnsenar").addEventListener("click", () => {
  if (e.ensenando) { finEnsenar("Cancelado."); orden({ orden: "cancelar" }); return; }
  const es = $("nuevaEs").value.trim(), en = $("nuevaEn").value.trim();
  if (!es && !en) { $("estadoEnsenar").textContent = "Escribe primero qué significa la seña."; $("nuevaEs").focus(); return; }
  if (!e.activa) { $("estadoEnsenar").textContent = "Enciende primero la cámara."; return; }
  if (e.modo !== "palabras") cambiarModo("palabras");
  e.ensenando = true;
  orden({ orden: "ensenar", es, en });
  $("btnEnsenar").textContent = "Cancelar";
  $("estadoEnsenar").textContent = "Haz la seña y baja las manos (0 de 4).";
  aviso("Haz la seña y baja las manos (0 de 4)");
  $("visor").scrollIntoView({ block: "center", behavior: "smooth" });
});
function finEnsenar(t) { e.ensenando = false; $("btnEnsenar").textContent = "Empezar"; $("estadoEnsenar").textContent = t; aviso(""); }
function verEjemplo(m) {
  if (m.fin) {
    finEnsenar(`Listo: ya reconozco «${m.es}».`);
    $("nuevaEs").value = ""; $("nuevaEn").value = "";
    cargarLista();
    aviso(`Listo: ya reconozco «${m.es}»`, 3000);
    return;
  }
  const t = `Bien. Repítela (${m.van} de ${m.total})`;
  $("estadoEnsenar").textContent = t; aviso(t);
}

// ---------------------------------------------------------------- cámara
let relojAviso = 0;
function aviso(t, ms = 0) {
  clearTimeout(relojAviso);
  $("aviso").hidden = !t; $("aviso").textContent = t;
  if (t && ms) relojAviso = setTimeout(() => aviso(""), ms);
}

const CDN = "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14";
const GOOGLE = "https://storage.googleapis.com/mediapipe-models";
function cargarMediaPipe() {
  if (e.mp) return e.mp;
  e.mp = (async () => {
    const t = await import(`${CDN}/vision_bundle.mjs`);
    const v = await t.FilesetResolver.forVisionTasks(`${CDN}/wasm`);
    const crear = async (Clase, remoto, local, opciones) => {
      for (const [modelAssetPath, delegate] of [[remoto, "GPU"], [remoto, "CPU"], [local, "CPU"]]) {
        try {
          return await Clase.createFromOptions(v, { baseOptions: { modelAssetPath, delegate }, runningMode: "VIDEO", ...opciones });
        } catch (x) { console.info("MediaPipe:", modelAssetPath, delegate, x.message); }
      }
      throw new Error("no se pudo cargar el detector de manos");
    };
    e.manos = await crear(t.HandLandmarker, `${GOOGLE}/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task`, "/assets/hand_landmarker.task",
      { numHands: 2, minHandDetectionConfidence: 0.4, minHandPresenceConfidence: 0.4, minTrackingConfidence: 0.4 });
    e.pose = await crear(t.PoseLandmarker, `${GOOGLE}/pose_landmarker/pose_landmarker_lite/float16/latest/pose_landmarker_lite.task`, "/assets/pose_landmarker_lite.task", {});
  })();
  e.mp.catch(() => { e.mp = null; });
  return e.mp;
}

async function encender() {
  $("btnCamara").disabled = true;
  $("txtInicio").textContent = "Preparando la cámara y el detector de manos…";
  try {
    if (!navigator.mediaDevices?.getUserMedia) throw new Error("el navegador solo permite la cámara con un enlace https");
    const [s] = await Promise.all([
      navigator.mediaDevices.getUserMedia({ audio: false, video: { facingMode: e.frontal ? "user" : "environment", width: { ideal: 640 }, height: { ideal: 480 }, frameRate: { ideal: 30 } } }),
      cargarMediaPipe(),
    ]);
    video.removeAttribute("src");
    video.srcObject = s; e.fuente = "camara";
    await video.play();
    arrancar();
  } catch (x) {
    $("txtInicio").textContent = x.name === "NotAllowedError"
      ? "No hay permiso para la cámara. Actívalo en el candado de la barra de direcciones y vuelve a intentar."
      : `No se pudo encender: ${x.message}.`;
  } finally { $("btnCamara").disabled = false; }
}
function arrancar() {
  document.body.classList.add("encendida");
  $("inicio").hidden = true; $("controles").hidden = false;
  $("btnGirar").hidden = e.fuente !== "camara";
  $("btnDetener").textContent = e.fuente === "camara" ? "Apagar cámara" : "Quitar video";
  $("visor").classList.toggle("espejo", e.fuente === "camara" && e.frontal);
  if (!e.activa) { e.activa = true; e.vistoT = performance.now(); e.cuerpo = null; requestAnimationFrame(bucle); }
}
function apagar() {
  e.activa = false;
  document.body.classList.remove("encendida");
  video.srcObject?.getTracks().forEach((t) => t.stop());
  video.srcObject = null; video.pause();
  if (e.ensenando) { finEnsenar("Cancelado."); orden({ orden: "cancelar" }); }
  $("inicio").hidden = false; $("controles").hidden = true;
  aviso(""); ctx.clearRect(0, 0, lienzo.width, lienzo.height);
  $("txtInicio").textContent = AYUDA_CAMARA;
  orden({ orden: "reiniciar" });
}
$("btnCamara").addEventListener("click", encender);
$("btnDetener").addEventListener("click", apagar);
$("btnGirar").addEventListener("click", async () => { e.frontal = !e.frontal; apagar(); await encender(); });
$("archivo").addEventListener("change", async (ev) => {
  const f = ev.target.files[0];
  if (!f) return;
  if (e.activa) apagar();
  $("txtInicio").textContent = "Preparando el video…";
  try {
    await cargarMediaPipe();
    video.srcObject = null; video.src = URL.createObjectURL(f); e.fuente = "video";
    await video.play();
    arrancar();
    $("visor").scrollIntoView({ block: "center" });
  } catch (x) { $("txtInicio").textContent = `No se pudo abrir el video: ${x.message}.`; }
});

const UNIONES = [[0, 1], [1, 2], [2, 3], [3, 4], [0, 5], [5, 6], [6, 7], [7, 8], [5, 9], [9, 10], [10, 11], [11, 12],
  [9, 13], [13, 14], [14, 15], [15, 16], [13, 17], [17, 18], [18, 19], [19, 20], [0, 17]];
function dibujar(manos) {
  const W = lienzo.width, H = lienzo.height;
  ctx.clearRect(0, 0, W, H);
  ctx.lineWidth = Math.max(2, W / 200); ctx.lineCap = "round"; ctx.strokeStyle = "#ffd166";
  for (const m of manos) {
    ctx.beginPath();
    for (const [a, b] of UNIONES) { ctx.moveTo(m[a].x * W, m[a].y * H); ctx.lineTo(m[b].x * W, m[b].y * H); }
    ctx.stroke();
  }
}

// Trama: uint32 con el tiempo en ms + 140 int16 (valor × 10000). Mismo orden que src/senas.py.
const trama = new ArrayBuffer(4 + 280), vista = new DataView(trama);
function enviar(t, manos, cuerpo, aspecto) {
  if (!e.listo || e.ws.readyState !== 1 || e.ws.bufferedAmount > 8000) return;
  vista.setUint32(0, Math.round(t), true);
  const pon = (i, v) => vista.setInt16(4 + i * 2, v == null ? -32768 : Math.max(-32767, Math.min(32767, Math.round(v * 10000))), true);
  for (let i = 0; i < 140; i += 1) pon(i, null);
  manos.slice(0, 2).forEach((m, k) => m.forEach((p, j) => {
    const o = k * 63 + j * 3;
    pon(o, p.x * aspecto); pon(o + 1, p.y); pon(o + 2, p.z * aspecto);
  }));
  if (cuerpo) {
    const g = (...k) => [k.reduce((s, i) => s + cuerpo[i].x, 0) / k.length * aspecto, k.reduce((s, i) => s + cuerpo[i].y, 0) / k.length];
    [g(0), g(9, 10), g(11), g(12), g(13), g(14), g(23, 24)].forEach(([x, y], i) => { pon(126 + i * 2, x); pon(127 + i * 2, y); });
  }
  e.ws.send(trama);
}

function bucle(ahora) {
  if (!e.activa) return;
  requestAnimationFrame(bucle);
  if (video.readyState < 2 || video.currentTime === e.ultimoVideo || ahora - e.ultimoT < 40) return;
  e.ultimoVideo = video.currentTime; e.ultimoT = ahora;
  const W = video.videoWidth, H = video.videoHeight;
  if (!W) return;
  if (lienzo.width !== W || lienzo.height !== H) { lienzo.width = W; lienzo.height = H; $("visor").style.aspectRatio = `${W}/${H}`; }
  const t0 = performance.now();
  let manos = [];
  try {
    manos = e.manos.detectForVideo(video, t0).landmarks || [];
    // El cuerpo se mueve poco: en equipos lentos se actualiza cada 3 cuadros.
    if (!e.cuerpo || e.ms < 45 || e.n % 3 === 0) e.cuerpo = e.pose.detectForVideo(video, t0).landmarks?.[0] || null;
  } catch (x) {
    console.error(x);
    apagar();
    $("txtInicio").textContent = "El detector se detuvo. Vuelve a encender la cámara.";
    return;
  }
  e.n += 1; e.ms = e.ms * 0.9 + (performance.now() - t0) * 0.1;
  dibujar(manos); enviar(t0, manos, e.cuerpo, W / H); consejo(t0);
}
function consejo(t) {
  if (e.ensenando) return;
  const c = e.cuerpo;
  if (c && Math.min(c[11].visibility ?? 1, c[12].visibility ?? 1) > 0.5 && c[11].y < 1 && c[12].y < 1) e.vistoT = t;
  const mal = e.modo !== "letras" && t - e.vistoT > 1500;
  if (mal && !e.avisado) aviso("Aléjate un poco: necesito ver tus hombros");
  else if (!mal && e.avisado) aviso("");
  e.avisado = mal;
}
document.addEventListener("visibilitychange", () => { if (document.hidden) orden({ orden: "reiniciar" }); });

let inicial = "palabras";
try { inicial = localStorage.getItem("asl.modo") || inicial; } catch { /* sin almacenamiento */ }
cambiarModo(PASOS[inicial] ? inicial : "palabras");
conectar();
cargarMediaPipe().catch(() => {});
