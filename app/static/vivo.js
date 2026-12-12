const $ = (id) => document.getElementById(id);

const video = $("video");
const overlay = $("overlay");
const ctxOverlay = overlay.getContext("2d");
const sinCamara = $("sinCamara");
const cuenta = $("cuenta");
const oracion = $("oracion");
const actual = $("actual");
const pista = $("pista");
const chips = $("chips");
const top5 = $("top5");
const registro = $("registro");

const estado = {
  modo: "senas",
  videoOn: false,
  pausado: false,
  landmarker: null,
  mediapipeListo: false,
  mediapipeError: null,
  letrasManos: false,
  frames: [],
  ultimoVideoTime: -1,
  ultimoFrame: 0,
  fps: 0,
  fpsConteo: 0,
  fpsInicio: performance.now(),
  ultimaMano: 0,
  ultimaInferenciaPalabra: 0,
  palabraOcupada: false,
  ultimaPalabra: null,
  aciertosPalabra: 0,
  palabraBloqueada: null,
  ultimoAgregado: 0,
  historialLetras: [],
  letraOcupada: false,
  ultimaInferenciaLetra: 0,
  ultimaLetraAceptada: null,
  ultimaLetraTiempo: 0,
  esperandoSuelta: false,
  textoActual: "",
  oracion: [],
  grabadora: null,
  enseñando: false,
  finalizando: false,
  ultimaSugerencia: 0,
  captureCanvas: document.createElement("canvas"),
};

estado.captureCanvas.width = 320;
estado.captureCanvas.height = 240;
const ctxCaptura = estado.captureCanvas.getContext("2d", { willReadFrequently: false });

const CONEXIONES = [
  [0, 1], [1, 2], [2, 3], [3, 4],
  [0, 5], [5, 6], [6, 7], [7, 8],
  [5, 9], [9, 10], [10, 11], [11, 12],
  [9, 13], [13, 14], [14, 15], [15, 16],
  [13, 17], [17, 18], [18, 19], [19, 20],
  [0, 17],
];

function log(texto, tipo = "") {
  const hora = new Date().toLocaleTimeString("es-PE", { hour12: false });
  const linea = document.createElement("div");
  linea.className = tipo;
  linea.textContent = `${hora}  ${texto}`;
  registro.prepend(linea);
  while (registro.childElementCount > 60) registro.lastElementChild.remove();
}

function dormir(ms) {
  return new Promise((resolver) => setTimeout(resolver, ms));
}

async function api(ruta, cuerpo) {
  const inicio = performance.now();
  const respuesta = await fetch(ruta, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(cuerpo),
  });
  const ms = performance.now() - inicio;
  if (!respuesta.ok) {
    let detalle = await respuesta.text();
    try { detalle = JSON.parse(detalle).detail || detalle; } catch (_) {}
    throw new Error(detalle || `Error ${respuesta.status}`);
  }
  const datos = await respuesta.json();
  datos.__rtt = Math.round(ms);
  return datos;
}

function pintarEstado() {
  $("pillCamara").className = `punto ${estado.videoOn ? "ok" : ""}`;
  $("txtCamara").textContent = estado.videoOn ? (estado.pausado ? "Cámara en pausa" : "Cámara activa") : "Cámara apagada";
  $("badgeModo").textContent = `Modo: ${estado.modo === "senas" ? "señas" : "deletreo"}`;
}

function marcarManos(hayMano) {
  $("pillManos").className = `punto ${hayMano ? "ok" : "espera"}`;
  $("txtManos").textContent = hayMano ? "Manos detectadas" : "Manos: esperando";
}

function renderOracion() {
  const texto = estado.oracion.join(" ").trim();
  oracion.textContent = texto ? texto[0].toUpperCase() + texto.slice(1) : "…";
  oracion.classList.toggle("vacia", !texto);
}

function renderActual() {
  actual.textContent = estado.textoActual ? estado.textoActual.toUpperCase().split("").join(" ") : "";
}

function agregarPalabra(palabra, origen = "", confianza = null) {
  const limpia = (palabra || "").trim();
  if (!limpia) return;
  estado.oracion.push(limpia);
  estado.ultimoAgregado = performance.now();
  renderOracion();
  const detalle = confianza !== null ? ` (${Math.round(confianza * 100)} %)` : "";
  log(`+ ${limpia}${detalle}${origen ? ` · ${origen}` : ""}`, "ok");
}

function limpiarChips() {
  chips.innerHTML = "";
}

function pintarSugerencias(lista) {
  limpiarChips();
  (lista || []).slice(0, 5).forEach((palabra) => {
    const boton = document.createElement("button");
    boton.className = "chip";
    boton.textContent = palabra;
    boton.addEventListener("click", () => finalizarDeletreo(palabra));
    chips.appendChild(boton);
  });
}

function pintarAlternativas(alternativas, agregada) {
  limpiarChips();
  (alternativas || []).slice(0, 4).forEach((alt) => {
    const boton = document.createElement("button");
    boton.className = "chip";
    boton.textContent = alt.palabra;
    boton.title = `Cambiar "${agregada}" por "${alt.palabra}"`;
    boton.addEventListener("click", () => {
      const ultimo = estado.oracion.length - 1;
      if (ultimo >= 0 && estado.oracion[ultimo] === agregada) {
        estado.oracion[ultimo] = alt.palabra;
        renderOracion();
        log(`Corregido: ${agregada} → ${alt.palabra}`, "ok");
      }
      limpiarChips();
    });
    chips.appendChild(boton);
  });
}

async function pedirSugerencias() {
  if (!estado.textoActual) { limpiarChips(); return; }
  try {
    const respuesta = await api("/api/sugerir", { texto: estado.textoActual });
    pintarSugerencias(respuesta.candidatas);
  } catch (_) { /* silencioso */ }
}

function renderTop(lista) {
  top5.innerHTML = "";
  if (!$("chkTop").checked) return;
  (lista || []).slice(0, 5).forEach((item) => {
    const fila = document.createElement("div");
    fila.className = "top-fila";
    const nombre = document.createElement("span");
    nombre.textContent = item.palabra || item.letra || "—";
    const barra = document.createElement("div");
    barra.className = "barra-prob";
    const relleno = document.createElement("i");
    relleno.style.width = `${Math.round((item.prob || 0) * 100)}%`;
    barra.appendChild(relleno);
    const pct = document.createElement("span");
    pct.textContent = `${Math.round((item.prob || 0) * 100)} %`;
    fila.append(nombre, barra, pct);
    top5.appendChild(fila);
  });
}

function vectorDeManos(resultado) {
  const izquierda = new Float32Array(63);
  const derecha = new Float32Array(63);
  if (resultado && resultado.landmarks) {
    resultado.landmarks.forEach((puntos, indice) => {
      let mano = "left";
      const etiqueta = resultado.handednesses?.[indice]?.[0]?.categoryName;
      if (etiqueta) mano = etiqueta.toLowerCase();
      const destino = mano.startsWith("left") ? izquierda : derecha;
      for (let j = 0; j < 21; j += 1) {
        destino[j * 3] = puntos[j].x;
        destino[j * 3 + 1] = puntos[j].y;
        destino[j * 3 + 2] = puntos[j].z;
      }
    });
  }
  if ($("chkInvertir").checked) {
    return Array.from(derecha).concat(Array.from(izquierda));
  }
  return Array.from(izquierda).concat(Array.from(derecha));
}

function dibujarManos(resultado) {
  ctxOverlay.clearRect(0, 0, overlay.width, overlay.height);
  if (!resultado || !resultado.landmarks) return;
  ctxOverlay.lineWidth = Math.max(2, overlay.width / 260);
  ctxOverlay.strokeStyle = "#37e0c8";
  ctxOverlay.fillStyle = "#7c8cff";
  resultado.landmarks.forEach((puntos) => {
    CONEXIONES.forEach(([a, b]) => {
      ctxOverlay.beginPath();
      ctxOverlay.moveTo(puntos[a].x * overlay.width, puntos[a].y * overlay.height);
      ctxOverlay.lineTo(puntos[b].x * overlay.width, puntos[b].y * overlay.height);
      ctxOverlay.stroke();
    });
    puntos.forEach((p) => {
      ctxOverlay.beginPath();
      ctxOverlay.arc(p.x * overlay.width, p.y * overlay.height, Math.max(2, overlay.width / 320), 0, Math.PI * 2);
      ctxOverlay.fill();
    });
  });
}

const MODELO_MANOS =
  "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task";

async function iniciarMediaPipe() {
  try {
    const tarea = await import("https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/vision_bundle.mjs");
    const vision = await tarea.FilesetResolver.forVisionTasks(
      "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/wasm"
    );
    const crear = (delegate, ruta) =>
      tarea.HandLandmarker.createFromOptions(vision, {
        baseOptions: { modelAssetPath: ruta, delegate },
        runningMode: "VIDEO",
        numHands: 2,
        minHandDetectionConfidence: 0.4,
        minHandPresenceConfidence: 0.4,
        minTrackingConfidence: 0.4,
      });
    try {
      // El modelo se sirve desde Google para que el enlace público no tenga que
      // transferir 7,5 MB por el túnel.
      estado.landmarker = await crear("GPU", MODELO_MANOS);
    } catch (errorGpu) {
      log(`GPU no disponible en MediaPipe (${errorGpu.message}); usando CPU.`);
      try {
        estado.landmarker = await crear("CPU", MODELO_MANOS);
      } catch (errorRemoto) {
        log(`No se pudo cargar el modelo remoto (${errorRemoto.message}); usando copia local.`, "mal");
        estado.landmarker = await crear("CPU", "/assets/hand_landmarker.task");
      }
    }
    estado.mediapipeListo = true;
    $("pillManos").className = "punto espera";
    $("txtManos").textContent = "Manos: listo";
    log("MediaPipe listo en el navegador.", "ok");
  } catch (error) {
    estado.mediapipeError = error.message || String(error);
    $("pillManos").className = "punto mal";
    $("txtManos").textContent = "MediaPipe no disponible";
    log(`No se pudo iniciar MediaPipe: ${estado.mediapipeError}`, "mal");
  }
}

async function iniciarCamara() {
  if (estado.videoOn) {
    detenerCamara();
    return;
  }
  try {
    const stream = await navigator.mediaDevices.getUserMedia({
      video: {
        facingMode: "user",
        width: { ideal: 1280 },
        height: { ideal: 720 },
      },
      audio: false,
    });
    video.srcObject = stream;
    await video.play();
    estado.videoOn = true;
    estado.pausado = false;
    sinCamara.style.display = "none";
    $("btnCamara").textContent = "Detener cámara";
    $("btnPausa").disabled = false;
    $("btnPausa").textContent = "Pausar";
    pintarEstado();
    log("Cámara activada.");
    if (!estado.landmarker && !estado.mediapipeError) {
      log("Esperando a MediaPipe… las primeras lecturas pueden tardar.");
    }
    requestAnimationFrame(bucle);
  } catch (error) {
    log(`No se pudo abrir la cámara: ${error.message}`, "mal");
    sinCamara.innerHTML = `<div><strong>No se pudo abrir la cámara</strong>${error.message}<br><br>Revisa el permiso del navegador. En el celular, la página debe abrirse con HTTPS (el enlace público ya lo es).</div>`;
  }
}

function detenerCamara() {
  estado.videoOn = false;
  estado.pausado = false;
  const stream = video.srcObject;
  if (stream) stream.getTracks().forEach((pista) => pista.stop());
  video.srcObject = null;
  $("btnCamara").textContent = "Activar cámara";
  $("btnPausa").disabled = true;
  sinCamara.style.display = "grid";
  sinCamara.innerHTML = "<div><strong>Activa la cámara para empezar</strong>Funciona en laptop y celular. El video se procesa en tu navegador; solo los puntos de la mano viajan al servidor.</div>";
  pintarEstado();
  marcarManos(false);
  dibujarManos(null);
}

function bucle(tiempo) {
  if (!estado.videoOn) return;
  requestAnimationFrame(bucle);
  if (estado.pausado || video.readyState < 2) return;
  if (tiempo - estado.ultimoFrame < 22) return;
  estado.ultimoFrame = tiempo;

  estado.fpsConteo += 1;
  if (tiempo - estado.fpsInicio >= 1000) {
    estado.fps = Math.round((estado.fpsConteo * 1000) / (tiempo - estado.fpsInicio));
    estado.fpsConteo = 0;
    estado.fpsInicio = tiempo;
    $("badgeFps").textContent = `${estado.fps} fps`;
  }

  if (video.currentTime === estado.ultimoVideoTime) return;
  estado.ultimoVideoTime = video.currentTime;

  let resultado = null;
  if (estado.landmarker) {
    try {
      resultado = estado.landmarker.detectForVideo(video, tiempo);
    } catch (error) {
      if (estado.mediapipeListo) log(`Fallo de MediaPipe: ${error.message}`, "mal");
      estado.landmarker = null;
      estado.mediapipeListo = false;
      $("pillManos").className = "punto mal";
      $("txtManos").textContent = "MediaPipe detenido";
    }
  }

  if (overlay.width !== video.videoWidth || overlay.height !== video.videoHeight) {
    overlay.width = video.videoWidth || 640;
    overlay.height = video.videoHeight || 480;
  }
  dibujarManos(resultado);

  const hayMano = Boolean(resultado && resultado.landmarks && resultado.landmarks.length);
  const ahora = performance.now();
  if (hayMano) estado.ultimaMano = ahora;
  marcarManos(hayMano);

  const vector = vectorDeManos(resultado);
  estado.frames.push({ v: vector, mano: hayMano, t: ahora });
  if (estado.frames.length > 90) estado.frames.shift();
  if (estado.grabadora) estado.grabadora.frames.push({ v: vector, mano: hayMano, t: ahora });

  if (hayMano) {
    if (estado.modo === "senas") inferirPalabra();
    else inferirLetra(resultado);
  } else {
    // Sin detector de manos, el modo deletreo sigue funcionando con el ViT y
    // se cierra la palabra con el botón "Terminar palabra".
    if (!estado.landmarker && estado.modo === "deletreo") inferirLetra();
    if (ahora - estado.ultimaMano > 700) {
      estado.palabraBloqueada = null;
      estado.ultimaPalabra = null;
      estado.aciertosPalabra = 0;
      estado.ultimaLetraAceptada = null;
      estado.historialLetras = [];
      estado.esperandoSuelta = false;
      if (estado.modo === "deletreo" && estado.textoActual && !estado.finalizando && estado.landmarker) {
        finalizarDeletreo();
      }
    }
  }
}

async function inferirPalabra() {
  if (estado.palabraOcupada || estado.enseñando) return;
  const ahora = performance.now();
  if (ahora - estado.ultimaInferenciaPalabra < 380) return;
  const recientes = estado.frames.slice(-20);
  if (recientes.length < 16) return;
  const conMano = recientes.filter((f) => f.mano).length / recientes.length;
  if (conMano < 0.6) return;

  estado.ultimaInferenciaPalabra = ahora;
  estado.palabraOcupada = true;
  try {
    const respuesta = await api("/api/palabra", {
      seq: recientes.map((f) => f.v),
      invertir: false,
      sensibilidad: parseFloat($("sliderSensibilidad").value),
      usar_modelo: $("chkModelo").checked,
    });
    $("badgeLatencia").textContent = `${respuesta.__rtt} ms`;
    renderTop(respuesta.top || []);
    const confianza = respuesta.confianza || 0;
    const minimo = parseFloat($("sliderConfianza").value);

    if (respuesta.palabra && confianza >= minimo) {
      if (respuesta.palabra === estado.ultimaPalabra) estado.aciertosPalabra += 1;
      else { estado.ultimaPalabra = respuesta.palabra; estado.aciertosPalabra = 1; }
      pista.textContent = `${respuesta.origen === "personalizada" ? "Tu seña" : "Modelo"} · ${Math.round(confianza * 100)} %${respuesta.etiqueta ? ` · ${respuesta.etiqueta}` : ""}`;
      if (
        estado.aciertosPalabra >= 2
        && respuesta.palabra !== estado.palabraBloqueada
        && performance.now() - estado.ultimoAgregado > 900
      ) {
        agregarPalabra(respuesta.palabra, respuesta.origen, confianza);
        estado.palabraBloqueada = respuesta.palabra;
        if (respuesta.alternativas && respuesta.alternativas.length) {
          pintarAlternativas(respuesta.alternativas, respuesta.palabra);
        } else {
          limpiarChips();
        }
      }
    } else {
      estado.ultimaPalabra = null;
      estado.aciertosPalabra = 0;
    }
  } catch (error) {
    log(`Error al reconocer la seña: ${error.message}`, "mal");
  } finally {
    estado.palabraOcupada = false;
  }
}

async function inferirLetra(resultado = null) {
  if (estado.letraOcupada || estado.enseñando) return;
  const ahora = performance.now();
  if (ahora - estado.ultimaInferenciaLetra < 240) return;
  estado.ultimaInferenciaLetra = ahora;
  estado.letraOcupada = true;
  try {
    let respuesta = null;
    let fuente = null;
    const manosRaw = resultado && resultado.landmarks ? resultado.landmarks : null;

    // Ruta principal: clasificador de letras por landmarks. Es el más estable
    // ante fondo, luz, distancia y tipo de cámara.
    if (estado.letrasManos && manosRaw && manosRaw.length) {
      try {
        // MediaPipe normaliza x por el ancho y y por el alto del video. El
        // dataset de entrenamiento es cuadrado, así que igualamos la escala.
        const aspecto = (video.videoWidth || 1) / (video.videoHeight || 1);
        const manos = manosRaw.map((puntos) =>
          puntos.map((p) => [p.x * aspecto, p.y, p.z * aspecto])
        );
        respuesta = await api("/api/letra_manos", {
          manos,
          espejo: Boolean($("chkEspejo") && $("chkEspejo").checked),
        });
        fuente = "manos";
      } catch (errorManos) {
        estado.letrasManos = false;
        log(`Letras por landmarks no disponibles (${errorManos.message}); usando imagen.`, "mal");
      }
    }

    // Respaldo: Vision Transformer sobre la imagen completa de la cámara.
    if (!respuesta) {
      ctxCaptura.drawImage(video, 0, 0, estado.captureCanvas.width, estado.captureCanvas.height);
      const imagen = estado.captureCanvas.toDataURL("image/jpeg", 0.62);
      respuesta = await api("/api/letra", { imagen });
      fuente = "vit";
    }

    $("badgeLatencia").textContent = `${respuesta.__rtt} ms`;
    renderTop(respuesta.top || []);
    const primera = (respuesta.top || [])[0];
    if (!primera) return;

    estado.historialLetras.push({ letra: primera.letra, prob: primera.prob });
    if (estado.historialLetras.length > 6) estado.historialLetras.shift();
    const conteo = {};
    estado.historialLetras.forEach((item) => { conteo[item.letra] = (conteo[item.letra] || 0) + 1; });
    let letra = null;
    let votos = 0;
    Object.entries(conteo).forEach(([clave, valor]) => {
      if (valor > votos) { letra = clave; votos = valor; }
    });
    const confianza = estado.historialLetras
      .filter((item) => item.letra === letra)
      .reduce((suma, item) => suma + item.prob, 0) / Math.max(votos, 1);

    // Los landmarks son mucho más seguros: basta con 3 votos para aceptar.
    const votosNecesarios = fuente === "manos" ? 3 : 4;
    const minimoLetra = fuente === "manos" ? 0.5 : 0.45;
    if (votos >= votosNecesarios && confianza >= minimoLetra) {
      // La misma letra repetida exige separar la mano antes de volver a contar.
      if (letra === estado.ultimaLetraAceptada && estado.esperandoSuelta) {
        estado.historialLetras = [];
        return;
      }
      aceptarLetra(letra, confianza);
      estado.historialLetras = [];
    }
  } catch (error) {
    log(`Error al reconocer la letra: ${error.message}`, "mal");
  } finally {
    estado.letraOcupada = false;
  }
}

function aceptarLetra(letra, confianza) {
  if (!letra || letra === "nothing") return;
  // "space" y "del" cambian la oración: exige alta confianza para evitar
  // cierres o borrados accidentales.
  if ((letra === "space" || letra === "del") && confianza < 0.85) return;
  const ahora = performance.now();
  if (letra === estado.ultimaLetraAceptada && ahora - estado.ultimaLetraTiempo < 800) return;

  estado.ultimaLetraAceptada = letra;
  estado.ultimaLetraTiempo = ahora;
  estado.esperandoSuelta = true;

  if (letra === "space") {
    finalizarDeletreo();
    return;
  }
  if (letra === "del") {
    if (estado.textoActual) {
      estado.textoActual = estado.textoActual.slice(0, -1);
    } else if (estado.oracion.length) {
      estado.oracion.pop();
      renderOracion();
    }
    renderActual();
    pintarSugerencias([]);
    return;
  }

  estado.textoActual += letra;
  renderActual();
  const ahoraSug = performance.now();
  if (ahoraSug - estado.ultimaSugerencia > 350) {
    estado.ultimaSugerencia = ahoraSug;
    pedirSugerencias();
  }
  pista.textContent = `Letra ${letra} · ${Math.round(confianza * 100)} % · separa la mano para cerrar la palabra`;
}

async function finalizarDeletreo(forzada = null) {
  const bruto = (forzada || estado.textoActual || "").trim();
  if (!bruto || estado.finalizando) return;
  estado.finalizando = true;
  try {
    let palabra = bruto;
    if (!forzada && bruto.length >= 2) {
      const respuesta = await api("/api/completar", { texto: bruto });
      if (respuesta.mejor) palabra = respuesta.mejor;
      if (respuesta.mejor && respuesta.mejor.toLowerCase() !== bruto.toLowerCase()) {
        log(`Corregido: ${bruto.toUpperCase()} → ${respuesta.mejor.toUpperCase()}`);
      }
    }
    agregarPalabra(palabra.toLowerCase(), "deletreo");
    estado.textoActual = "";
    estado.ultimaLetraAceptada = null;
    renderActual();
    pintarSugerencias([]);
    pista.textContent = "Palabra agregada. Separa la mano y deletrea la siguiente.";
  } catch (error) {
    log(`No se pudo completar la palabra: ${error.message}`, "mal");
    agregarPalabra(bruto.toLowerCase(), "deletreo");
    estado.textoActual = "";
    renderActual();
  } finally {
    estado.finalizando = false;
  }
}

function cambiarModo(modo) {
  estado.modo = modo;
  estado.frames = [];
  estado.historialLetras = [];
  estado.textoActual = "";
  estado.ultimaPalabra = null;
  estado.aciertosPalabra = 0;
  estado.palabraBloqueada = null;
  estado.ultimaLetraAceptada = null;
  estado.esperandoSuelta = false;
  renderActual();
  pintarSugerencias([]);
  $("tabSenas").classList.toggle("activo", modo === "senas");
  $("tabDeletreo").classList.toggle("activo", modo === "deletreo");
  $("panelSenas").style.display = modo === "senas" ? "" : "none";
  $("panelDeletreo").style.display = modo === "deletreo" ? "" : "none";
  top5.innerHTML = "";
  pista.textContent = modo === "senas"
    ? "Levanta la mano y mantén la seña ~1 segundo."
    : "Deletrea y separa la mano para cerrar cada palabra.";
  pintarEstado();
  log(`Modo ${modo === "senas" ? "señas / palabras" : "deletreo inteligente"}.`);
}

async function refrescarPlantillas() {
  try {
    const respuesta = await fetch("/api/plantillas").then((r) => r.json());
    const lista = $("listaEnseñadas");
    lista.innerHTML = "";
    Object.entries(respuesta.palabras || {}).forEach(([palabra, cantidad]) => {
      const etiqueta = document.createElement("span");
      etiqueta.className = "enseñada";
      const texto = document.createElement("span");
      texto.textContent = `${palabra} · ${cantidad}`;
      const boton = document.createElement("button");
      boton.textContent = "×";
      boton.title = `Olvidar ${palabra}`;
      boton.addEventListener("click", async () => {
        await api("/api/olvidar", { texto: palabra });
        await refrescarPlantillas();
        log(`Olvidada: ${palabra}`);
      });
      etiqueta.append(texto, boton);
      lista.appendChild(etiqueta);
    });
    $("txtPlantillas").textContent = `${respuesta.total || 0} ejemplos`;
    $("pillPlantillas").className = `punto ${respuesta.total ? "ok" : ""}`;
  } catch (error) {
    log(`No se pudieron cargar tus señas: ${error.message}`, "mal");
  }
}

function recortarConManos(frames) {
  let mejor = [];
  let actualRacha = [];
  frames.forEach((frame) => {
    if (frame.mano) {
      actualRacha.push(frame);
      if (actualRacha.length > mejor.length) mejor = actualRacha.slice();
    } else {
      actualRacha = [];
    }
  });
  return mejor.length >= 10 ? mejor : frames.filter((f) => f.mano);
}

function grabar(ms) {
  return new Promise((resolver) => {
    estado.grabadora = { frames: [], resolver };
    setTimeout(() => {
      const frames = estado.grabadora ? estado.grabadora.frames : [];
      estado.grabadora = null;
      resolver(frames);
    }, ms);
  });
}

async function cuentaRegresiva(segundos) {
  cuenta.classList.add("activa");
  for (let i = segundos; i > 0; i -= 1) {
    cuenta.textContent = String(i);
    await dormir(750);
  }
  cuenta.textContent = "¡AHORA!";
  await dormir(450);
  cuenta.textContent = "";
  cuenta.classList.remove("activa");
}

async function grabarPalabra(palabra, repeticiones, estadoTexto) {
  let fallos = 0;
  for (let i = 0; i < repeticiones; i += 1) {
    estadoTexto.textContent = `${palabra} · ${i + 1}/${repeticiones}: prepara la seña`;
    log(`Grabando "${palabra}" (${i + 1}/${repeticiones})…`);
    await cuentaRegresiva(2);
    estadoTexto.textContent = `${palabra} · ${i + 1}/${repeticiones}: ¡mantén la seña!`;
    const frames = await grabar(1700);
    const utiles = recortarConManos(frames);
    if (utiles.length < 10) {
      fallos += 1;
      estadoTexto.textContent = `${palabra}: no se detectó la mano`;
      log(`Repetición descartada para "${palabra}": mantén la mano visible.`, "mal");
      await dormir(600);
      if (fallos <= 2) i -= 1;  // reintenta hasta dos veces
      else fallos = 0;
      continue;
    }
    const respuesta = await api("/api/ensenar", {
      palabra,
      seq: utiles.map((f) => f.v),
    });
    log(`Ejemplo ${respuesta.ejemplos} de "${palabra}" guardado.`, "ok");
    await dormir(550);
  }
}

async function enseñarPalabra() {
  const palabra = $("ensenarPalabra").value.trim();
  if (!palabra) {
    log("Escribe la palabra antes de grabar.", "mal");
    $("ensenarPalabra").focus();
    return;
  }
  if (!estado.videoOn) {
    log("Activa la cámara antes de grabar.", "mal");
    return;
  }
  if (!estado.landmarker) {
    log("MediaPipe no está disponible; no se pueden grabar señas.", "mal");
    return;
  }
  const repeticiones = parseInt($("ensenarReps").value, 10);
  const boton = $("btnEnseñar");
  const botonLista = $("btnEntrenarLista");
  boton.disabled = true;
  botonLista.disabled = true;
  estado.enseñando = true;
  const estadoTexto = $("estadoEnseñanza");
  try {
    await grabarPalabra(palabra, repeticiones, estadoTexto);
    await refrescarPlantillas();
    estadoTexto.textContent = "Listo. Prueba la seña frente a la cámara.";
  } catch (error) {
    log(`No se pudo enseñar la palabra: ${error.message}`, "mal");
    estadoTexto.textContent = "Error al grabar. Inténtalo otra vez.";
  } finally {
    estado.enseñando = false;
    boton.disabled = false;
    botonLista.disabled = false;
    await dormir(1600);
    if (!estado.enseñando) estadoTexto.textContent = "";
  }
}

async function entrenarLista() {
  if (!estado.videoOn) {
    log("Activa la cámara antes de grabar.", "mal");
    return;
  }
  if (!estado.landmarker) {
    log("MediaPipe no está disponible; no se pueden grabar señas.", "mal");
    return;
  }
  const palabras = [...new Set(
    $("listaPalabras").value.split(",").map((p) => p.trim().toLowerCase()).filter(Boolean)
  )];
  if (!palabras.length) {
    log("Escribe al menos una palabra separada por comas.", "mal");
    return;
  }
  const repeticiones = parseInt($("ensenarReps").value, 10);
  const boton = $("btnEnseñar");
  const botonLista = $("btnEntrenarLista");
  boton.disabled = true;
  botonLista.disabled = true;
  estado.enseñando = true;
  const estadoTexto = $("estadoLista");
  try {
    for (let i = 0; i < palabras.length; i += 1) {
      estadoTexto.textContent = `Palabra ${i + 1}/${palabras.length}: ${palabras[i]}`;
      await grabarPalabra(palabras[i], repeticiones, estadoTexto);
      await dormir(400);
    }
    await refrescarPlantillas();
    estadoTexto.textContent = "Vocabulario listo. Prueba cada seña.";
    log(`Entrenamiento rápido terminado: ${palabras.length} palabras.`, "ok");
  } catch (error) {
    log(`Error en el entrenamiento rápido: ${error.message}`, "mal");
    estadoTexto.textContent = "Error. Revisa la mano y vuelve a intentar.";
  } finally {
    estado.enseñando = false;
    boton.disabled = false;
    botonLista.disabled = false;
    await dormir(1800);
    if (!estado.enseñando) estadoTexto.textContent = "";
  }
}

function escucharBoton(id, funcion) {
  const elemento = $(id);
  if (elemento) elemento.addEventListener("click", funcion);
}

escucharBoton("btnCamara", iniciarCamara);
escucharBoton("btnPausa", () => {
  estado.pausado = !estado.pausado;
  $("btnPausa").textContent = estado.pausado ? "Reanudar" : "Pausar";
  pintarEstado();
  if (estado.pausado) {
    marcarManos(false);
    dibujarManos(null);
  }
});
escucharBoton("btnBorrar", () => {
  if (estado.textoActual) {
    estado.textoActual = estado.textoActual.slice(0, -1);
    renderActual();
    pedirSugerencias();
  } else if (estado.oracion.length) {
    estado.oracion.pop();
    renderOracion();
  }
});
escucharBoton("btnLimpiar", () => {
  estado.oracion = [];
  estado.textoActual = "";
  estado.palabraBloqueada = null;
  renderOracion();
  renderActual();
  limpiarChips();
});
escucharBoton("btnCopiar", async () => {
  const texto = estado.oracion.join(" ");
  if (!texto) return;
  try {
    await navigator.clipboard.writeText(texto);
    log("Oración copiada al portapapeles.", "ok");
  } catch (_) {
    log("El navegador no permitió copiar.", "mal");
  }
});
escucharBoton("btnLeer", () => {
  const texto = estado.oracion.join(" ");
  if (!texto || !("speechSynthesis" in window)) return;
  const voz = new SpeechSynthesisUtterance(texto);
  voz.lang = "es-ES";
  voz.rate = 0.95;
  speechSynthesis.cancel();
  speechSynthesis.speak(voz);
});
escucharBoton("btnTerminar", () => finalizarDeletreo());
escucharBoton("btnEnseñar", enseñarPalabra);
escucharBoton("btnEntrenarLista", entrenarLista);
$("tabSenas").addEventListener("click", () => cambiarModo("senas"));
$("tabDeletreo").addEventListener("click", () => cambiarModo("deletreo"));

$("sliderConfianza").addEventListener("input", (evento) => {
  $("valorConfianza").textContent = `${Math.round(parseFloat(evento.target.value) * 100)} %`;
});
$("sliderSensibilidad").addEventListener("input", (evento) => {
  $("valorSensibilidad").textContent = `${parseFloat(evento.target.value).toFixed(2)}×`;
});
$("chkTop").addEventListener("change", () => { top5.innerHTML = ""; });

async function cargarEstado() {
  try {
    const respuesta = await fetch("/api/estado").then((r) => r.json());
    if (respuesta.modelo_palabras) {
      $("pillModelo").className = "punto ok";
      $("txtModelo").textContent = `Modelo: ${respuesta.clases_modelo} signos (exp.)`;
    } else {
      $("pillModelo").className = "punto mal";
      $("txtModelo").textContent = "Modelo: error";
      log(`Modelo de palabras: ${respuesta.error_modelo}`, "mal");
    }
    $("txtPlantillas").textContent = `${respuesta.plantillas || 0} ejemplos`;
    $("pillPlantillas").className = `punto ${respuesta.plantillas ? "ok" : ""}`;
    log(`Servidor listo · dispositivo ${respuesta.dispositivo} · ${respuesta.clases_modelo} signos.`);
    if (respuesta.letras_disponibles) {
      log("Modelo de letras disponible; se cargará en la primera lectura.");
    }
    estado.letrasManos = Boolean(respuesta.letras_manos);
    if (estado.letrasManos) {
      log("Letras por landmarks activadas (mucho más estables en vivo).", "ok");
    }
    await refrescarPlantillas();
  } catch (error) {
    $("pillModelo").className = "punto mal";
    $("txtModelo").textContent = "Modelo: sin conexión";
    log(`No se pudo consultar el servidor: ${error.message}`, "mal");
  }
}

window.addEventListener("beforeunload", () => {
  if (video.srcObject) video.srcObject.getTracks().forEach((p) => p.stop());
});

pintarEstado();
renderOracion();
renderActual();
log("Página cargada. Activa la cámara para comenzar.");
cargarEstado();
iniciarMediaPipe();

// Gancho solo para pruebas automatizadas (?devtest=1). No se activa en uso normal.
if (new URLSearchParams(location.search).has("devtest")) {
  window.__asl = estado;
}
