# AGENTS.md — Contexto persistente del proyecto ASL en vivo

> Léelo antes de trabajar en este repositorio. El registro detallado está en
> `CONTEXTO.md`. Este archivo resume lo esencial para retomar rápido.

## Qué es

App web de reconocimiento de **lengua de signos ASL en vivo** (letras, palabras y
oraciones) desde la cámara del navegador (celular/laptop). FastAPI + MediaPipe WASM.

## Repositorio

- GitHub: **https://github.com/022101096/PROYECTO-IA-LENGUAJE** (rama `main`, commit `b2ae8ab`).
- Se sube con `git push nuevo entrega:main --force` o trabajando en `main`.
- No están en el repo (por tamaño): `data/`, checkpoints ViT de 327 MB,
  `models/asl_i3d/` ni `models/hand_landmarker.task`.
- Herramientas (instaladas con winget): Git 2.56.1 en
  `C:\Program Files\Git\cmd\git.exe`; gh 2.106.1 en
  `...\WinGet\Packages\GitHub.cli_...\bin\gh.exe`. Cuenta autenticada: `022101096`.
- Para reautenticar: `gh auth login -h github.com -p https -w --skip-ssh-key`.
- Los avisos "Exit code: 1" de PowerShell con git/gh suelen ser stderr, no fallos;
  comprobar con `git ls-remote nuevo main`.

## Dónde está / cómo corre

- Proyecto: `D:\2026\PROYECTOS IA\ASL_ViT\ASL_ViT`
- Servidor: FastAPI en el puerto **7861** (`app/app_vivo.py` → `uvicorn`).
- Producción: arrancar **sin** `ASL_DEV`. Desarrollo: `$env:ASL_DEV="1"` habilita `/dev/*`.
- Túnel público temporal: `cloudflared tunnel --url http://127.0.0.1:7861`.
- Python del proyecto: `.\.venv\Scripts\python.exe`.

## Arquitectura (v3, 2026-12-13)

El navegador extrae manos + pose con MediaPipe y envía 284 bytes por cuadro por
WebSocket (`/ws`, `app/vivo_ws.py`). El servidor decide en `src/en_vivo.py` (una
`Sesion` por dispositivo). Tres modos separados en la interfaz:

- **Letras:** `src/letras_manos.py` (A–Z, ambas manos). Exige mano quieta; J y Z se
  deciden por su trazo. Palabra deletreada = mano abajo.
- **Palabras:** `src/senas.py`, 327 señas de `src/vocabulario.json` (es/en), red
  convolución + atención, ensemble de 4. Usa forma, **posición respecto al cuerpo** y
  movimiento. Última clase = «ninguna». Una seña por cada vez que se suben las manos.
- **Oraciones:** programación dinámica sobre ventanas + `src/oraciones.py` (reglas
  glosa → español/inglés).
- **Señas enseñadas:** huella de la red + 4 ejemplos; `models/mis_senas.json` (ignorado por git).

Lo anterior (DTW, WLASL 50, 77 signos, ViT) sigue en `/api/*` pero la interfaz ya no lo
usa; la interfaz vieja está en `app/static/anterior/`.

## Métricas (siempre con personas fuera del entrenamiento)

- Señas, 327 clases, 5.156 videos de prueba: top-1 **86,6 %**, top-5 **96,5 %**.
- En vivo simulado (`tools/simular_vivo.py`): palabra exacta 75,5 %, equivocada 4,7 %,
  correcta entre las opciones 94,8 %; oraciones: 19,6 % de error por seña.
- Letras: 100 % y 93,6 % en dos personas nuevas (ASL-HG); el modelo anterior daba ~74 %.
- El modelo publicado se entrenó después con todas las personas: no hay medida directa de él.

## Reglas de trabajo

- El formato de 140 valores (`src/senas.py`) debe coincidir en `vivo.js`, `vivo_ws.py` y
  `tools/extraer_senas.py`. x y z van multiplicadas por la relación de aspecto.
- Si cambian los rasgos: reextraer o `--refrescar`, reentrenar, simular y recalibrar.
- **ASL Citizen** tiene licencia de investigación no comercial y sin redistribución: ni
  videos ni puntos van al repo (`data/` está ignorado). WLASL: uso académico (C-UDA).
- Tras cambios: `tools/validar_deletreo.py`, `tools/validar_ensenar.py`,
  `tools/probar_oraciones.py`, `tools/simular_vivo.py` y `tools/smoke_interfaz.py`.

## Comandos clave

```powershell
# Datos (9 GB) y puntos
& .\.venv\Scripts\python.exe tools\descargar_asl_citizen.py --indice
& .\.venv\Scripts\python.exe tools\crear_vocabulario.py
& .\.venv\Scripts\python.exe tools\descargar_asl_citizen.py
& .\.venv\Scripts\python.exe tools\descargar_wlasl_v2.py
& .\.venv\Scripts\python.exe tools\extraer_senas.py

# Señas: medir con personas nuevas y luego entrenar el definitivo
& .\.venv\Scripts\python.exe tools\entrenar_senas.py --refrescar --epocas 160 --redes 4
& .\.venv\Scripts\python.exe tools\simular_vivo.py --calibrar
& .\.venv\Scripts\python.exe tools\entrenar_senas.py --solo-final --epocas 160 --redes 4

# Letras
& .\.venv\Scripts\python.exe tools\extraer_letras_extra.py
& .\.venv\Scripts\python.exe tools\entrenar_letras_v3.py --final

# Reiniciar servidor
$conn = Get-NetTCPConnection -LocalPort 7861 -State Listen -ErrorAction SilentlyContinue
if ($conn) { $conn | ForEach-Object { Stop-Process -Id $_.OwningProcess -Force } }
Start-Process -FilePath ".\.venv\Scripts\python.exe" -ArgumentList '-u','app\app_vivo.py' `
  -WorkingDirectory "D:\2026\PROYECTOS IA\ASL_ViT\ASL_ViT" -WindowStyle Hidden
```

## Limitaciones conocidas

- Pares que aún se confunden: different/but, hope/hungry, music/sing, today/now.
- Las oraciones se midieron encadenando señas sueltas, no con conversación real.
- Sin expresión facial: no distingue preguntas ni negaciones hechas solo con la cara.
- El túnel de Cloudflare es temporal: la dirección cambia al reiniciarlo.
