# Aplicación web

Desde la carpeta del proyecto, activa el entorno virtual y ejecuta:

```powershell
python app\app_web.py
```

La aplicación abre `http://127.0.0.1:7860`. Incluye captura/subida de imágenes, las cinco
predicciones principales y un panel de métricas de entrenamiento que se actualiza automáticamente.
El panel registra pérdida, exactitud, época, lote, GPU y curvas de entrenamiento/validación.
La cámara debe estar en el dispositivo del visitante: al abrir la demo desde otra laptop, el
navegador de esa laptop solicita permiso y transmite la imagen al equipo anfitrión.

Flujo para tomar una foto: pulsa **Activar cámara** y concede permiso al navegador; encuadra la
mano en la vista en vivo y pulsa **Tomar foto**. Confirma la vista previa y pulsa **Detectar letra**.
También se puede seleccionar una imagen desde el dispositivo; esta aparece en la vista previa
automáticamente.

Para observar el entrenamiento real mientras ocurre en el equipo anfitrión:

```powershell
python app\app_web.py --entrenar --sin-mano
```

El dataset original debe estar descomprimido en `data\raw` antes de iniciar el entrenamiento.
No se generan resultados sintéticos; si faltan datos o el entrenamiento falla, el panel lo indica.

En esta PC, la directiva de Control de aplicaciones de Windows bloquea la biblioteca nativa de
MediaPipe. Por eso las imágenes se preparan sin detector, con el modo ya soportado por el proyecto,
y la aplicación clasifica la imagen completa. Centra la mano y usa un fondo despejado:

```powershell
python -m src.preparar_datos --sin-mano --procesos 8
python -m src.entrenar --backbone vit --modo online --batch 32 --workers 4
python -m src.evaluar --backbone vit --workers 4
python app\app_web.py --sin-mano
```

Para continuar desde el checkpoint ViT actual y ajustar sus dos últimos bloques con una tasa de
aprendizaje menor, usando validación y parada temprana:

```powershell
python -m src.entrenar --backbone vit --afinar --epocas 4 --batch 16 --workers 4 --bloques 2
```

La afinación guarda un checkpoint solo si mejora la exactitud de validación respecto al modelo
anterior; el conjunto de prueba se reserva para la evaluación final.

La demo de Hugging Face también usa el modo de imagen completa para mantener el mismo
preprocesamiento; el monitor indica explícitamente esta limitación y muestra exactitud/F1 del
conjunto de prueba cuando termina la evaluación.

Para compartir temporalmente la demo y el monitor:

```powershell
python app\app_web.py --entrenar --sin-mano --compartir
```

El equipo anfitrión debe permanecer encendido y conectado. El enlace de Gradio es temporal y
deja de funcionar al cerrar la aplicación; no equivale a un alojamiento permanente. Las imágenes
enviadas desde visitantes se transmiten al equipo anfitrión para procesarse, sin almacenamiento
intencional por parte de esta aplicación.

**Fuente del dataset:** [ASL Alphabet en Kaggle](https://www.kaggle.com/datasets/grassknoted/asl-alphabet).
El dataset no se incluye en el repositorio.

## Publicación permanente en Hugging Face Spaces

La demo pública permanente se publica después de completar el entrenamiento local. El Space gratuito
usa CPU y puede entrar en reposo; el dataset no se sube, pero el código, el checkpoint y las métricas
se publican en el Space público.

1. Crea una cuenta y un token de escritura en Hugging Face, y guárdalo localmente con `hf auth login`.
   No incluyas el token en el código ni lo compartas por chat.
2. Copia el dataset original en `data\raw`, completa el entrenamiento y confirma que exista
   `models\asl_vit_cabeza.pt`.
3. Define el repositorio destino y publica solo la aplicación y sus artefactos:

```powershell
$env:HF_SPACE_ID = "usuario/nombre-del-space"
python tools\publicar_hf_space.py
```

El publicador rechaza checkpoints inexistentes o entrenamientos incompletos y no sube `data/`.
La URL permanente toma la forma `https://usuario-nombre-del-space.hf.space`.

Funcionamiento de `app_camara.py`:
1. MediaPipe Hand Landmarker localiza la mano en cada cuadro.
2. Se recorta un cuadrado alrededor de la mano (igual que en el entrenamiento).
3. El Vision Transformer predice la letra.
4. El estabilizador acepta la letra si se mantiene en 12 de los últimos 15 cuadros con al menos 60 % de confianza.
5. Las letras forman el texto; «space» agrega un espacio y «del» borra. Para repetir una letra (LL), retira la mano un momento.

Teclas: `V` leer en voz alta · `C` limpiar · `BACKSPACE` borrar · `ESC` salir.
