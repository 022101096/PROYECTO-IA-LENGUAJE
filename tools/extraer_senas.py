"""Extrae manos (21 puntos) y referencias del cuerpo de ASL Citizen y WLASL.

Usa los mismos modelos que el navegador (hand_landmarker y pose_landmarker_lite).
Guarda data/senas/<fuente>__<video>.npz con float16 (T, 140) a ~15 cuadros/s:
  0-62 mano A, 63-125 mano B (x*aspecto, y, z*aspecto), 126-139 cuerpo (x, y) de
  nariz, boca, hombros izq/der, codos izq/der y cadera media. NaN = no visible.
"""
import json, os, sys, time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import numpy as np

RAIZ = Path(__file__).resolve().parent.parent
SAL = RAIZ / "data" / "senas"
FPS = 15.0
_m = None


def iniciar():
    try:
        import ctypes
        k = ctypes.windll.kernel32
        k.SetPriorityClass(k.GetCurrentProcess(), 0x4000)  # prioridad baja: no estorbar al usuario
    except Exception:
        pass


def cuadro(manos, pose, asp):
    v = np.full(140, np.nan, np.float32)
    for i, m in enumerate(manos[:2]):
        v[i * 63:i * 63 + 63] = np.array([[q.x * asp, q.y, q.z * asp] for q in m], np.float32).ravel()
    if pose:
        g = lambda *k: (np.mean([pose[j].x for j in k]) * asp, np.mean([pose[j].y for j in k]))
        v[126:] = np.array([g(0), g(9, 10), g(11), g(12), g(13), g(14), g(23, 24)], np.float32).ravel()
    return v


def procesar(a):
    ruta, sal = Path(a[0]), SAL / a[1]
    if sal.exists(): return 0
    import cv2, mediapipe as mp
    from mediapipe.tasks import python as p
    from mediapipe.tasks.python import vision as V
    cv2.setNumThreads(1)
    b = lambda n: p.BaseOptions(model_asset_buffer=(RAIZ / "models" / n).read_bytes())
    h = V.HandLandmarker.create_from_options(V.HandLandmarkerOptions(base_options=b("hand_landmarker.task"),
        running_mode=V.RunningMode.VIDEO, num_hands=2, min_hand_detection_confidence=.4,
        min_hand_presence_confidence=.4, min_tracking_confidence=.4))
    po = V.PoseLandmarker.create_from_options(V.PoseLandmarkerOptions(base_options=b("pose_landmarker_lite.task"),
        running_mode=V.RunningMode.VIDEO))
    c = cv2.VideoCapture(str(ruta)); f = c.get(cv2.CAP_PROP_FPS) or 30.; f = f if 5 < f < 130 else 30.
    sig, i, filas = 0., 0, []
    while i < f * 12:
        ok = c.grab()
        if not ok: break
        if i / f + 1e-6 >= sig:
            ok, im = c.retrieve()
            if not ok: break
            e = 480 / max(im.shape[:2])
            if e < 1: im = cv2.resize(im, None, fx=e, fy=e, interpolation=cv2.INTER_AREA)
            im = mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(im, cv2.COLOR_BGR2RGB))
            ms = int(i / f * 1000); asp = im.width / im.height
            r, q = h.detect_for_video(im, ms), po.detect_for_video(im, ms)
            filas.append(cuadro(r.hand_landmarks, q.pose_landmarks[0] if q.pose_landmarks else None, asp))
            sig += 1 / FPS
        i += 1
    h.close(); po.close(); c.release()
    if len(filas) < 4: return -1
    tmp = sal.with_suffix(".tmp.npz"); np.savez_compressed(tmp, x=np.array(filas, np.float16)); os.replace(tmp, sal)
    return len(filas)


def principal():
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    SAL.mkdir(exist_ok=True)
    trab = [(str(q), "citizen__" + q.stem + ".npz") for q in (RAIZ / "data/asl_citizen/videos").glob("*.mp4")]
    trab += [(str(q), "wlasl__" + q.stem + ".npz") for q in (RAIZ / "data/wlasl_v2/data").rglob("*.mp4")]
    trab = [t for t in trab if not (SAL / t[1]).exists()]
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 14
    lim = int(sys.argv[2]) if len(sys.argv) > 2 else None
    t0, mal = time.time(), 0; trab = trab[:lim]
    print(len(trab), "videos", flush=True)
    with ProcessPoolExecutor(n, initializer=iniciar) as ex:
        fs = [ex.submit(procesar, t) for t in trab]
        for k, f in enumerate(as_completed(fs), 1):
            try: mal += f.result() < 0
            except Exception as e: mal += 1; print("fallo", e, flush=True)
            if k % 500 == 0: print(f"{k}/{len(trab)} {k/(time.time()-t0):.1f} videos/s fallos {mal}", flush=True)
    print("FIN", len(trab), "fallos", mal, round(time.time() - t0), "s", flush=True)


if __name__ == "__main__":
    principal()
