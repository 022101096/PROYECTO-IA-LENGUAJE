"""Convierte un script en formato 'percent' (# %% / # %% [markdown]) en un notebook .ipynb
EJECUTADO: corre cada celda en orden y guarda su salida de texto y sus figuras.
Uso: python tools/ejecutar_notebook.py notebooks/02_preparacion_de_datos.py

El guardado `if __name__ == "__main__"` es necesario en Windows: los procesos auxiliares
(DataLoader, multiprocessing) vuelven a importar este archivo.
"""
import sys, io, json, base64, contextlib, time, traceback, os
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


class Tee(io.StringIO):
    """Guarda la salida para el notebook y además la muestra en la consola (útil en el entrenamiento)."""
    def __init__(self, consola):
        super().__init__(); self.consola = consola

    def write(self, s):
        self.consola.write(s); self.consola.flush()
        return super().write(s)



def main():
    src = Path(sys.argv[1]).resolve()
    out = src.with_suffix(".ipynb")
    os.chdir(src.parent)
    sys.path.insert(0, str(src.parent.parent))  # para poder hacer "from src import ..."
    texto = src.read_text(encoding="utf-8")

    celdas, actual, tipo = [], [], None
    for linea in texto.splitlines():
        if linea.startswith("# %%"):
            if tipo: celdas.append((tipo, actual))
            tipo = "markdown" if "[markdown]" in linea else "code"; actual = []
        else:
            actual.append(linea)
    if tipo: celdas.append((tipo, actual))

    def limpiar(lineas):
        while lineas and not lineas[-1].strip(): lineas.pop()
        while lineas and not lineas[0].strip(): lineas.pop(0)
        return lineas

    plt.show = lambda *a, **k: None
    ns = {"__name__": "__main__"}
    nb_cells, n_exec = [], 0
    for tipo, lineas in celdas:
        lineas = limpiar(list(lineas))
        if tipo == "markdown":
            md = [l[2:] if l.startswith("# ") else l.lstrip("#") for l in lineas]
            nb_cells.append({"cell_type": "markdown", "metadata": {}, "source": [l + "\n" for l in md[:-1]] + md[-1:]})
            continue
        n_exec += 1
        codigo = "\n".join(lineas)
        buf = Tee(sys.__stdout__); outputs = []; t0 = time.time()
        try:
            with contextlib.redirect_stdout(buf):
                exec(compile(codigo, f"<celda {n_exec}>", "exec"), ns)
            error = None
        except Exception:
            error = traceback.format_exc()
        if buf.getvalue():
            outputs.append({"name": "stdout", "output_type": "stream", "text": buf.getvalue().splitlines(True)})
        for num in plt.get_fignums():
            f = plt.figure(num); b = io.BytesIO(); f.savefig(b, format="png", dpi=90, bbox_inches="tight")
            outputs.append({"output_type": "display_data", "metadata": {},
                            "data": {"image/png": base64.b64encode(b.getvalue()).decode(), "text/plain": ["<Figure>"]}})
        plt.close("all")
        if error:
            outputs.append({"output_type": "error", "ename": "Error", "evalue": "", "traceback": error.splitlines()})
        print(f"celda {n_exec}: {time.time()-t0:.1f} s" + ("  ERROR" if error else ""), flush=True)
        nb_cells.append({"cell_type": "code", "execution_count": n_exec, "metadata": {}, "outputs": outputs,
                         "source": [l + "\n" for l in lineas[:-1]] + lineas[-1:]})
        if error:
            print(error, flush=True); break

    nb = {"cells": nb_cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
          "language_info": {"name": "python", "version": sys.version.split()[0]}}, "nbformat": 4, "nbformat_minor": 5}
    out.write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8")
    print("Notebook ejecutado guardado en", out)


if __name__ == "__main__":
    main()
