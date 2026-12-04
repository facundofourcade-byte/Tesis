"""Barrido en (g, Nv, By) de la stiffness de la bicapa: para cada triplete corre barrido_q.main() (G(qx, 0) y G(0, qy)
con el twist q, minimizando con ./minimizador en cada q) en su propio directorio g_<g>/Nv_<Nv>/By_<valor>/, guarda
Dxx, Dyy y el q del minimo en D.dat y hace la figura de densidad y fase en q = 0 (plot_campos.py, campos.png). Los
graficos juntando todos los By, Nv y g los hace plot_D.py.

g: se toma de barrido_q.py. Si g != 0 se corre todo dos veces, con g = 0 y con ese g, en el mismo job array (las
dos corridas van en simultaneo). alfa_2 = 1 + 3.8e-7 K2 g^2 By^2 lo calcula el binario.

Pinning: los pozos se calculan una sola vez por Nv (--pozos, lanzado antes por lanzar.sh): minimizacion en q = 0 sin
pinning, con By = 0 y g = 0, desde la semilla; los pozos del Al van en los Nv vortices de esa solucion. Quedan en
pozos/Nv_<Nv>/pozos.dat, y la psi relajada en pozos/Nv_<Nv>/libre.dat. Todos los By y los dos g de ese Nv usan esos
mismos pozos y arrancan de libre.dat. Vp y w se editan en main() de minimizador.cu. Con Nv = 0 no hay pozos.

Los parametros fisicos y del barrido en q (Nx Ny dx K1 K2 d J g QMAX NQ NFIT) se editan en barrido_q.py; alfa_1,
beta, Vp y w en main() de minimizador.cu. Aca se eligen los Nv y el rango de By. La semilla de cada Nv la genera
generar_semilla.py en --preparar (semillas/seed_Nv<Nv>.dat), salvo los Nv que tengan una propia en SEMILLAS. Para un
Nv dado todos los By y los dos g arrancan de la misma semilla (no es una continuacion).

Uso:
    python run_By.py --preparar   congela la lista de (g, Nv, By) y los parametros de barrido_q.py en parametros.json
    python run_By.py --pozos <j>  pozos del Nv numero j de parametros.json (lo llama job_array.sh --pozos)
    python run_By.py <i>          corre el triplete numero i de parametros.json (lo llama job_array.sh)

Si D.dat ya existe, ese triplete se saltea (para relanzar solo los que fallaron). Borrarlo para recalcular.
"""
import json
import os
import sys

import numpy as np

AQUI = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, AQUI)

# Nv del barrido (plot_D.py grafica 1/Dxx y 1/Dyy vs By con una curva por Nv)
NVS = [0,4,9,16,25,36,49,64,81,100]

# Nv con semilla propia (2*Nx*Ny lineas 'Re Im', primero psi_1, despues psi_2, relativa a esta carpeta).
# Los Nv de NVS que no esten aca usan la semilla de generar_semilla.py (red de vortices del LLL).
SEMILLAS = {
    # 0: "seed_reconstructed.dat",
}
# |psi_1|, |psi_2| rms de las semillas generadas (el minimizador los ajusta)
AMP_SEMILLA = (1.0, 0.01)

# Rango de By (incluye BY_MAX), el mismo para todos los Nv y los dos g.
# La fase de enlace de la capa 2 es By d dx por enlace: conviene By d dx << pi.
BY_MIN, BY_MAX, BY_PASO = 0.0, 6.0, 0.5
# By cuya figura de densidad y fase (q = 0) se copia como g_<g>/Nv_<Nv>/campos.png (None = BY_MIN)
BY_CAMPOS = None

JSON = os.path.join(AQUI, "parametros.json")
BINARIO = os.path.join(AQUI, "minimizador")
PARAMS = ("Nx", "Ny", "dx", "K1", "K2", "d", "J", "QMAX", "NQ", "NFIT")


def directorio(g, Nv, By):
    return os.path.join(AQUI, f"g_{g:.6g}", f"Nv_{Nv}", f"By_{By:.6g}")


def dir_pozos(Nv):
    return os.path.join(AQUI, "pozos", f"Nv_{Nv}")


def preparar():
    import barrido_q as bq
    import generar_semilla
    bys = [float(b) for b in np.round(np.arange(BY_MIN, BY_MAX + BY_PASO / 2, BY_PASO), 10)]
    params = {p: getattr(bq, p) for p in PARAMS}
    gs = [0.0] if float(bq.g) == 0 else [0.0, float(bq.g)]
    nvs = sorted(set(int(nv) for nv in NVS))
    semillas = {nv: os.path.abspath(os.path.join(AQUI, SEMILLAS[nv])) for nv in nvs if nv in SEMILLAS}
    faltan = [f for f in [BINARIO, *semillas.values()] if not os.path.isfile(f)]
    if faltan:
        sys.exit("Faltan: " + ", ".join(faltan))
    os.makedirs(os.path.join(AQUI, "semillas"), exist_ok=True)
    for nv in nvs:
        if nv not in semillas:
            semillas[nv] = os.path.join(AQUI, "semillas", f"seed_Nv{nv}.dat")
            psi, _ = generar_semilla.semilla(params["Nx"], params["Ny"], params["dx"], nv, AMP_SEMILLA)
            generar_semilla.guardar(psi, semillas[nv])
    tareas = [[g, nv, b] for g in gs for nv in nvs for b in bys]
    with open(JSON, "w") as fh:
        json.dump({"tareas": tareas, "gs": gs, "nvs": nvs, "bys": bys,
                   "semillas": {str(k): v for k, v in semillas.items()}, "params": params,
                   "By_campos": bys[0] if BY_CAMPOS is None else float(BY_CAMPOS)}, fh, indent=2)

    nq = 4 * params["NQ"] + 1              # q = 0 con pinning y 2 NQ en qx y en qy
    print(f"g = {gs}, Nv = {nvs}, {len(bys)} By: {bys}")
    print(f"Parametros: {params}")
    print(f"{len(nvs)} tareas de pozos (una minimizacion sin pinning por Nv, By = 0, g = 0)")
    print(f"{len(tareas)} tripletes (g, Nv, By), {nq} minimizaciones cada uno")
    viejos = [nv for nv in nvs if os.path.isfile(os.path.join(dir_pozos(nv), "libre.dat"))]
    if viejos:
        print(f"AVISO: ya hay pozos para Nv = {viejos}, se reusan (borrar pozos/ si cambiaron los parametros)")
    if 0.0 not in bys:
        print("AVISO: By = 0 no esta en el barrido")
    bmax = max(abs(BY_MIN), abs(BY_MAX))
    fase = bmax * params["d"] * params["dx"]
    print(f"Con |By| <= {bmax:g}: By d dx <= {fase:.3g} rad por enlace", end="")
    if len(gs) > 1:
        print(f", alfa_2 - 1 <= {3.8e-7 * params['K2'] * gs[1] ** 2 * bmax ** 2:.3g} (g = {gs[1]:g})", end="")
    print()
    if fase > 0.5:
        print("AVISO: By d dx grande: error de discretizacion grande")
    esp = bq.ESPESOR * bmax ** 2
    print(f"Espesor del Al: -alfa_1 + {bq.ESPESOR:.3g} By^2, el termino de By llega a {esp:.3g}")
    if esp >= 1:
        print("AVISO: con alfa_1 = 1 (main() del .cu) el Al deja de ser superconductor dentro del rango de By")


def calcular_pozos(j):
    """Pozos del Nv numero j: minimizacion en q = 0 sin pinning (By = 0, g = 0) y pozos en sus vortices."""
    import barrido_q as bq
    with open(JSON) as fh:
        cfg = json.load(fh)
    Nv = cfg["nvs"][j]
    for p, v in cfg["params"].items():
        setattr(bq, p, v)
    bq.g, bq.Nv, bq.By, bq.BINARIO = 0.0, Nv, 0.0, BINARIO

    carpeta = dir_pozos(Nv)
    salida = os.path.join(carpeta, "libre.dat")
    if os.path.isfile(salida):
        print(f"Nv = {Nv}: ya existe {salida}, se saltea")
        return
    os.makedirs(carpeta, exist_ok=True)
    os.chdir(carpeta)
    print(f"Pozos de Nv = {Nv} (By = 0, g = 0) en {carpeta}", flush=True)

    s = np.loadtxt(cfg["semillas"][str(Nv)])
    libre = bq.minimizar(0.0, 0.0, (s[:, 0] + 1j * s[:, 1]).reshape(2, bq.Ny, bq.Nx))[2]
    Bz = 2 * np.pi * Nv / (bq.Nx * bq.Ny * bq.dx ** 2)
    R = bq.vortices(libre, bq.dx, Bz, 0.0, bq.d)
    if len(R) != Nv:
        raise RuntimeError(f"Se encontraron {len(R)} vortices en psi_1 con q = 0 sin pinning, se esperaban Nv = {Nv}")
    np.savetxt("pozos.dat", np.reshape(R, (-1, 2)), fmt="%.10f")
    v = libre.ravel()
    np.savetxt(salida + ".tmp", np.column_stack([v.real, v.imag]), fmt="%.16e")
    os.replace(salida + ".tmp", salida)          # libre.dat marca que los pozos de este Nv estan listos
    print("Pozos:", " ".join(f"({X:.3f}, {Y:.3f})" for X, Y in R))
    print(f"Listo: {os.path.join(carpeta, 'pozos.dat')}, {salida}")


def correr(i):
    import barrido_q as bq
    import plot_campos
    with open(JSON) as fh:
        cfg = json.load(fh)
    g, Nv, By = cfg["tareas"][i]
    for p, v in cfg["params"].items():          # los congelados, aunque se haya editado barrido_q.py despues
        setattr(bq, p, v)
    libre, archivo_pozos = (os.path.join(dir_pozos(Nv), f) for f in ("libre.dat", "pozos.dat"))
    if not os.path.isfile(libre):
        sys.exit(f"Faltan los pozos de Nv = {Nv} ({libre}): correr ./lanzar.sh pozos")
    bq.g, bq.Nv, bq.By, bq.SEED, bq.BINARIO = g, Nv, By, libre, BINARIO

    carpeta = directorio(g, Nv, By)
    salida = os.path.join(carpeta, "D.dat")
    if os.path.isfile(salida):
        print(f"g = {g}, Nv = {Nv}, By = {By}: ya existe {salida}, se saltea")
        return
    os.makedirs(carpeta, exist_ok=True)
    os.chdir(carpeta)
    print(f"g = {g}, Nv = {Nv}, By = {By} (indice {i}) en {carpeta}, semilla {bq.SEED}", flush=True)

    Dxx, Dyy, qx0, qy0 = bq.main(pozos=archivo_pozos)
    try:
        plot_campos.figura(carpeta, bq.Nx, bq.Ny, bq.dx, Nv, By, bq.d, g)
    except Exception as e:                       # la figura no tiene que tirar abajo los datos
        print(f"AVISO: fallo plot_campos: {e!r}")
    Bz = 2 * np.pi * Nv / (bq.Nx * bq.Ny * bq.dx ** 2)
    with open(salida + ".tmp", "w") as fh:
        fh.write("# g  Nv  By  Bz  Dxx  Dyy  qx_min  qy_min\n")
        fh.write(f"{g:.10g} {Nv} {By:.10g} {Bz:.14g} {Dxx:.14g} {Dyy:.14g} {qx0:.10g} {qy0:.10g}\n")
    os.replace(salida + ".tmp", salida)
    print(f"Listo: {salida}")


if __name__ == "__main__":
    if sys.argv[1:] == ["--preparar"]:
        preparar()
    elif len(sys.argv) == 3 and sys.argv[1] == "--pozos" and sys.argv[2].isdigit():
        calcular_pozos(int(sys.argv[2]))
    elif len(sys.argv) == 2 and sys.argv[1].isdigit():
        correr(int(sys.argv[1]))
    else:
        sys.exit(__doc__)
