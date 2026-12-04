"""Junta los resultados de todos los (g, Nv, By) que ya terminaron. Lo corre job_array.sh al terminar cada triplete
(los graficos se van actualizando); tambien se puede correr a mano en el frontend: python plot_D.py
No recalcula nada: lee los D.dat y G_q.dat de g_*/Nv_*/By_*/.

Para cada g (en g_<g>/):
  - Nv_<Nv>/D_vs_By.dat, Nv_<Nv>/D_vs_By.png: Dxx y Dyy vs By, y el q del minimo de G vs By
  - Nv_<Nv>/G_InAs_vs_By.png: G_2(qx, 0) y G_2(0, qy) de la capa InAs, una curva por By.
    G_2 como en energia() de barrido_q.py: (F propia del InAs + Josephson completo) / (V <|psi_1|^2>)
  - Nv_<Nv>/campos.png: densidad y fase de cada capa en q = 0 (copia de By_<By_campos>/campos.png)
  - invD_vs_By.dat, invD_vs_By.png: 1/Dxx y 1/Dyy vs By, una curva por Nv
En esta carpeta: D_todos.dat (g Nv By Bz Dxx Dyy qx_min qy_min).
"""
import glob
import json
import os
import shutil

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

AQUI = os.path.dirname(os.path.abspath(__file__))
COLORES = ["#2a6fdb", "#e0542e", "#2e9e5b", "#8a4fd0"]
G, NV, BY, BZ, DXX, DYY, QX, QY = range(8)          # columnas de D.dat


def reemplazar(ruta, escribir):
    """Escribe a un temporal y renombra: varias tareas del array pueden estar escribiendo a la vez."""
    os.makedirs(os.path.dirname(ruta), exist_ok=True)
    tmp = os.path.join(os.path.dirname(ruta), f".{os.path.basename(ruta)}.{os.getpid()}.tmp")
    escribir(tmp)
    os.replace(tmp, ruta)


def guardar(fig, ruta):
    reemplazar(ruta, lambda tmp: fig.savefig(tmp, dpi=150, format="png"))
    plt.close(fig)


def guardar_dat(ruta, dat, header):
    reemplazar(ruta, lambda tmp: np.savetxt(tmp, dat, fmt="%.14g", header=header))


def igual(a, b):
    return abs(a - b) < 1e-9


filas = [np.loadtxt(f, ndmin=2)[0] for f in glob.glob(os.path.join(AQUI, "g_*", "Nv_*", "By_*", "D.dat"))]
if not filas:
    raise SystemExit("No hay ningun g_*/Nv_*/By_*/D.dat todavia")
dat = np.array(sorted(filas, key=lambda r: (r[G], r[NV], r[BY])))
guardar_dat(os.path.join(AQUI, "D_todos.dat"), dat, "g  Nv  By  Bz  Dxx  Dyy  qx_min  qy_min")
gs = sorted(set(dat[:, G]))

titulo, by_campos, cfg = "", None, None
try:
    with open(os.path.join(AQUI, "parametros.json")) as fh:
        cfg = json.load(fh)
    hechos = {(round(r[G], 9), int(r[NV]), round(r[BY], 9)) for r in dat}
    falta = [t for t in cfg["tareas"] if (round(t[0], 9), int(t[1]), round(t[2], 9)) not in hechos]
    if falta:
        print(f"Faltan {len(falta)} tripletes (g, Nv, By)")
    p = cfg["params"]
    titulo = (f"$N_x={p['Nx']}$, $dx={p['dx']}$, $K_1={p['K1']}$, $K_2={p['K2']}$, "
              f"$d={p['d']}$, $J={p['J']}$")
    by_campos = cfg.get("By_campos")
except FileNotFoundError:
    pass


# ---------- Para cada g ----------
for g in gs:
    dg = dat[[igual(v, g) for v in dat[:, G]]]
    carpeta_g = os.path.join(AQUI, f"g_{g:.6g}")
    sub = f"$g = {g:g}$" + (f", {titulo}" if titulo else "")

    # Por Nv: D vs By, G_2(q) del InAs para cada By y campos.png
    for nv in sorted(set(int(v) for v in dg[:, NV])):
        d = dg[dg[:, NV] == nv]
        carpeta_nv = os.path.join(carpeta_g, f"Nv_{nv}")
        guardar_dat(os.path.join(carpeta_nv, "D_vs_By.dat"), d[:, [BY, DXX, DYY, QX, QY]],
                    "By  Dxx  Dyy  qx_min  qy_min")
        fig, ax = plt.subplots(1, 2, figsize=(11, 4.3), constrained_layout=True)
        ax[0].plot(d[:, BY], d[:, DXX], "o-", color="#2a6fdb", label="$D_{xx}$")
        ax[0].plot(d[:, BY], d[:, DYY], "s-", color="#e0542e", label="$D_{yy}$")
        ax[0].set_ylabel(r"$D_{ii} = \frac{1}{V}\,\partial^2_{q_i} G$")
        ax[1].plot(d[:, BY], d[:, QX], "o-", color="#2a6fdb", label=r"$q_x^{\min}$")
        ax[1].plot(d[:, BY], d[:, QY], "s-", color="#e0542e", label=r"$q_y^{\min}$")
        ax[1].set_ylabel("$q$ del minimo de $G$")
        for axi in ax:
            axi.set_xlabel("$B_y$")
            axi.legend()
            axi.grid(alpha=0.3)
        fig.suptitle(f"$N_v = {nv}$, " + sub, fontsize=9)
        guardar(fig, os.path.join(carpeta_nv, "D_vs_By.png"))
        # G_q.dat: q G(q,0) G(0,q) G_1(q,0) G_2(q,0) G_1(0,q) G_2(0,q)
        curvas = [(b, np.loadtxt(os.path.join(carpeta_nv, f"By_{b:.6g}", "G_q.dat"))) for b in d[:, BY]]
        bys = [b for b, _ in curvas]
        norm = matplotlib.colors.Normalize(min(bys), max(bys) if max(bys) > min(bys) else min(bys) + 1)
        cmap = plt.get_cmap("viridis")
        fig, ax = plt.subplots(1, 2, figsize=(11, 4.3), sharey=True, constrained_layout=True)
        for b, gq in curvas:
            q = gq[:, 0]
            for axi, col in [(ax[0], 4), (ax[1], 6)]:
                axi.plot(q, gq[:, col], "-", lw=1.5, color=cmap(norm(b)))
        for axi, lab, otro in [(ax[0], "q_x", "q_y"), (ax[1], "q_y", "q_x")]:
            axi.set_xlabel(f"${lab}$")
            axi.set_title(f"$G_2({lab})$, ${otro}=0$ (InAs + Josephson, por $V\\langle|\\psi_1|^2\\rangle$)",
                          fontsize=9)
            axi.grid(alpha=0.3)
        ax[0].set_ylabel(r"$G_2(q)$")
        fig.colorbar(matplotlib.cm.ScalarMappable(norm=norm, cmap=cmap), ax=ax, label="$B_y$")
        fig.suptitle(f"$N_v = {nv}$, " + sub, fontsize=9)
        guardar(fig, os.path.join(carpeta_nv, "G_InAs_vs_By.png"))
        if by_campos is not None:
            origen = os.path.join(carpeta_nv, f"By_{by_campos:.6g}", "campos.png")
            if os.path.isfile(origen):
                reemplazar(os.path.join(carpeta_nv, "campos.png"), lambda tmp: shutil.copyfile(origen, tmp))

    # 1/Dxx y 1/Dyy vs By, una curva por Nv
    nvs = sorted(set(int(v) for v in dg[:, NV]))
    guardar_dat(os.path.join(carpeta_g, "invD_vs_By.dat"),
                np.column_stack([dg[:, NV], dg[:, BY], 1 / dg[:, DXX], 1 / dg[:, DYY]]), "Nv  By  1/Dxx  1/Dyy")
    cmap = plt.get_cmap("viridis")
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.3), constrained_layout=True)
    for c, nv in enumerate(nvs):
        d = dg[dg[:, NV] == nv]
        col = cmap(c / max(len(nvs) - 1, 1))
        for axi, cd in [(ax[0], DXX), (ax[1], DYY)]:
            axi.plot(d[:, BY], 1 / d[:, cd], "o-", ms=4, color=col, label=f"$N_v = {nv}$")
    for axi, k in [(ax[0], "xx"), (ax[1], "yy")]:
        axi.set_xlabel("$B_y$")
        axi.set_ylabel(f"$1/D_{{{k}}}$")
        axi.set_title(f"$1/D_{{{k}}}$ vs $B_y$")
        axi.grid(alpha=0.3)
    ax[1].legend(fontsize=8, loc="center left", bbox_to_anchor=(1.02, 0.5))
    fig.suptitle(sub, fontsize=9)
    guardar(fig, os.path.join(carpeta_g, "invD_vs_By.png"))
    print(f"g = {g:g}: {len(dg)} tripletes, Nv = {nvs} -> g_{g:.6g}/invD_vs_By.png")
