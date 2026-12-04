"""Figura de 4 paneles del estado minimizado en q = 0 (density_q0.dat, phase_q0.dat de barrido_q.main()):
densidad |psi_k|^2 y fase arg psi_k de cada capa (fila 1: Al, capa 1; fila 2: InAs, capa 2). En los paneles del
InAs se marcan con cruces los centros de los vortices del Al. Guarda campos.png y vortices_Al.dat (x y n).

Vortices: winding gauge-invariante por plaqueta, con los mismos enlaces que Vecinos del .cu,
    phi_x(i,j) = wrap[theta(i+1,j) - theta(i,j) + k By d dx + delta_{i,Nx-1} (Bz Lx y_j + qx Lx)]
    phi_y(i,j) = wrap[theta(i,j+1) - theta(i,j) - Bz x_i dx + delta_{j,Ny-1} qy Ly]
    n = [phi_x(i,j) + phi_y(i+1,j) - phi_x(i,j+1) - phi_y(i,j) + Bz dx^2] / (2 pi),
que es entero y suma Nv sobre toda la red (se chequea). El centro se marca en el centro de la plaqueta.

Lo llama run_By.py al terminar cada (g, Nv, By). A mano:  python plot_campos.py g_<g>/Nv_<Nv>/By_<valor>
Test:  python plot_campos.py --test
"""
import json
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

AQUI = os.path.dirname(os.path.abspath(__file__))


def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def vortices(theta, dx, Bz, By, d, k, tx=0.0, ty=0.0):
    """Winding n[j, i] de la plaqueta con esquina inferior izquierda en el sitio (i, j), para la fase theta[j, i]
    de la capa k (k = 0 Al, 1 InAs). tx = qx Lx, ty = qy Ly."""
    Ny, Nx = theta.shape
    x, y = np.arange(Nx) * dx, np.arange(Ny)[:, None] * dx
    tw_x = np.zeros((Ny, Nx)); tw_x[:, -1] = (Bz * Nx * dx * y + tx)[:, 0]
    tw_y = np.zeros((Ny, Nx)); tw_y[-1, :] = ty
    phx = wrap(np.roll(theta, -1, 1) - theta + k * By * d * dx + tw_x)
    phy = wrap(np.roll(theta, -1, 0) - theta - Bz * x * dx + tw_y)
    n = (phx + np.roll(phy, -1, 1) - np.roll(phx, -1, 0) - phy + Bz * dx ** 2) / (2 * np.pi)
    return np.rint(n).astype(int)


def figura(carpeta, Nx, Ny, dx, Nv, By, d, g=None):
    Lx, Ly = Nx * dx, Ny * dx
    Bz = 2 * np.pi * Nv / (Lx * Ly)
    rho = np.loadtxt(os.path.join(carpeta, "density_q0.dat"), usecols=3).reshape(2, Ny, Nx)
    theta = np.loadtxt(os.path.join(carpeta, "phase_q0.dat"), usecols=3).reshape(2, Ny, Nx)

    n = vortices(theta[0], dx, Bz, By, d, 0)
    if n.sum() != Nv:
        print(f"AVISO: el winding total del Al es {n.sum()}, no Nv = {Nv}")
    jv, iv = np.nonzero(n)
    xv, yv = (iv + 0.5) * dx, (jv + 0.5) * dx
    np.savetxt(os.path.join(carpeta, "vortices_Al.dat"), np.column_stack([xv, yv, n[jv, iv]]),
               fmt=["%.6g", "%.6g", "%d"], header="x  y  n  (centros de plaqueta con winding n != 0, capa Al, q = 0)")
    print(f"{len(xv)} vortices en el Al (winding total {n.sum()})")

    fig, ax = plt.subplots(2, 2, figsize=(10, 8.6), constrained_layout=True)
    ext = [0, Lx, 0, Ly]
    for k, capa in [(0, "Al"), (1, "InAs")]:
        im = ax[k, 0].imshow(rho[k], origin="lower", extent=ext, cmap="viridis")
        fig.colorbar(im, ax=ax[k, 0], shrink=0.85, label=rf"$|\psi_{k + 1}|^2$")
        ax[k, 0].set_title(rf"Densidad $|\psi_{k + 1}|^2$ ({capa})")
        im = ax[k, 1].imshow(theta[k], origin="lower", extent=ext, cmap="twilight", vmin=-np.pi, vmax=np.pi)
        cb = fig.colorbar(im, ax=ax[k, 1], shrink=0.85, ticks=[-np.pi, 0, np.pi], label=rf"$\arg\psi_{k + 1}$")
        cb.ax.set_yticklabels([r"$-\pi$", "0", r"$\pi$"])
        ax[k, 1].set_title(rf"Fase $\arg\psi_{k + 1}$ ({capa})")
    for axi in ax[1]:                                   # vortices del Al sobre el InAs
        axi.plot(xv, yv, "x", color="#e0542e", ms=8, mew=2, label="vortices del Al")
        axi.set_xlim(0, Lx); axi.set_ylim(0, Ly)
    if len(xv):
        ax[1, 0].legend(loc="upper right", fontsize=8)
    for axi in ax.ravel():
        axi.set_xlabel("$x$"); axi.set_ylabel("$y$")
    fig.suptitle((f"$g = {g:g}$, " if g is not None else "") + f"$N_v = {Nv}$, $B_y = {By:g}$, $q = 0$")
    fig.savefig(os.path.join(carpeta, "campos.png"), dpi=130)
    plt.close(fig)


def selftest():
    # vortice (+1) en (5.1, 5.1) y antivortice (-1) en (14.9, 14.9), Bz = 0, red 20x20 con dx = 1:
    # el winding tiene que caer en esas plaquetas, y en ninguna otra
    Nx = Ny = 20
    x, y = np.meshgrid(np.arange(Nx) * 1.0, np.arange(Ny) * 1.0)
    theta = wrap(np.arctan2(y - 5.1, x - 5.1) - np.arctan2(y - 14.9, x - 14.9))
    n = vortices(theta, 1.0, 0.0, 0.3, 1.1, 0)
    assert n[5, 5] == 1 and n[14, 14] == -1 and abs(n).sum() == 2, np.argwhere(n)
    # con Bz != 0 el winding total es Nv para cualquier fase (es una identidad de la suma por plaquetas)
    for Nv in (1, 3, -2):
        Bz = 2 * np.pi * Nv / (Nx * Ny)
        th = np.random.default_rng(abs(Nv)).uniform(-np.pi, np.pi, (Ny, Nx))
        assert vortices(th, 1.0, Bz, 0.0, 0.0, 0).sum() == Nv
    print("selftest ok")


if __name__ == "__main__":
    if sys.argv[1:] == ["--test"]:
        selftest()
    elif len(sys.argv) == 2:
        carpeta = os.path.abspath(sys.argv[1])
        with open(os.path.join(AQUI, "parametros.json")) as fh:
            p = json.load(fh)["params"]
        By = float(os.path.basename(carpeta)[3:])
        Nv = int(os.path.basename(os.path.dirname(carpeta))[3:])
        g = float(os.path.basename(os.path.dirname(os.path.dirname(carpeta)))[2:])
        figura(carpeta, p["Nx"], p["Ny"], p["dx"], Nv, By, p["d"], g)
    else:
        sys.exit(__doc__)
