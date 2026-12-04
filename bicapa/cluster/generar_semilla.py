"""Semilla con Nv vortices para minimizador.cu: funcion del nivel de Landau mas bajo (LLL) en el gauge del .cu,
A = (0, Bz x), Bz = 2 pi Nv / (Lx Ly), que cumple exactamente los bordes con q = 0:
    psi(x + Lx, y) = psi(x, y) exp(i Bz Lx y),   psi(x, y + Ly) = psi(x, y).

    f(x, y) = sum_{n = 0 mod m} c_n exp(i k_n y) exp(-|Bz| (x - x_n)^2 / 2),   k_n = 2 pi n / Ly,  x_n = n Lx / |Nv|

(para Nv < 0 se conjuga). Tiene |Nv| ceros, todos de winding sign(Nv). Las filas de vortices estan separadas
m Lx / |Nv| en x (m divisor de |Nv|) y los vortices de una fila Ly / m en y. Con c_n = exp(i pi r j^2 / p),
j = n / m, p = |Nv| / m, cada fila esta corrida una fraccion r / p de Ly / m respecto de la anterior (r = 0
rectangular, r = p/2 centrada); c_{n + Nv} = c_n, que hace falta para el borde en x, pide r p par. Entre todos
los (m, r) se elige la red con mayor distancia minima entre vortices (lo mas cerca de triangular que entra en el
toro). Con Nv = 0 la semilla es uniforme.

Las dos capas tienen la misma f (mismos vortices, en fase como prefiere el Josephson), escalada para que el
valor rms de |psi_k| sea amp_k. El minimizador relaja forma, amplitud y posiciones.

Uso:  python generar_semilla.py Nx Ny dx Nv salida.dat [amp_1 amp_2]
Test: python generar_semilla.py --test
"""
import sys

import numpy as np

from plot_campos import vortices


def lll(x, y, Lx, Ly, Nv, m, r):
    """f(x, y) de arriba (Nv != 0), x e y arrays que se broadcastean."""
    N = abs(Nv)
    Bz = 2 * np.pi * N / (Lx * Ly)
    ell = 1 / np.sqrt(Bz)
    nmin = int(np.floor((np.min(x) - 8 * ell) * N / Lx / m)) * m
    nmax = int(np.ceil((np.max(x) + 8 * ell) * N / Lx / m)) * m
    f = np.zeros(np.broadcast(x, y).shape, complex)
    for n in range(nmin, nmax + 1, m):
        c = np.exp(1j * np.pi * r * (n // m) ** 2 / (N // m))
        f += c * np.exp(2j * np.pi * n * y / Ly - Bz * (x - n * Lx / N) ** 2 / 2)
    return f if Nv > 0 else f.conj()


def dist_minima(xv, yv, Lx, Ly):
    """Distancia minima entre vortices en el toro (Lx en x, Ly en y)."""
    if len(xv) < 2:
        return min(Lx, Ly)
    dxv = np.abs(xv[:, None] - xv[None, :]); dxv = np.minimum(dxv, Lx - dxv)
    dyv = np.abs(yv[:, None] - yv[None, :]); dyv = np.minimum(dyv, Ly - dyv)
    r = np.hypot(dxv, dyv)
    return r[~np.eye(len(xv), dtype=bool)].min()


def semilla(Nx, Ny, dx, Nv, amp=(1.0, 0.2), verbose=True):
    """psi con forma (2, Ny, Nx). Devuelve (psi, descripcion de la red elegida)."""
    Lx, Ly = Nx * dx, Ny * dx
    if Nv == 0:
        return np.array(amp, complex)[:, None, None] * np.ones((2, Ny, Nx)), "uniforme"
    Bz = 2 * np.pi * Nv / (Lx * Ly)
    x, y = np.arange(Nx) * dx, np.arange(Ny)[:, None] * dx
    N = abs(Nv)
    mejor = None
    for m in [m for m in range(1, N + 1) if N % m == 0]:
        p = N // m
        for r in [r for r in range(p) if (r * p) % 2 == 0]:
            f = lll(x, y, Lx, Ly, Nv, m, r)
            n = vortices(np.angle(f), dx, Bz, 0.0, 0.0, 0)
            jv, iv = np.nonzero(n)
            if len(jv) != N or np.any(n[jv, iv] != np.sign(Nv)):
                continue        # algun cero cayo justo entre plaquetas: se descarta esta red
            dmin = dist_minima((iv + 0.5) * dx, (jv + 0.5) * dx, Lx, Ly)
            if mejor is None or dmin > mejor[0] + 1e-9:
                mejor = (dmin, m, r, f)
    if mejor is None:
        raise RuntimeError(f"No se pudo armar una semilla con Nv = {Nv} en esta red")
    dmin, m, r, f = mejor
    f = f / np.sqrt(np.mean(np.abs(f) ** 2))
    desc = (f"red m = {m}, corrimiento por fila r/p = {r}/{N // m}, distancia minima entre vortices "
            f"{dmin:.3g} (Lx = {Lx:g}, Ly = {Ly:g})")
    if verbose:
        print(f"Nv = {Nv}: {desc}")
    return np.array(amp)[:, None, None] * f[None], desc


def guardar(psi, salida):
    s = psi.ravel()        # indice i + Nx (j + Ny k), como el .cu: primero psi_1, despues psi_2
    np.savetxt(salida, np.column_stack([s.real, s.imag]), fmt="%.16e")


def selftest():
    Nx, Ny, dx = 100, 100, 0.2
    Lx, Ly = Nx * dx, Ny * dx
    for Nv in (1, 2, 3, 4, 6, 9, 12, -2):
        Bz = 2 * np.pi * Nv / (Lx * Ly)
        psi, _ = semilla(Nx, Ny, dx, Nv, verbose=False)
        n = vortices(np.angle(psi[0]), dx, Bz, 0.0, 0.0, 0)
        assert abs(n).sum() == abs(Nv) and n.sum() == Nv, (Nv, np.argwhere(n))
        # bordes del .cu con q = 0, evaluando f afuera de la celda
        N = abs(Nv)
        for m, c in [(m, r) for m in range(1, N + 1) if N % m == 0 for r in range(N // m) if r * (N // m) % 2 == 0]:
            y = np.linspace(0, Ly, 7)[:, None]
            x = np.linspace(0, Lx, 5)[None, :]
            f0, fx = lll(x * 0, y, Lx, Ly, Nv, m, c), lll(x * 0 + Lx, y, Lx, Ly, Nv, m, c)
            assert np.allclose(fx, f0 * np.exp(1j * Bz * Lx * y), atol=1e-10 * abs(f0).max()), Nv
            assert np.allclose(lll(x, y * 0 + Ly, Lx, Ly, Nv, m, c), lll(x, y * 0, Lx, Ly, Nv, m, c),
                               atol=1e-10 * abs(f0).max()), Nv
        assert np.allclose(np.sqrt(np.mean(abs(psi) ** 2, axis=(1, 2))), (1.0, 0.2))
    print("selftest ok")


if __name__ == "__main__":
    if sys.argv[1:] == ["--test"]:
        selftest()
    elif len(sys.argv) in (6, 8):
        Nx, Ny, dx, Nv = int(sys.argv[1]), int(sys.argv[2]), float(sys.argv[3]), int(sys.argv[4])
        amp = tuple(map(float, sys.argv[6:8])) if len(sys.argv) == 8 else (1.0, 0.2)
        psi, _ = semilla(Nx, Ny, dx, Nv, amp)
        guardar(psi, sys.argv[5])
    else:
        sys.exit(__doc__)
