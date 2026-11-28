"""Pilot: steady 3D heat conduction through a layered chip stack (periodic in x,y).

Exact solution per Fourier mode via transfer matrices. Heat flux P(x,y) enters at the
top (transistor layer, otherwise adiabatic); the bottom of the stack sees convective
cooling h * (T - T_coolant). Returns temperature rise above coolant at the top surface.
"""
import numpy as np

N = 64            # grid points per side
L = 12.8e-3       # domain side [m]  -> 200 um pixels
DX = L / N

# Layer lists, top to bottom: ("slab", conductivity W/mK, thickness m) or ("R", m^2K/W)
STACKS = {
    # Conventional: thick silicon, TIM, copper lid, cold plate (h = 50 kW/m^2K)
    "Si": dict(layers=[("slab", 120.0, 775e-6), ("R", 7e-6), ("slab", 390.0, 2.7e-3)], h=5e4),
    # Thinned silicon bonded to SCD, direct jet cooling (h = 100 kW/m^2K)
    "SCD": dict(layers=[("slab", 120.0, 10e-6), ("R", 2e-8), ("slab", 2000.0, 600e-6)], h=1e5),
}


def wavenumbers(n=N, dx=DX):
    k = 2 * np.pi * np.fft.fftfreq(n, dx)
    kx, ky = np.meshgrid(k, k, indexing="ij")
    return np.sqrt(kx**2 + ky**2)


def transfer(stack, K):
    """Top-surface temperature per unit top flux, for each wavenumber |k|."""
    # Stable impedance recursion Z = T/q, from the cooled bottom up to the top surface.
    K = np.where(np.asarray(K, float) == 0, 1e-3, K)
    Z = np.full_like(K, 1.0 / stack["h"])
    for layer in reversed(stack["layers"]):
        if layer[0] == "slab":
            _, kap, d = layer
            th = np.tanh(K * d)
            Z = (Z + th / (kap * K)) / (1.0 + kap * K * th * Z)
        else:
            Z = Z + layer[1]
    return Z


def solve(P, stack, K=None):
    """P: (..., N, N) heat flux [W/m^2] -> temperature rise [K]."""
    K = wavenumbers() if K is None else K
    G = transfer(stack, K)
    return np.real(np.fft.ifft2(G * np.fft.fft2(P)))


def power_map(rng, n=N, dx=DX, scale=1.0):
    """Random chip-like power map [W/m^2]: blocks of different density plus hotspots.
    scale shrinks all feature sizes (1.0: mm-scale units, 0.2-1 mm hotspots)."""
    x = (np.arange(n) + 0.5) * dx
    X, Y = np.meshgrid(x, x, indexing="ij")
    P = np.full((n, n), rng.uniform(0.3, 0.8))                  # W/mm^2 background
    for _ in range(rng.integers(3, 7)):                         # functional units
        w, hgt = rng.uniform(1.5e-3, 5e-3, 2) * scale
        x0, y0 = rng.uniform(0, n * dx, 2)
        mask = (np.abs((X - x0 + n * dx / 2) % (n * dx) - n * dx / 2) < w / 2) & \
               (np.abs((Y - y0 + n * dx / 2) % (n * dx) - n * dx / 2) < hgt / 2)
        P[mask] = rng.uniform(0.5, 2.0)
    for _ in range(rng.integers(2, 9)):                         # hotspots
        sig = rng.uniform(0.2e-3, 1.0e-3) * scale
        x0, y0 = rng.uniform(0, n * dx, 2)
        dxp = (X - x0 + n * dx / 2) % (n * dx) - n * dx / 2
        dyp = (Y - y0 + n * dx / 2) % (n * dx) - n * dx / 2
        P += rng.uniform(3.0, 15.0) * np.exp(-(dxp**2 + dyp**2) / (2 * sig**2))
    return P * 1e6                                              # -> W/m^2


def radial_spectrum(F, dx=DX):
    """Radially averaged power spectrum of the fluctuation of each field. F: (B, N, N)."""
    F = F - F.mean(axis=(-2, -1), keepdims=True)
    S = np.abs(np.fft.fft2(F)) ** 2
    K = wavenumbers(F.shape[-1], dx)
    kbin = np.round(K / (2 * np.pi / (F.shape[-1] * dx))).astype(int)
    nb = kbin.max() + 1
    spec = np.stack([np.bincount(kbin.ravel(), s.ravel(), nb) for s in S.reshape(-1, *S.shape[-2:])])
    return spec.reshape(*F.shape[:-2], nb), np.arange(nb) * 2 * np.pi / (F.shape[-1] * dx)
