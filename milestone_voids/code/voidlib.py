"""Toy bond-void problem: thin silicon bonded to diamond, with voids in the bond.

Steady linear conduction on a periodic tile. Heat flux P(x,y) enters at the top of the silicon,
the bottom of the diamond is cooled with a uniform heat-transfer coefficient, and the bond between
silicon and diamond has a thermal resistance that is VOID_FACTOR times higher inside voids.

`transfer` and the finite-volume discretization follow thermal.py / fv.py of the original project
code; the additions are the bond-resistance map, a resolution-independent sample generator, and an
FFT preconditioner.

ALL VOID NUMBERS BELOW ARE ASSUMPTIONS (not confirmed with the industry collaborator).
"""
import time
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

# ------------------------------------------------------------------ geometry and materials
L = 3.2e-3                 # tile side [m]
N = 64                     # dataset grid (50 um pixels)
T_COOLANT_C = 45.0

K_SI, T_SI = 120.0, 10e-6                  # thinned silicon [W/mK], [m]
R_BOND = 2e-8                              # good bond: 0.02 mm^2 K/W
K_DIA, T_DIA = 2000.0, 600e-6              # single-crystal diamond
H_JET = 1e5                                # backside jet cooling [W/m^2K]
SCD = dict(layers=[("slab", K_SI, T_SI), ("R", R_BOND), ("slab", K_DIA, T_DIA)], h=H_JET)
# conventional reference stack, used only to set a realistic power level
SI = dict(layers=[("slab", 120.0, 775e-6), ("R", 7e-6), ("slab", 390.0, 2.7e-3)], h=5e4)

# ------------------------------------------------------------------ assumptions for voids
VOID_FACTOR = 1000.0                       # void resistance = 1000 x R_BOND = 20 mm^2 K/W
#   (a 1 um air gap is 1e-6 m / 0.026 W/mK = 38 mm^2 K/W, i.e. about 1900 x R_BOND)
VOID_RADIUS = (75e-6, 400e-6)              # disc radius range [m]
VOID_AREA_FRACTION = (0.02, 0.15)          # target summed disc area / tile area
P_NO_VOID = 0.10                           # share of samples with a perfect bond
SI_PEAK_RISE = (40.0, 60.0)                # power scaled so the conventional stack peaks at 85-105 C
HEALING_LENGTH = np.sqrt(K_SI * T_SI * VOID_FACTOR * R_BOND)   # lateral length scale over a void [m]

NZ_SI, NZ_DIA, GRADE_DIA = 2, 8, 1.5       # cells through the thickness


# ------------------------------------------------------------------ exact layered solution
def transfer(stack, K):
    """Top-surface temperature per unit top flux for each wavenumber |k| (from thermal.py)."""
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


def k_disc(n, dx):
    k1 = 2 * np.pi * np.fft.fftfreq(n, dx)
    KX, KY = np.meshgrid(k1, k1, indexing="ij")
    return np.sqrt((2 - 2 * np.cos(KX * dx)) + (2 - 2 * np.cos(KY * dx))) / dx   # 5-point lateral stencil


def fourier_solve(P, stack):
    n = P.shape[-1]; dx = L / n
    return np.real(np.fft.ifft2(transfer(stack, k_disc(n, dx)) * np.fft.fft2(P)))


# ------------------------------------------------------------------ sample generator
def _pd(X, x0):
    return (X - x0 + L / 2) % L - L / 2


def sample_params(seed, i):
    """Resolution-independent description of sample i (features in metres, power in W/mm^2)."""
    rng = np.random.default_rng([seed, i])
    p = dict(bg=rng.uniform(0.3, 0.8))
    p["blocks"] = [(rng.uniform(0, L), rng.uniform(0, L), *(rng.uniform(1.5e-3, 5e-3, 2) * 0.25), rng.uniform(0.5, 2.0))
                   for _ in range(rng.integers(3, 7))]
    p["spots"] = [(rng.uniform(0, L), rng.uniform(0, L), rng.uniform(0.2e-3, 1.0e-3) * 0.25, rng.uniform(3.0, 15.0))
                  for _ in range(rng.integers(2, 9))]
    p["voids"] = []
    if rng.random() >= P_NO_VOID:
        target = rng.uniform(*VOID_AREA_FRACTION) * L * L
        area = 0.0
        while area < target:
            r = rng.uniform(*VOID_RADIUS)
            p["voids"].append((rng.uniform(0, L), rng.uniform(0, L), r)); area += np.pi * r * r
    p["si_peak_rise"] = rng.uniform(*SI_PEAK_RISE)
    return p


def rasterize(p, n, ss=4):
    """Unscaled power map [W/m^2] and void area fraction per cell, by ss x ss supersampling."""
    m = n * ss
    x = (np.arange(m) + 0.5) * L / m
    X, Y = np.meshgrid(x, x, indexing="ij")
    P = np.full((m, m), p["bg"])
    for x0, y0, w, h, val in p["blocks"]:
        P[(np.abs(_pd(X, x0)) < w / 2) & (np.abs(_pd(Y, y0)) < h / 2)] = val
    for x0, y0, sig, amp in p["spots"]:
        P += amp * np.exp(-(_pd(X, x0) ** 2 + _pd(Y, y0) ** 2) / (2 * sig ** 2))
    V = np.zeros((m, m))
    for x0, y0, r in p["voids"]:
        V[_pd(X, x0) ** 2 + _pd(Y, y0) ** 2 < r * r] = 1.0
    down = lambda F: F.reshape(n, ss, n, ss).mean(axis=(1, 3))
    return down(P) * 1e6, down(V)


def power_scale(p):
    """Factor that puts the conventional-stack peak rise at p['si_peak_rise'] on the dataset grid."""
    P, _ = rasterize(p, N)
    return p["si_peak_rise"] / fourier_solve(P, SI).max()


# ------------------------------------------------------------------ finite volumes
def z_grid(nz_si=NZ_SI, nz_dia=NZ_DIA, grade=GRADE_DIA):
    w = grade ** np.arange(nz_dia)
    dz = np.concatenate([np.full(nz_si, T_SI / nz_si), T_DIA * w / w.sum()])
    kap = np.concatenate([np.full(nz_si, K_SI), np.full(nz_dia, K_DIA)])
    return dz, kap, nz_si - 1                      # index of the Si/diamond interface


def bond_conductance(V):
    """Per-cell bond conductance [W/m^2K] for void area fraction V (area-weighted)."""
    return (1.0 - V) / R_BOND + V / (VOID_FACTOR * R_BOND)


def assemble(P, G, dz, kap, i_bond, h=H_JET):
    """SPD system for the cell temperatures. P [W/m^2] (n,n); G bond conductance map (n,n)."""
    n = P.shape[0]; dx = L / n; area = dx * dx; nz = len(dz)
    idx = np.arange(nz * n * n).reshape(nz, n, n)
    rows, cols, vals = [], [], []; diag = np.zeros((nz, n, n))

    def couple(a, b, C):
        rows.extend([a.ravel(), b.ravel()]); cols.extend([b.ravel(), a.ravel()]); vals.extend([-C.ravel(), -C.ravel()])
        diag.reshape(-1)[a.ravel()] += C.ravel(); diag.reshape(-1)[b.ravel()] += C.ravel()
    for ax in (1, 2):                                                   # lateral faces, uniform k per layer
        couple(idx, np.roll(idx, -1, axis=ax), np.broadcast_to((kap * dz)[:, None, None], idx.shape))
    Rv = np.broadcast_to((dz[:-1] / (2 * kap[:-1]) + dz[1:] / (2 * kap[1:]))[:, None, None], (nz - 1, n, n)).copy()
    Rv[i_bond] += 1.0 / G
    couple(idx[:-1], idx[1:], area / Rv)
    diag[-1] += area / (dz[-1] / (2 * kap[-1]) + 1.0 / h)
    rows.append(idx.ravel()); cols.append(idx.ravel()); vals.append(diag.ravel())
    A = sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(idx.size, idx.size))
    b = np.zeros(idx.size); b[: n * n] = (P * area).ravel()
    return A, b


def surface(x, P, dz, kap):
    n = P.shape[0]
    return x.reshape(len(dz), n, n)[0] + P * dz[0] / (2 * kap[0])      # half-cell extrapolation to the top


def fft_inverse(n, dz, kap, i_bond, G_uniform, h=H_JET):
    """Exact inverse of the finite-volume operator with a laterally uniform bond conductance."""
    dx = L / n; area = dx * dx; nz = len(dz)
    th = 2 * np.pi * np.fft.fftfreq(n)
    mu = (2 - 2 * np.cos(th))[:, None] + (2 - 2 * np.cos(th))[None, :]
    Rv = dz[:-1] / (2 * kap[:-1]) + dz[1:] / (2 * kap[1:]); Rv[i_bond] += 1.0 / G_uniform
    c = area / Rv
    diag = (kap * dz)[:, None, None] * mu[None] + np.zeros((nz, n, n))
    diag[:-1] += c[:, None, None]; diag[1:] += c[:, None, None]; diag[-1] += area / (dz[-1] / (2 * kap[-1]) + 1.0 / h)
    cp = np.zeros((nz - 1, n, n)); den = np.zeros((nz, n, n)); den[0] = diag[0]
    for i in range(nz - 1):
        cp[i] = -c[i] / den[i]; den[i + 1] = diag[i + 1] + c[i] * cp[i]

    def apply(r):
        Rh = np.fft.fft2(r.reshape(nz, n, n), axes=(1, 2))
        y = np.empty_like(Rh); y[0] = Rh[0] / den[0]
        for i in range(1, nz):
            y[i] = (Rh[i] + c[i - 1] * y[i - 1]) / den[i]
        for i in range(nz - 2, -1, -1):
            y[i] -= cp[i] * y[i + 1]
        return np.real(np.fft.ifft2(y, axes=(1, 2))).ravel()
    return apply


_HYPRE_OPTS = None


def hypre_solve(A, b, tol=1e-8):
    """PCG + BoomerAMG through hypredrive. Returns (x, iterations, seconds)."""
    global _HYPRE_OPTS
    import hypredrive as hd
    if _HYPRE_OPTS is None:
        _HYPRE_OPTS = hd.configure(solver="pcg", preconditioner="amg", general={"statistics": "off"},
                                   pcg={"relative_tol": tol, "max_iter": 500})
    t0 = time.perf_counter()
    r = hd.solve(A, b, options=_HYPRE_OPTS)
    if not r.converged:
        raise RuntimeError("hypre PCG+AMG did not converge")
    return r.x, r.iterations, time.perf_counter() - t0


def fft_pcg(A, b, M, x0, iters):
    """Preconditioned CG from x0; returns the iterate after each requested iteration count."""
    want = sorted(set(iters)); out = {}
    x = x0.copy(); r = b - A @ x; z = M(r); p = z.copy(); rz = r @ z
    if 0 in want:
        out[0] = x.copy()
    bnorm = np.linalg.norm(b)
    for k in range(1, want[-1] + 1):
        if np.linalg.norm(r) <= 1e-13 * bnorm:                      # already exact (e.g. no voids)
            out.update({kk: x.copy() for kk in want if kk >= k})
            break
        Ap = A @ p; a = rz / (p @ Ap)
        x += a * p; r -= a * Ap
        z = M(r); rz_new = r @ z; p = z + (rz_new / rz) * p; rz = rz_new
        if k in want:
            out[k] = x.copy()
    return out


def solve_sample(p, n=N, scale=None, nz_si=NZ_SI, nz_dia=NZ_DIA, grade=GRADE_DIA):
    """Finite-volume + hypre solution of one sample at resolution n. Returns a dict of (n,n) fields."""
    scale = power_scale(p) if scale is None else scale
    P, V = rasterize(p, n); P = P * scale
    dz, kap, ib = z_grid(nz_si, nz_dia, grade)
    G = bond_conductance(V)
    A, b = assemble(P, G, dz, kap, ib)
    x, its, secs = hypre_solve(A, b)
    T_perfect = surface(fft_inverse(n, dz, kap, ib, 1.0 / R_BOND)(b), P, dz, kap)
    return dict(P=P, V=V, T=surface(x, P, dz, kap), T_perfect=T_perfect, its=its, secs=secs, scale=scale)
