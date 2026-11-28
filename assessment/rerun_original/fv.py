"""Finite-volume solver for steady 3D heat conduction in a layered chip stack.

Same problem as thermal.py (heat flux P(x,y) in at the top, convective cooling at the
bottom, periodic in x and y), but discretized on a cell-centred grid so it can also handle
what the Fourier solution cannot:
  * temperature-dependent silicon conductivity k(T)  (Picard iteration), and
  * a non-uniform backside heat-transfer map h(x,y)  (e.g. a jet array).

Each linear system is symmetric positive definite and can be solved with SciPy
(sparse direct, or Jacobi-preconditioned CG) or with hypre's PCG + BoomerAMG through
hypredrive.
"""
import time
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

T_COOLANT = 318.15            # 45 C coolant inlet [K]


def k_silicon(T_abs):
    """Silicon thermal conductivity [W/mK], power-law fit around 300-450 K."""
    return 148.0 * (T_abs / 300.0) ** (-1.3)


def build_grid(stack, nz, grade=1.0):
    """Split each slab of the stack into cells.

    nz    : cells per slab (list, one entry per slab, top to bottom)
    grade : geometric growth of cell thickness away from the top of each slab
    Returns dz, k (per cell layer), is_si (first slab = silicon), R_below (interface
    resistance between a cell layer and the next one).
    """
    dz, kap, is_si, R_below = [], [], [], []
    slab, pending_R = 0, 0.0
    for layer in stack["layers"]:
        if layer[0] == "R":
            pending_R += layer[1]
            continue
        _, k, d = layer
        n = nz[slab]
        w = grade ** np.arange(n)
        if dz:                                   # resistance sits on top of this slab
            R_below[-1] = pending_R
        pending_R = 0.0
        dz += list(d * w / w.sum()); kap += [k] * n
        is_si += [slab == 0] * n; R_below += [0.0] * n
        slab += 1
    return np.array(dz), np.array(kap), np.array(is_si), np.array(R_below)


def assemble(P, dx, dz, kcell, R_below, h):
    """Build the SPD system A T = b.  kcell: (nz, nx, ny) cell conductivities; h: scalar or (nx, ny)."""
    nz, nx, ny = kcell.shape
    area = dx * dx
    idx = np.arange(nz * nx * ny).reshape(nz, nx, ny)
    rows, cols, vals = [], [], []
    diag = np.zeros((nz, nx, ny))

    def couple(a, b, G):
        rows.extend([a.ravel(), b.ravel()]); cols.extend([b.ravel(), a.ravel()])
        vals.extend([-G.ravel(), -G.ravel()])
        np.add.at(diag.reshape(-1), a.ravel(), G.ravel())
        np.add.at(diag.reshape(-1), b.ravel(), G.ravel())

    for ax in (1, 2):                            # lateral faces (periodic), harmonic mean
        k2 = np.roll(kcell, -1, axis=ax)
        G = 2 * kcell * k2 / (kcell + k2) * dz[:, None, None]
        couple(idx, np.roll(idx, -1, axis=ax), G)
    # vertical faces: half-cell resistances in series with any interface resistance
    Rv = dz[:-1, None, None] / (2 * kcell[:-1]) + R_below[:-1, None, None] + dz[1:, None, None] / (2 * kcell[1:])
    couple(idx[:-1], idx[1:], area / Rv)
    # convective bottom
    diag[-1] += area / (dz[-1] / (2 * kcell[-1]) + 1.0 / (h * np.ones((nx, ny))))

    rows.append(idx.ravel()); cols.append(idx.ravel()); vals.append(diag.ravel())
    A = sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
                      shape=(idx.size, idx.size))
    b = np.zeros(idx.size); b[idx[0].ravel()] = (P * area).ravel()
    return A, b


def linear_solve(A, b, backend="direct", tol=1e-8, x0=None):
    """Returns (x, info) with info = dict(time=..., iterations=...)."""
    t0 = time.perf_counter()
    if backend == "direct":
        x, its = spla.splu(A.tocsc(), permc_spec="MMD_AT_PLUS_A").solve(b), None   # ordering suited to symmetric A
    elif backend == "cg":                        # Jacobi-preconditioned conjugate gradient
        its = [0]
        M = sp.diags(1.0 / A.diagonal())
        x, flag = spla.cg(A, b, x0=x0, rtol=tol, maxiter=50000, M=M,
                          callback=lambda _: its.__setitem__(0, its[0] + 1))
        its = its[0] if flag == 0 else -its[0]
    elif backend == "hypre":                     # PCG + BoomerAMG through hypredrive
        import hypredrive as hd
        opts = hd.configure(solver="pcg", preconditioner="amg", general={"statistics": "off"},
                            pcg={"relative_tol": tol, "max_iter": 500})
        r = hd.solve(A, b, options=opts)
        if not r.converged:
            raise RuntimeError("hypre PCG+AMG did not converge")
        x, its = r.x, r.iterations
    else:
        raise ValueError(backend)
    return x, dict(time=time.perf_counter() - t0, iterations=its)


def solve(P, stack, dx, nz, grade=1.0, h=None, k_of_T=False, backend="direct",
          tol=1e-8, picard_tol=1e-3, verbose=False):
    """Top-surface temperature rise [K] for one power map P (nx, ny) [W/m^2].

    h       : backside heat-transfer coefficient, scalar or (nx, ny) map; default stack["h"]
    k_of_T  : if True, silicon conductivity follows k_silicon(T) and Picard iterations are used
    Returns (T_surface, stats).
    """
    dzs, kap, is_si, R_below = build_grid(stack, nz, grade)
    h = stack["h"] if h is None else h
    nx, ny = P.shape
    kcell = np.broadcast_to(kap[:, None, None], (len(dzs), nx, ny)).copy()
    stats = dict(unknowns=kcell.size, solves=0, time=0.0, iterations=[])
    T = None
    for it in range(30 if k_of_T else 1):
        if k_of_T and T is not None:
            kcell[is_si] = k_silicon(T_COOLANT + T[is_si])
        elif k_of_T:
            kcell[is_si] = k_silicon(T_COOLANT + 40.0)       # first guess: 40 K rise
        A, b = assemble(P, dx, dzs, kcell, R_below, h)
        x, info = linear_solve(A, b, backend, tol, None if T is None else T.ravel())
        Tn = x.reshape(kcell.shape)
        stats["solves"] += 1; stats["time"] += info["time"]; stats["iterations"].append(info["iterations"])
        change = np.inf if T is None else np.abs(Tn - T).max()
        T = Tn
        if verbose:
            print(f"  picard {it}: max change {change:.3e} K, linear its {info['iterations']}")
        if not k_of_T or change < picard_tol:
            break
    T_surf = T[0] + P * dzs[0] / (2 * kcell[0])               # half-cell extrapolation to the surface
    return T_surf, stats


def jet_array_h(nx, dx, h_mean, pitch=1.6e-3, sigma=0.35e-3, floor=0.4):
    """Simple jet-array heat-transfer map: a peak under each jet on a square pitch,
    decaying to floor * peak between jets, rescaled to the requested area mean."""
    x = (np.arange(nx) + 0.5) * dx
    d = (x + pitch / 2) % pitch - pitch / 2
    bump = np.exp(-(d[:, None] ** 2 + d[None, :] ** 2) / (2 * sigma ** 2))
    h = floor + (1 - floor) * bump
    return h_mean * h / h.mean()
