"""Temperature impact of the voids the inverse U-Net finds and the classical methods miss.

Not a report. Definitions, in the same sense as inverse_common.score:

  A void is found when at least half of its cells are flagged. A cell belongs to the void when the
  cell centre on the 64-grid lies inside the disc. This is the detection rule already used for the
  milestone tables.

  The network finds a void when a majority of seeds find it. The classical method misses it when
  the best-IoU classical method for that measurement condition misses it. That method's smoothing
  and threshold are the ones chosen on the validation set (inverse_classical.json).

Temperatures are re-solved from the disc geometry. The mass sweep uses the 2-D silicon-sheet model
at 256 points per side (12.5 um). A spot check compares that model with the 3-D hypre solve.
"Local" is the temperature at the void centre relative to a perfect bond. "Peak" is the change in
the hottest point of the tile. "Isolated" is the void on its own. "Marginal" is the void added to
the other voids of the same sample.

    python void_impact.py check
    python void_impact.py label
    python void_impact.py sweep
    python void_impact.py summary
"""
import json, os, sys, time
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "milestone_voids/code"))
import voidlib as vl
from metrics import TEST, load
from inverse_common import (SEED, CONDITIONS, void_cells, fixed_measurement, measure,
                            classical_statistic, diamond_top, load_unet)

OUT = os.path.join(ROOT, "final_report/results")
DATA = os.path.join(ROOT, "milestone_voids")
R = DATA + "/results/followup"
METHODS = ["dT_threshold", "dT_over_power", "sheet_inversion"]
CLAIM = {0.75: 0.13, 1.0: 0.21, 2.0: 0.56, 3.0: 0.80}   # not derived in this file; centre rise / (q * R_void)


def pd(A, a0):
    return (A - a0 + vl.L / 2) % vl.L - vl.L / 2


def lap2d(n):
    idx = np.arange(n * n).reshape(n, n)
    rows = np.concatenate([idx.ravel()] * 4)
    cols = np.concatenate([np.roll(idx, s, a).ravel() for s in (1, -1) for a in (0, 1)])
    return sp.csr_matrix((-np.ones(rows.size), (rows, cols)), shape=(n * n, n * n)) + 4 * sp.eye(n * n)


class Sheet:
    def __init__(self, n):
        self.n = n
        dz, kap, ib = vl.z_grid()
        self.dz, self.kap, self.ib = dz, kap, ib
        self.lap = lap2d(n)
        self.M0 = vl.fft_inverse(n, dz, kap, ib, 1.0 / vl.R_BOND)
        self.area = (vl.L / n) ** 2
        x = (np.arange(n) + 0.5) * vl.L / n
        self.X, self.Y = np.meshgrid(x, x, indexing="ij")

    def prepare(self, P):
        n = self.n
        b = np.zeros(len(self.dz) * n * n)
        b[: n * n] = (P * self.area).ravel()
        x0 = self.M0(b)
        T0 = vl.surface(x0, P, self.dz, self.kap)
        Td = x0.reshape(len(self.dz), n, n)[self.ib + 1]
        return T0, Td

    def solve(self, P, V, Td, T0, factor=1000.0):
        n = self.n
        G = (1.0 - V) / vl.R_BOND + V / (factor * vl.R_BOND)
        Ge = 1.0 / (vl.T_SI / (2 * vl.K_SI) + 1.0 / G + self.dz[self.ib + 1] / (2 * self.kap[self.ib + 1]))
        S = (vl.K_SI * vl.T_SI / self.area) * self.lap + sp.diags(Ge.ravel())
        rhs = (P + Ge * Td).ravel()
        Dinv = 1.0 / S.diagonal()
        Ts, info = spla.cg(S.tocsr(), rhs, x0=(T0 - P * vl.T_SI / (2 * vl.K_SI)).ravel(),
                           M=spla.LinearOperator((n * n, n * n), matvec=lambda r, d=Dinv: r * d),
                           rtol=1e-8, maxiter=2000)
        return Ts.reshape(n, n) + P * vl.T_SI / (2 * vl.K_SI), int(info)


_GRID = {}


def paint(voids, n, ss):
    key = (n, ss)
    if key not in _GRID:
        m = n * ss
        x = (np.arange(m) + 0.5) * vl.L / m
        _GRID[key] = np.meshgrid(x, x, indexing="ij")
    X, Y = _GRID[key]
    V = np.zeros(X.shape)
    for x0, y0, r in voids:
        V[pd(X, x0) ** 2 + pd(Y, y0) ** 2 < r * r] = 1.0
    return V.reshape(n, ss, n, ss).mean(axis=(1, 3))


def at_point(F, x0, y0):
    n = F.shape[0]
    dx = vl.L / n
    fx, fy = x0 / dx - 0.5, y0 / dx - 0.5
    i0, j0 = int(np.floor(fx)) % n, int(np.floor(fy)) % n
    tx, ty = fx - np.floor(fx), fy - np.floor(fy)
    i1, j1 = (i0 + 1) % n, (j0 + 1) % n
    return ((1 - tx) * (1 - ty) * F[i0, j0] + tx * (1 - ty) * F[i1, j0]
            + (1 - tx) * ty * F[i0, j1] + tx * ty * F[i1, j1])


def disc_stats(F, x0, y0, r, X, Y):
    inside = pd(X, x0) ** 2 + pd(Y, y0) ** 2 < r * r
    d = F[inside]
    return float(d.max()) if d.size else float(at_point(F, x0, y0)), float(F[inside].mean()) if d.size else float("nan"), int(d.size)


def hypre_surface(P, V, factor=1000.0):
    n = P.shape[0]
    dz, kap, ib = vl.z_grid()
    G = (1.0 - V) / vl.R_BOND + V / (factor * vl.R_BOND)
    A, b = vl.assemble(P, G, dz, kap, ib)
    x, its, secs = vl.hypre_solve(A, b)
    T = vl.surface(x, P, dz, kap)
    T0 = vl.surface(vl.fft_inverse(n, dz, kap, ib, 1.0 / vl.R_BOND)(b), P, dz, kap)
    return T, T0, int(its), float(secs)


def catalog():
    """One row per test-set disc, in the same order as void_cells(TEST)."""
    discs = void_cells(TEST)
    rows = []
    for j, i in enumerate(range(TEST.start, TEST.stop)):
        for x0, y0, r in vl.sample_params(SEED, i)["voids"]:
            rows.append((j, i, x0, y0, r))
    assert len(rows) == len(discs)
    assert np.allclose([r for *_, r in rows], [r for _, r, _ in discs])
    return rows, discs


def power_and_excess_64(rows, discs):
    d = load(DATA + "/data/voids.npz")
    P, T, T0 = d["P"][TEST], d["T"][TEST], d["T_perfect"][TEST]
    rb = np.load(DATA + "/data/voids_robustness.npz")
    n = vl.N
    x = (np.arange(n) + 0.5) * vl.L / n
    X, Y = np.meshgrid(x, x, indexing="ij")
    out = {k: np.empty(len(rows)) for k in
           ("p_centre", "p_mean", "ex_centre", "ex_max", "ex300_centre", "ex3000_centre", "n_cells")}
    for k, (j, _, x0, y0, r) in enumerate(rows):
        mask = discs[k][2]
        out["n_cells"][k] = mask.sum()
        out["p_centre"][k] = at_point(P[j], x0, y0) / 1e6
        out["p_mean"][k] = P[j][mask].mean() / 1e6
        e = T[j] - T0[j]
        out["ex_centre"][k] = at_point(e, x0, y0)
        out["ex_max"][k] = e[mask].max()
        out["ex300_centre"][k] = at_point(rb["T_disc_300x"][j] - T0[j], x0, y0)
        out["ex3000_centre"][k] = at_point(rb["T_disc_3000x"][j] - T0[j], x0, y0)
    peak64 = T.max((1, 2)) - T0.max((1, 2))
    return out, peak64, P, T, T0


def check():
    t0 = time.time()
    print("sheet vs stored 3-D field, first 5 voided test samples, 64-grid", flush=True)
    sh64 = Sheet(64)
    d = load(DATA + "/data/voids.npz")
    errs = []
    for i in range(TEST.start, TEST.stop):
        p = vl.sample_params(SEED, i)
        if not p["voids"]:
            continue
        scale = vl.power_scale(p)
        P, V = vl.rasterize(p, 64)
        P = P * scale
        stored = d["P"][i - TEST.start + TEST.start]
        # index: load()[TEST] aligns with i-TEST.start; compare full-array index i
        if np.max(np.abs(P - d["P"][i])) > 1.0:
            print("  power mismatch", i, np.max(np.abs(P - d["P"][i])))
        T0, Td = sh64.prepare(P)
        T, info = sh64.solve(P, V, Td, T0)
        e = np.max(np.abs(T - d["T"][i]))
        ep = abs(T.max() - d["T"][i].max())
        errs.append((i, e, ep, info))
        print(f"  sample {i}: max|sheet-3D| {e:.3f} K, |peak| {ep:.3f} K, cg_info {info}", flush=True)
        if len(errs) == 5:
            break

    print("\nuniform heating, 1 W/mm2, one disc. fraction = centre rise / (q*R_void), q*R_void = 20 K", flush=True)
    ratios = [0.5, 0.75, 1.0, 1.5, 2.0, 2.5, 3.0]
    rows = []
    sheets = {g: Sheet(g) for g in (64, 128, 256, 512)}
    for factor in (300.0, 1000.0, 3000.0):
        xi = np.sqrt(vl.K_SI * vl.T_SI * factor * vl.R_BOND)
        full = 1e6 * factor * vl.R_BOND          # q*R_void at 1 W/mm2
        extra = 1e6 * (factor - 1.0) * vl.R_BOND  # q*(R_void - R_bond)
        for ratio in ratios:
            if factor != 1000.0 and ratio not in CLAIM:
                continue
            r = ratio * xi
            rec = dict(factor=factor, r_over_xi=ratio, r_um=r * 1e6, xi_um=xi * 1e6, full_K=full, extra_K=extra)
            for g, sh in sheets.items():
                if factor != 1000.0 and g != 256:
                    continue
                P = np.full((g, g), 1e6)
                V = paint([(vl.L / 2, vl.L / 2, r)], g, 8)
                T0, Td = sh.prepare(P)
                t = time.perf_counter()
                T, info = sh.solve(P, V, Td, T0, factor)
                dt = at_point(T - T0, vl.L / 2, vl.L / 2)
                rec[f"sheet{g}"] = dict(centre_K=dt, frac_qR=dt / full, frac_extra=dt / extra,
                                        peak_K=float(T.max() - T0.max()), secs=time.perf_counter() - t, cg=info)
            if factor == 1000.0 and ratio in CLAIM:
                for g in (64, 128, 256):
                    P = np.full((g, g), 1e6)
                    V = paint([(vl.L / 2, vl.L / 2, r)], g, 8)
                    t = time.perf_counter()
                    T, T0, its, _ = hypre_surface(P, V, factor)
                    dt = at_point(T - T0, vl.L / 2, vl.L / 2)
                    rec[f"hypre{g}"] = dict(centre_K=dt, frac_qR=dt / full, peak_K=float(T.max() - T0.max()),
                                            its=its, secs=time.perf_counter() - t)
                    print(f"  {factor:g}x r/xi {ratio:g} hypre{g}: {dt:.2f} K ({dt/full:.1%}) {time.perf_counter()-t:.1f}s", flush=True)
            if factor == 1000.0:
                s = rec.get("sheet256", {})
                h = rec.get("hypre256", {})
                print(f"  1000x r/xi {ratio:g}: sheet256 {s.get('centre_K', float('nan')):.2f} K "
                      f"({s.get('frac_qR', float('nan')):.1%}) hypre256 {h.get('centre_K', float('nan')):.2f} K "
                      f"claim {CLAIM.get(ratio, float('nan')):.0%}", flush=True)
            rows.append(rec)
    # one 3-D check at the other resistances, r = xi, 256 grid
    for factor in (300.0, 3000.0):
        xi = np.sqrt(vl.K_SI * vl.T_SI * factor * vl.R_BOND)
        P = np.full((256, 256), 1e6)
        V = paint([(vl.L / 2, vl.L / 2, xi)], 256, 8)
        T, T0, its, secs = hypre_surface(P, V, factor)
        dt = at_point(T - T0, vl.L / 2, vl.L / 2)
        full = 1e6 * factor * vl.R_BOND
        print(f"  hypre256 {factor:g}x r/xi 1: {dt:.2f} K ({dt/full:.1%}) {secs:.1f}s {its} its", flush=True)
        rows.append(dict(factor=factor, r_over_xi=1.0, model="hypre256", centre_K=dt, frac_qR=dt / full, secs=secs, its=its))
    json.dump(rows, open(OUT + "/uniform_claim.json", "w"), indent=1)

    print("\nreal voids, isolated, sheet against hypre", flush=True)
    rows_c, _ = catalog()
    meta, _, _, _, _ = power_and_excess_64(rows_c, void_cells(TEST))
    rxi = np.array([r / vl.HEALING_LENGTH for *_, r in rows_c])
    pick = []
    for lo, hi in ((0.5, 0.75), (0.75, 1.0), (1.0, 1.5), (1.5, 3.0)):
        sel = np.where((rxi >= lo) & (rxi < hi))[0]
        if not len(sel):
            continue
        order = np.argsort(meta["p_mean"][sel])
        pick.append(int(sel[order[0]]))
        pick.append(int(sel[order[-1]]))
    sh = {g: sheets[g] for g in (128, 256, 512)}
    spot = []
    for k in pick:
        j, i, x0, y0, r = rows_c[k]
        p = vl.sample_params(SEED, i)
        scale = vl.power_scale(p)
        rec = dict(k=k, sample=i, r_um=r * 1e6, r_over_xi=r / vl.HEALING_LENGTH, p_mean=float(meta["p_mean"][k]))
        for g in (128, 256, 512):
            P, _ = vl.rasterize(p, g)
            P = P * scale
            V = paint([(x0, y0, r)], g, 4)
            T0, Td = sh[g].prepare(P)
            t = time.perf_counter()
            T, info = sh[g].solve(P, V, Td, T0)
            dt = at_point(T - T0, x0, y0)
            rec[f"sheet{g}"] = dict(local_K=dt, peak_K=float(T.max() - T0.max()), secs=time.perf_counter() - t, cg=info)
        if r / vl.HEALING_LENGTH < 1.6 or meta["p_mean"][k] > 2:
            P, _ = vl.rasterize(p, 256)
            P = P * scale
            V = paint([(x0, y0, r)], 256, 4)
            T, T0, its, secs = hypre_surface(P, V)
            rec["hypre256"] = dict(local_K=at_point(T - T0, x0, y0), peak_K=float(T.max() - T0.max()), its=its, secs=secs)
        spot.append(rec)
        h = rec.get("hypre256", {}).get("local_K", float("nan"))
        print(f"  void r/xi {rec['r_over_xi']:.2f} P {rec['p_mean']:.2f}: sheet128 {rec['sheet128']['local_K']:.2f} "
              f"sheet256 {rec['sheet256']['local_K']:.2f} sheet512 {rec['sheet512']['local_K']:.2f} hypre256 {h:.2f}", flush=True)
    json.dump(spot, open(OUT + "/sheet_vs_hypre_spot.json", "w"), indent=1)
    print(f"check done in {time.time()-t0:.0f}s", flush=True)


def _found(pred, discs):
    return np.array([pred[j][mask].mean() >= 0.5 for j, _, mask in discs], dtype=np.uint8)


def label():
    t0 = time.time()
    rows, discs = catalog()
    meta, peak64, P, T, T0 = power_and_excess_64(rows, discs)
    cl = json.load(open(R + "/inverse_classical.json"))
    Td = diamond_top(P)
    rb = np.load(DATA + "/data/voids_robustness.npz")
    print("V_disc_300x vs dataset V", np.max(np.abs(rb["V_disc_300x"] - load(DATA + "/data/voids.npz")["V"][TEST])), flush=True)
    # load_unet reads the dataset through a path relative to the milestone code directory
    here = os.getcwd()
    os.chdir(os.path.join(ROOT, "milestone_voids/code"))
    nets = [load_unet(R + f"/model_inverse_mixed_seed{s}.pt") for s in range(4)]
    nets_v = [load_unet(R + f"/model_inverse_varres_seed{s}.pt") for s in range(3)]
    os.chdir(here)
    n = len(rows)
    found = {k: np.zeros((len(nets) if "fixed" in k else len(nets_v), len(CONDITIONS), n), np.uint8)
             for k in ("fixed", "varres", "fixed300", "varres300", "fixed3000", "varres3000")}
    found["classical"] = np.zeros((len(METHODS), len(CONDITIONS), n), np.uint8)
    found["classical300"] = np.zeros_like(found["classical"])
    found["classical3000"] = np.zeros_like(found["classical"])
    fields = {1000.0: T, 300.0: rb["T_disc_300x"], 3000.0: rb["T_disc_3000x"]}
    for ci, (nz, f) in enumerate(CONDITIONS):
        key = f"noise{nz:g}_x{f}"
        for tag, Ts, fi in (("classical", T, None), ("classical300", fields[300.0], 1), ("classical3000", fields[3000.0], 2)):
            if fi is None:
                Tm = fixed_measurement(Ts, nz, f, "test")
            else:
                Tm = measure(Ts, nz, f, np.random.default_rng([SEED, int(round(nz * 1000)), f, 10 + fi]))
            dest = found["classical" if fi is None else ("classical300" if fi == 1 else "classical3000")]
            for mi, m in enumerate(METHODS):
                c = cl[key][m]
                dest[mi, ci] = _found(classical_statistic(m, Tm, P, T0, Td, c["smooth_px"], c["smooth2_px"]) > c["threshold"], discs)
            group = (("fixed", nets), ("varres", nets_v)) if fi is None else (
                (("fixed300", nets), ("varres300", nets_v)) if fi == 1 else (("fixed3000", nets), ("varres3000", nets_v)))
            for name, models in group:
                for s, model in enumerate(models):
                    found[name][s, ci] = _found(model(Tm, P, T0), discs)
        print(f"labeled {key} ({time.time()-t0:.0f}s)", flush=True)
    reg = np.full((3, n), 255, np.uint8)
    for ri, key in enumerate(("noise0.1_x1", "noise0.5_x1", "noise0.5_x4")):
        mask = np.load(R + f"/inverse_regularized_{key}_masks.npz")["mask"]
        for k, (j, _, maskd) in enumerate(discs):
            if j < len(mask):
                reg[ri, k] = mask[j][maskd].mean() >= 0.5
    best = []
    for nz, f in CONDITIONS:
        key = f"noise{nz:g}_x{f}"
        best.append(max(range(len(METHODS)), key=lambda mi: cl[key][METHODS[mi]]["iou"]))
    np.savez_compressed(OUT + "/void_labels.npz", j=np.array([r[0] for r in rows]),
                        sample=np.array([r[1] for r in rows]), x=np.array([r[2] for r in rows]),
                        y=np.array([r[3] for r in rows]), radius=np.array([r[4] for r in rows]),
                        peak64=peak64, best_method=np.array(best), reg=reg, **meta, **found)
    print("conditions", CONDITIONS)
    print("best method index per condition", best, [METHODS[i] for i in best])
    print(f"label done {time.time()-t0:.0f}s, voids {n}", flush=True)


def _metrics(T, T0, x0, y0, r, X, Y):
    d = T - T0
    local = float(at_point(d, x0, y0))
    mx, mean, ncell = disc_stats(d, x0, y0, r, X, Y)
    return local, float(T.max() - T0.max()), mx, mean


def sweep():
    z = np.load(OUT + "/void_labels.npz")
    j = z["j"]
    x, y, radius = z["x"], z["y"], z["radius"]
    n = len(j)
    keys = ["iso_local", "iso_peak", "iso_discmax", "mar_local", "mar_peak", "p_centre256", "p_mean256"]
    arr = {k: np.full(n, np.nan) for k in keys}
    for fac in (300, 3000):
        for k in ("iso_local", "iso_peak", "mar_local", "mar_peak"):
            arr[f"{k}_{fac}"] = np.full(n, np.nan)
    # which voids to re-solve at 300x and 3000x: lead set of either network family, any condition
    def lead_union(fixed, classical, best):
        net = fixed.mean(0) >= 0.5
        miss = np.zeros(n, bool)
        for ci in range(len(CONDITIONS)):
            miss |= net[ci] & ~classical[best[ci], ci].astype(bool)
        return miss
    do300 = lead_union(z["fixed300"], z["classical300"], z["best_method"]) | lead_union(z["varres300"], z["classical300"], z["best_method"])
    do3000 = lead_union(z["fixed3000"], z["classical3000"], z["best_method"]) | lead_union(z["varres3000"], z["classical3000"], z["best_method"])
    print(f"sweep: {n} voids at 1000x, {int(do300.sum())} at 300x, {int(do3000.sum())} at 3000x", flush=True)
    sh = Sheet(256)
    t0 = time.time()
    done = 0
    for s in range(300):
        ks = np.where(j == s)[0]
        if not len(ks):
            continue
        p = vl.sample_params(SEED, int(z["sample"][ks[0]]))
        scale = vl.power_scale(p)
        P, Vall = vl.rasterize(p, 256)
        P = P * scale
        T0, Td = sh.prepare(P)
        Tall, info = sh.solve(P, Vall, Td, T0)
        if info:
            print(f"  cg did not converge, sample {s}, info {info}", flush=True)
        voids = [(float(x[k]), float(y[k]), float(radius[k])) for k in ks]
        for a, k in enumerate(ks):
            x0, y0, r = voids[a]
            Vone = paint([(x0, y0, r)], 256, 4)
            Tone, _ = sh.solve(P, Vone, Td, T0)
            Trest, _ = sh.solve(P, paint(voids[:a] + voids[a + 1:], 256, 4), Td, T0)
            d_one, peak_one, mx_one, _ = _metrics(Tone, T0, x0, y0, r, sh.X, sh.Y)
            d_all = at_point(Tall - T0, x0, y0)
            d_rest = at_point(Trest - T0, x0, y0)
            arr["iso_local"][k] = d_one
            arr["iso_peak"][k] = peak_one
            arr["iso_discmax"][k] = mx_one
            arr["mar_local"][k] = d_all - d_rest
            arr["mar_peak"][k] = float(Tall.max() - Trest.max())
            arr["p_centre256"][k] = at_point(P, x0, y0) / 1e6
            inside = pd(sh.X, x0) ** 2 + pd(sh.Y, y0) ** 2 < r * r
            arr["p_mean256"][k] = P[inside].mean() / 1e6
            for fac, do in ((300, do300), (3000, do3000)):
                if not do[k]:
                    continue
            done += 1
        # other resistances, per sample, only if needed
        for fac, do in ((300, do300), (3000, do3000)):
            sel = [k for k in ks if do[k]]
            if not sel:
                continue
            Tall_f, _ = sh.solve(P, Vall, Td, T0, fac)
            for k in sel:
                x0, y0, r = float(x[k]), float(y[k]), float(radius[k])
                others = [(float(x[q]), float(y[q]), float(radius[q])) for q in ks if q != k]
                Tone, _ = sh.solve(P, paint([(x0, y0, r)], 256, 4), Td, T0, fac)
                Trest, _ = sh.solve(P, paint(others, 256, 4), Td, T0, fac)
                arr[f"iso_local_{fac}"][k] = at_point(Tone - T0, x0, y0)
                arr[f"iso_peak_{fac}"][k] = float(Tone.max() - T0.max())
                arr[f"mar_local_{fac}"][k] = at_point(Tall_f - T0, x0, y0) - at_point(Trest - T0, x0, y0)
                arr[f"mar_peak_{fac}"][k] = float(Tall_f.max() - Trest.max())
        if s % 10 == 0:
            rate = (s + 1) / (time.time() - t0)
            print(f"  sample {s}/299, {done} voids, {time.time()-t0:.0f}s, ETA {(300-s)/rate:.0f}s", flush=True)
            np.savez_compressed(OUT + "/void_impact.npz", **arr)
    np.savez_compressed(OUT + "/void_impact.npz", **arr)
    print(f"sweep done {time.time()-t0:.0f}s", flush=True)


def _desc(v):
    v = np.asarray(v, float)
    v = v[np.isfinite(v)]
    if not len(v):
        return dict(n=0)
    return dict(n=int(len(v)), mean=float(v.mean()), median=float(np.median(v)),
                p10=float(np.percentile(v, 10)), p90=float(np.percentile(v, 90)),
                max=float(v.max()), min=float(v.min()),
                share_lt_1=float((v < 1).mean()), share_lt_2=float((v < 2).mean()),
                share_2_to_5=float(((v >= 2) & (v < 5)).mean()), share_ge_5=float((v >= 5).mean()))


def summary():
    z = np.load(OUT + "/void_labels.npz")
    a = np.load(OUT + "/void_impact.npz")
    rxi = z["radius"] / vl.HEALING_LENGTH
    bins = [(0.0, 0.75), (0.75, 1.0), (1.0, 1.5), (1.5, 2.0), (2.0, 9.0)]
    pbins = [(0.0, 0.5), (0.5, 1.0), (1.0, 2.0), (2.0, 5.0), (5.0, 100.0)]
    out = dict(definitions=dict(
        found="at least half the 64-grid cells whose centres lie inside the disc are flagged",
        network="a majority of seeds find the void",
        classical="the classical method with the highest test IoU in that condition misses the void; its threshold was chosen on the validation set",
        local="temperature at the void centre minus the perfect-bond temperature there",
        peak="change in the maximum temperature of the tile",
        isolated="that void alone",
        marginal="all voids minus all voids except this one",
        grid="2-D sheet, 256 per side, disc geometry. Dataset-grid numbers are the stored 3-D solve at 64."),
        n_voids=int(len(rxi)))
    # physics of every void, independent of who detects it
    phys = {}
    for name, val in (("iso_local", a["iso_local"]), ("iso_peak", a["iso_peak"]),
                      ("mar_local", a["mar_local"]), ("mar_peak", a["mar_peak"]),
                      ("excess64_centre", z["ex_centre"])):
        phys[name] = dict(all=_desc(val))
        phys[name]["by_radius"] = {f"{lo:g}-{hi:g}": _desc(val[(rxi >= lo) & (rxi < hi)]) for lo, hi in bins}
        phys[name]["by_power"] = {f"{lo:g}-{hi:g}": _desc(val[(z["p_mean"] >= lo) & (z["p_mean"] < hi)]) for lo, hi in pbins}
    out["all_voids_1000x"] = phys
    # fraction of q*(R-R0) using the mean power over the disc
    qR = z["p_mean"] * 1e6 * (1000.0 - 1.0) * vl.R_BOND
    frac = a["iso_local"] / qR
    out["isolated_fraction_of_full_extra"] = dict(all=_desc(frac), by_radius={
        f"{lo:g}-{hi:g}": _desc(frac[(rxi >= lo) & (rxi < hi)]) for lo, hi in bins})
    families = (("fixed", "fixed", "classical"), ("varres", "varres", "classical"),
                ("fixed300", "fixed300", "classical300"), ("varres300", "varres300", "classical300"),
                ("fixed3000", "fixed3000", "classical3000"), ("varres3000", "varres3000", "classical3000"))
    lead = {}
    for name, fk, ck in families:
        fac = 300 if "300" in name and "3000" not in name else (3000 if "3000" in name else 1000)
        if fac == 1000:
            loc, pk = a["mar_local"], a["mar_peak"]
            iso = a["iso_local"]
        else:
            loc, pk, iso = a[f"mar_local_{fac}"], a[f"mar_peak_{fac}"], a[f"iso_local_{fac}"]
        per = {}
        for ci, (nz, f) in enumerate(CONDITIONS):
            net = z[fk][:, ci].mean(0) >= 0.5
            miss = ~z[ck][z["best_method"][ci], ci].astype(bool)
            sel = net & miss
            per[f"noise{nz:g}_x{f}"] = dict(
                n=int(sel.sum()), method=METHODS[int(z["best_method"][ci])],
                r_over_xi=_desc(rxi[sel]), p_mean=_desc(z["p_mean"][sel]),
                mar_local=_desc(loc[sel]), mar_peak=_desc(pk[sel]), iso_local=_desc(iso[sel]),
                excess64=_desc(z["ex_centre"][sel] if fac == 1000 else (z["ex300_centre"] if fac == 300 else z["ex3000_centre"])[sel]),
                by_radius={f"{lo:g}-{hi:g}": dict(n=int(((rxi >= lo) & (rxi < hi) & sel).sum()),
                                                  mar_local=_desc(loc[(rxi >= lo) & (rxi < hi) & sel]),
                                                  mar_peak=_desc(pk[(rxi >= lo) & (rxi < hi) & sel]))
                           for lo, hi in bins})
        lead[name] = per
    out["lead"] = lead
    # regularised inversion, first 100 samples, three conditions, fixed-resistance nets
    reg = {}
    cond_index = {"noise0.1_x1": 1, "noise0.5_x1": 2, "noise0.5_x4": 8}
    for ri, key in enumerate(cond_index):
        ci = cond_index[key]
        covered = z["reg"][ri] < 255
        net = z["fixed"][:, ci].mean(0) >= 0.5
        sel = covered & net & (z["reg"][ri] == 0)
        reg[key] = dict(n_covered_voids=int(covered.sum()), n_lead_vs_regularized=int(sel.sum()),
                        mar_local=_desc(a["mar_local"][sel]), mar_peak=_desc(a["mar_peak"][sel]))
    out["lead_vs_regularized_first100"] = reg
    json.dump(out, open(OUT + "/void_impact_summary.json", "w"), indent=1)
    # short text
    lines = []
    def w(s=""):
        lines.append(s)
        print(s, flush=True)
    w("ALL VOIDS at 1000x, sheet 256")
    for name in ("iso_local", "mar_local", "mar_peak", "excess64_centre"):
        d = phys[name]["all"]
        w(f"  {name:16s} n {d['n']:4d} median {d['median']:.2f}  <1K {d['share_lt_1']:.0%}  <2K {d['share_lt_2']:.0%}  >=5K {d['share_ge_5']:.0%}")
    w("by radius, marginal local median / marginal peak median")
    for b in phys["mar_local"]["by_radius"]:
        w(f"  {b:8s} local {phys['mar_local']['by_radius'][b].get('median', float('nan')):.2f}  peak {phys['mar_peak']['by_radius'][b].get('median', float('nan')):.2f}  n {phys['mar_local']['by_radius'][b]['n']}")
    w("\nLEAD SET (majority of seeds find it, best classical method misses it)")
    for name in lead:
        w(f"\n{name}")
        for key, d in lead[name].items():
            ml, mp = d["mar_local"], d["mar_peak"]
            if ml.get("n", 0) == 0:
                w(f"  {key:14s} n 0")
                continue
            w(f"  {key:14s} n {d['n']:4d} via {d['method']:16s} local med {ml['median']:.2f} (<2K {ml['share_lt_2']:.0%}, >=5K {ml['share_ge_5']:.0%}) "
              f"peak med {mp['median']:.2f} (<2K {mp['share_lt_2']:.0%}, >=5K {mp['share_ge_5']:.0%})")
    open(OUT + "/void_impact_summary.txt", "w").write("\n".join(lines) + "\n")


if __name__ == "__main__":
    dict(check=check, label=label, sweep=sweep, summary=summary)[sys.argv[1]]()
