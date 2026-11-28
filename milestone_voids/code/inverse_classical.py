"""Inverse check, classical baselines (no training): find voids from a degraded surface-temperature map.

  dT_threshold      : smooth (T_measured - T_perfect_bond), threshold in kelvin
  dT_over_power     : the same excess divided by the local power density (an apparent extra resistance)
  sheet_inversion   : solve the 2-D silicon-sheet equation for the bond conductance at each pixel,
                      G = (P + k t lap(T)) / (T - T_diamond), as a local least-squares fit over a small window

Smoothing widths and thresholds are picked per measurement condition on the validation samples (best
pooled IoU) and then applied once to the test samples.
"""
import json, itertools, time
import numpy as np
from scipy import ndimage
import voidlib as vl
from metrics import load, VAL, TEST
from inverse_common import CONDITIONS, fixed_measurement, void_cells, score, diamond_top

d = load()
n = vl.N; c_lat = vl.K_SI * vl.T_SI / (vl.L / n) ** 2
data = {}
for name, sl in (("val", VAL), ("test", TEST)):
    P, V, T, T0 = d["P"][sl], d["V"][sl], d["T"][sl], d["T_perfect"][sl]
    data[name] = dict(P=P, V=V, T=T, T0=T0, Td=diamond_top(P), discs=void_cells(sl))
gs = lambda F, s: F if s == 0 else ndimage.gaussian_filter(F, (0, s, s), mode="wrap")
lap = lambda F: sum(np.roll(F, sh, ax) for sh in (1, -1) for ax in (1, 2)) - 4 * F


def statistic(method, Tm, D, s, s2):
    """Larger = more void-like."""
    if method == "dT_threshold":
        return gs(Tm - D["T0"], s)
    if method == "dT_over_power":
        return gs(Tm - D["T0"], s) / gs(D["P"], max(s, 1.0))                     # K per (W/m^2) = apparent resistance
    Ts = gs(Tm, s) - D["P"] * vl.T_SI / (2 * vl.K_SI)
    num = D["P"] + c_lat * lap(Ts); den = Ts - D["Td"]
    Ge = gs(num * den, s2) / (gs(den * den, s2) + 1e-12)
    return -Ge                                                                    # low conductance = void


GRID = dict(dT_threshold=[(s, 0) for s in (0, 0.5, 1, 1.5, 2, 3)],
            dT_over_power=[(s, 0) for s in (0, 0.5, 1, 1.5, 2, 3)],
            sheet_inversion=[(s, s2) for s in (0, 0.5, 1, 1.5, 2) for s2 in (0, 0.5, 1, 2)])
res = {}
t0 = time.time()
for noise, factor in CONDITIONS:
    key = f"noise{noise:g}_x{factor}"; res[key] = {}
    Tv, Tt = fixed_measurement(data["val"]["T"], noise, factor, "val"), fixed_measurement(data["test"]["T"], noise, factor, "test")
    true_v = data["val"]["V"] > 0.5
    for method, grid in GRID.items():
        best = (-1,)
        for s, s2 in grid:
            S = statistic(method, Tv, data["val"], s, s2)
            for q in np.linspace(0.70, 0.995, 60):                               # thresholds as quantiles of the statistic
                thr = np.quantile(S, q); pred = S > thr
                iou = (pred & true_v).sum() / (pred | true_v).sum()
                if iou > best[0]:
                    best = (iou, s, s2, thr)
        _, s, s2, thr = best
        t1 = time.perf_counter(); pred = statistic(method, Tt, data["test"], s, s2) > thr; ms = (time.perf_counter() - t1) / len(Tt) * 1e3
        r = score(pred, data["test"]["V"], data["test"]["discs"])
        r.update(val_iou=float(best[0]), smooth_px=s, smooth2_px=s2, threshold=float(thr), ms_per_map=ms)
        res[key][method] = r
    print(f"{key:14s} " + "  ".join(f"{m}: IoU {r['iou']:.3f} det {r['detection_rate_all']:.3f}" for m, r in res[key].items()) + f"  ({time.time() - t0:.0f}s)", flush=True)
json.dump(res, open("../results/followup/inverse_classical.json", "w"), indent=1)
