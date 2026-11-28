"""Inverse check, robustness: seeds, unseen void types, and the regularised-inversion baseline.

Writes ../results/followup/inverse_robustness.json and inverse_robustness_tables.md.
Nothing is retrained or retuned here, except the row marked 'retuned on this set', which picks the
threshold methods' smoothing and threshold on the evaluated set itself (an upper bound for them).
"""
import glob, json
import numpy as np
import voidlib as vl
from metrics import load, TEST
from inverse_common import (SEED, CONDITIONS, measure, fixed_measurement, classical_statistic, mask_scores, diamond_top, load_unet)

R = "../results/followup/"
lines = []
out = lambda s="": (lines.append(s), print(s))
d = load()
P, V, T, T0 = d["P"][TEST], d["V"][TEST], d["T"][TEST], d["T_perfect"][TEST]
Td = diamond_top(P)
cl = json.load(open(R + "inverse_classical.json"))
runs = {f.split("inverse_unet_")[-1][:-5]: json.load(open(f)) for f in sorted(glob.glob(R + "inverse_unet_mixed_seed*.json"))}
nets = {t: load_unet(R + f"model_inverse_{t}.pt") for t in runs}
nets_v = {f.split("model_inverse_")[-1][:-3]: load_unet(f) for f in sorted(glob.glob(R + "model_inverse_varres_seed*.pt"))}
ck = lambda nz, f: f"noise{nz:g}_x{f}"
res = dict(seeds=sorted(runs))

# ------------------------------------------------------------------ A. seeds
out(f"## A. Seed-to-seed spread of the all-conditions U-Net ({len(runs)} seeds), 300 test samples\n")
out("| noise [K] | camera pixel [um] | best classical IoU | U-Net IoU, each seed | mean | min | max |"); out("|---|---|---|---|---|---|---|")
res["in_distribution"] = {}
for nz, f in CONDITIONS:
    k = ck(nz, f); v = [r["test"][k]["iou"] for r in runs.values()]; bc = max(cl[k][m]["iou"] for m in cl[k])
    res["in_distribution"][k] = dict(best_classical=bc, unet=v)
    out(f"| {nz:g} | {50 * f} | {bc:.3f} | " + ", ".join(f"{x:.3f}" for x in v) + f" | {np.mean(v):.3f} | {min(v):.3f} | {max(v):.3f} |")
bins = list(next(iter(runs.values()))["test"]["noise0_x1"]["detection_by_radius_in_healing_lengths"])
out("\nShare of voids found by radius in healing lengths, as min-max over seeds (classical = best-IoU classical method):\n")
out("| noise [K] | camera pixel [um] | method | " + " | ".join(bins) + " |"); out("|---|---|---|" + "---|" * len(bins))
for nz, f in ((0.1, 1), (0.5, 1), (0.1, 2), (0.5, 4)):
    k = ck(nz, f); best = max(cl[k], key=lambda m: cl[k][m]["iou"])
    out(f"| {nz:g} | {50 * f} | classical | " + " | ".join(f"{cl[k][best]['detection_by_radius_in_healing_lengths'][b]['rate']:.2f}" for b in bins) + " |")
    rr = [[r["test"][k]["detection_by_radius_in_healing_lengths"][b]["rate"] for r in runs.values()] for b in bins]
    out(f"| {nz:g} | {50 * f} | U-Net | " + " | ".join(f"{min(x):.2f}-{max(x):.2f}" for x in rr) + " |")

# ------------------------------------------------------------------ B. unseen void types
rb = np.load("../data/voids_robustness.npz")
SETS = [("training distribution (discs, 1000 x)", V, T), ("discs, 300 x", rb["V_disc_300x"], rb["T_disc_300x"]),
        ("discs, 3000 x", rb["V_disc_3000x"], rb["T_disc_3000x"]), ("ellipses, 1000 x", rb["V_ellipse"], rb["T_ellipse"]),
        ("irregular blobs, 1000 x", rb["V_irregular"], rb["T_irregular"])]
CONDS_B = [(0.1, 1), (0.5, 1), (0.1, 2), (0.5, 4)]
out("\n## B. Void types the networks never saw (same 300 test power maps; nothing retrained or retuned)\n")
out(f"U-Net (1000 x) = the {len(nets)} networks trained on discs at 1000 x bond. U-Net (100-3162 x) = {len(nets_v)} networks trained on the same discs "
    "with the void resistance drawn per sample between 100 x and 3162 x bond.\n")
out("| void set | noise [K] | camera pixel [um] | threshold on excess T | threshold on excess / power | sheet inversion | threshold methods retuned on this set (upper bound) | U-Net (1000 x) mean | min-max | U-Net (100-3162 x) mean | min-max |")
out("|---|---|---|---|---|---|---|---|---|---|---|")
res["unseen"] = {}
for si, (name, Vs, Ts) in enumerate(SETS):
    Vs, Ts = Vs.astype(float), Ts.astype(float); res["unseen"][name] = {}
    for nz, f in CONDS_B:
        k = ck(nz, f)
        Tm = fixed_measurement(Ts, nz, f, "test") if si == 0 else measure(Ts, nz, f, np.random.default_rng([SEED, int(nz * 1000), f, 10 + si]))
        c = {m: mask_scores(classical_statistic(m, Tm, P, T0, Td, cl[k][m]["smooth_px"], cl[k][m]["smooth2_px"]) > cl[k][m]["threshold"], Vs)["iou"] for m in cl[k]}
        true = Vs > 0.5; oracle = 0.0
        for m in ("dT_threshold", "dT_over_power"):
            for s in (0, 0.5, 1, 1.5, 2, 3):
                S = classical_statistic(m, Tm, P, T0, Td, s, 0)
                for q in np.linspace(0.70, 0.995, 60):
                    pr = S > np.quantile(S, q); oracle = max(oracle, (pr & true).sum() / (pr | true).sum())
        u = [mask_scores(net(Tm, P, T0), Vs) for net in nets.values()]; ui = [x["iou"] for x in u]
        uv = [mask_scores(net(Tm, P, T0), Vs)["iou"] for net in nets_v.values()]
        res["unseen"][name][k] = dict(unet_varres_iou=uv, classical=c, threshold_retuned_upper_bound=float(oracle), unet_iou=ui,
                                      unet_precision=[x["precision"] for x in u], unet_recall=[x["recall"] for x in u])
        out(f"| {name} | {nz:g} | {50 * f} | {c['dT_threshold']:.3f} | {c['dT_over_power']:.3f} | {c['sheet_inversion']:.3f} | {oracle:.3f} | {np.mean(ui):.3f} | {min(ui):.3f}-{max(ui):.3f} | " +
            (f"{np.mean(uv):.3f} | {min(uv):.3f}-{max(uv):.3f} |" if uv else "not run | not run |"))

# ------------------------------------------------------------------ C. regularised inversion
out("\n## C. Regularised model-based inversion against the U-Net (first 100 test samples, training distribution)\n")
out("| noise [K] | camera pixel [um] | best threshold method | regularised inversion | s per map | U-Net mean over seeds | U-Net min-max | U-Net s per map |"); out("|---|---|---|---|---|---|---|---|")
res["regularized"] = {}
for f_ in sorted(glob.glob(R + "inverse_regularized_noise*_x?.json")):
    r = json.load(open(f_)); k = r["condition"]; nz, f = float(k[5:].split("_x")[0]), int(k.split("_x")[1]); m = r["n_test"]
    Tm = fixed_measurement(T, nz, f, "test")[:m]
    thr = max(mask_scores(classical_statistic(mm, Tm, P[:m], T0[:m], Td[:m], cl[k][mm]["smooth_px"], 0) > cl[k][mm]["threshold"], V[:m])["iou"]
              for mm in ("dT_threshold", "dT_over_power"))
    ui = [mask_scores(net(Tm, P[:m], T0[:m]), V[:m])["iou"] for net in nets.values()]
    res["regularized"][k] = dict(best_threshold=thr, regularized=r["test"]["iou"], secs_per_map=r["secs_per_map"], lam=r["lam"], unet_iou=ui)
    out(f"| {nz:g} | {50 * f} | {thr:.3f} | {r['test']['iou']:.3f} | {r['secs_per_map']:.1f} | {np.mean(ui):.3f} | {min(ui):.3f}-{max(ui):.3f} | 0.007 |")
json.dump(res, open(R + "inverse_robustness.json", "w"), indent=1)
open(R + "inverse_robustness_tables.md", "w").write("\n".join(lines) + "\n")
