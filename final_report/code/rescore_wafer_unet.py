"""Rescore the seed-0 wafer retrain.

Original nine conditions, against the four mixed seeds already stored.
Wafer pitches, against the classical thresholds already chosen in wafer_screen.json
(not retuned). One seed. Peak-moving discs are those with marginal tile-peak
rise >= 2 K in void_impact.npz (208 of them).
"""
import json, os, sys
import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "milestone_voids/code"))
sys.path.insert(0, os.path.join(ROOT, "final_report/code"))
import voidlib as vl
from metrics import load, TEST
from inverse_common import (CONDITIONS, classical_statistic, diamond_top, fixed_measurement,
                            load_unet, score, void_cells)
from wafer_screen import downsample, upsample

OUT = os.path.join(ROOT, "final_report/results")
R = os.path.join(ROOT, "milestone_voids/results/followup")
MODEL = OUT + "/model_inverse_wafer_seed0.pt"


def meas_ncam(T, nz, n_cam):
    if n_cam == 16:
        return fixed_measurement(T, nz, 4, "test")
    rng = np.random.default_rng([2026, int(round(nz * 1000)), n_cam, 2])
    c = downsample(T, n_cam)
    if nz > 0:
        c = c + rng.normal(0.0, nz, c.shape)
    return upsample(c, T.shape[-1])


def flags(pred, discs):
    return np.array([pred[j][m].mean() >= 0.5 for j, _, m in discs])


def main():
    d = load(os.path.join(ROOT, "milestone_voids/data/voids.npz"))
    P, V, T, T0 = d["P"][TEST], d["V"][TEST], d["T"][TEST], d["T_perfect"][TEST]
    discs = void_cells(TEST)
    here = os.getcwd()
    os.chdir(os.path.join(ROOT, "milestone_voids/code"))
    net = load_unet(MODEL)
    seeds = []
    for s in range(4):
        seeds.append(load_unet(R + f"/model_inverse_mixed_seed{s}.pt"))
    os.chdir(here)

    nine = []
    for nz, f in CONDITIONS:
        Tm = fixed_measurement(T, nz, f, "test")
        sc = score(net(Tm, P, T0), V, discs)
        seed_iou = []
        for old in seeds:
            seed_iou.append(score(old(Tm, P, T0), V, discs)["iou"])
        row = dict(noise_K=nz, factor=f, pitch_um=50 * f, iou=sc["iou"], detection=sc["detection_rate_all"],
                   by_radius=sc["detection_by_radius_in_healing_lengths"],
                   four_seed_iou=seed_iou, four_seed_mean=float(np.mean(seed_iou)))
        nine.append(row)
        print(f"nine  {50*f:6.0f} um  noise {nz:g}  this seed {sc['iou']:.3f}  "
              f"four-seed mean {np.mean(seed_iou):.3f} ({min(seed_iou):.3f}-{max(seed_iou):.3f})", flush=True)

    wafer = json.load(open(OUT + "/wafer_screen.json"))
    impact = np.load(OUT + "/void_impact.npz")
    hot = impact["mar_peak"] >= 2
    Td = diamond_top(P)
    rows = []
    for rec in wafer["rows"]:
        n_cam, nz = rec["n_cam"], rec["noise_K"]
        Tm = meas_ncam(T, nz, n_cam)
        pred = net(Tm, P, T0)
        sc = score(pred, V, discs)
        found = flags(pred, discs)
        method = rec["best_classical"]
        info = rec["classical"][method]
        cl = classical_statistic(method, Tm, P, T0, Td, info["smooth"], info["smooth2"]) > info["threshold"]
        clf = flags(cl, discs)
        only = found & ~clf & hot
        row = dict(pitch_um=rec["pitch_um"], noise_K=nz, n_cam=n_cam,
                   iou=sc["iou"], detection=sc["detection_rate_all"],
                   by_radius=sc["detection_by_radius_in_healing_lengths"],
                   zero_shot_iou_mean=rec["unet_iou_mean"],
                   classical_iou=rec["best_classical_iou"], classical=method,
                   hot_n=int(hot.sum()), hot_net=int((found & hot).sum()),
                   hot_classical=int((clf & hot).sum()),
                   hot_only_net=int(only.sum()),
                   hot_only_classical=int((~found & clf & hot).sum()),
                   hot_neither=int((~found & ~clf & hot).sum()),
                   only_net_local_median=float(np.median(impact["mar_local"][only])) if only.any() else None,
                   only_net_peak_ge_2=int((impact["mar_peak"][only] >= 2).sum()) if only.any() else 0)
        rows.append(row)
        print(f"wafer {rec['pitch_um']:6.0f} um noise {nz:g}  this {sc['iou']:.3f}  "
              f"zero-shot {rec['unet_iou_mean']:.3f}  classical {rec['best_classical_iou']:.3f}  "
              f"hot only-net {row['hot_only_net']} / net {row['hot_net']} / cl {row['hot_classical']}", flush=True)

    json.dump(dict(note="one seed (0) trained with 267/320/400 um added; classical thresholds not retuned; "
                        "four-seed numbers are the original mixed nets, which never saw those pitches",
                   nine=nine, wafer=rows),
              open(OUT + "/wafer_retrain_seed0.json", "w"), indent=1)


if __name__ == "__main__":
    main()
