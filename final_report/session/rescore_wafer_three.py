"""Rescore wafer retrains, seeds 0, 1, and 2.

Seed 0 weights stay where they are. Seeds 1 and 2 are the session copies.
Classical cuts are the ones already stored (not retuned). Same measurements
for every seed. Writes only session/wafer_retrain_three.json.
"""

def _p(rel):
    import os
    root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
    return os.path.join(root, rel)

import json, os, sys
import numpy as np

sys.path.insert(0, _p("milestone_voids/code"))
sys.path.insert(0, _p("final_report/code"))
from metrics import load, TEST
from inverse_common import (CONDITIONS, classical_statistic, diamond_top, fixed_measurement,
                            load_unet, score, void_cells)
from wafer_screen import downsample, upsample

OUT = _p("final_report/results")
SESS = _p("final_report/session")
R = _p("milestone_voids/results/followup")
MODELS = [
    ("seed0", OUT + "/model_inverse_wafer_seed0.pt"),
    ("seed1", SESS + "/model_inverse_wafer_seed1.pt"),
    ("seed2", SESS + "/model_inverse_wafer_seed2.pt"),
]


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
    d = load(_p("milestone_voids/data/voids.npz"))
    P, V, T, T0 = d["P"][TEST], d["V"][TEST], d["T"][TEST], d["T_perfect"][TEST]
    discs = void_cells(TEST)
    here = os.getcwd()
    os.chdir(_p("milestone_voids/code"))
    nets = [(name, load_unet(path)) for name, path in MODELS]
    os.chdir(here)
    impact = np.load(OUT + "/void_impact.npz")
    labels = np.load(OUT + "/void_labels.npz")
    hot = impact["mar_peak"] >= 2
    assert np.allclose(labels["radius"], [r for _, r, _ in discs])

    nine = []
    for nz, f in CONDITIONS:
        Tm = fixed_measurement(T, nz, f, "test")
        per = []
        for name, net in nets:
            sc = score(net(Tm, P, T0), V, discs)
            per.append(dict(seed=name, iou=sc["iou"], detection=sc["detection_rate_all"],
                            by_radius=sc["detection_by_radius_in_healing_lengths"]))
        ious = [p["iou"] for p in per]
        row = dict(noise_K=nz, pitch_um=50 * f, n_test=300, n_seeds=3, per_seed=per,
                   iou_mean=float(np.mean(ious)), iou_min=float(min(ious)), iou_max=float(max(ious)))
        nine.append(row)
        print(f"nine {50*f:6.0f} um noise {nz:g}  {row['iou_mean']:.3f} ({row['iou_min']:.3f}-{row['iou_max']:.3f})", flush=True)

    wafer = json.load(open(OUT + "/wafer_screen.json"))
    Td = diamond_top(P)
    rows = []
    for rec in wafer["rows"]:
        n_cam, nz = rec["n_cam"], rec["noise_K"]
        Tm = meas_ncam(T, nz, n_cam)
        method = rec["best_classical"]
        info = rec["classical"][method]
        cl = classical_statistic(method, Tm, P, T0, Td, info["smooth"], info["smooth2"]) > info["threshold"]
        clf = flags(cl, discs)
        per = []
        for name, net in nets:
            pred = net(Tm, P, T0)
            sc = score(pred, V, discs)
            found = flags(pred, discs)
            per.append(dict(seed=name, iou=sc["iou"], detection=sc["detection_rate_all"],
                            hot_net=int((found & hot).sum()),
                            hot_only_net=int((found & ~clf & hot).sum()),
                            by_radius=sc["detection_by_radius_in_healing_lengths"]))
        hot_nets = [p["hot_net"] for p in per]
        ious = [p["iou"] for p in per]
        row = dict(pitch_um=rec["pitch_um"], noise_K=nz, n_cam=n_cam, n_test=300, n_hot=int(hot.sum()),
                   n_seeds=3, per_seed=per,
                   iou_mean=float(np.mean(ious)), iou_min=float(min(ious)), iou_max=float(max(ious)),
                   hot_net_mean=float(np.mean(hot_nets)), hot_net_min=int(min(hot_nets)), hot_net_max=int(max(hot_nets)),
                   hot_classical=int((clf & hot).sum()),
                   classical_iou=float(score(cl, V, discs)["iou"]), classical=method,
                   classical_note="stored cut from wafer_screen, chosen there by test IoU; not retuned here")
        rows.append(row)
        print(f"wafer {rec['pitch_um']:6.0f} um noise {nz:g}  iou {row['iou_mean']:.3f} "
              f"({row['iou_min']:.3f}-{row['iou_max']:.3f})  hot {row['hot_net_min']}-{row['hot_net_max']} "
              f"classical {row['hot_classical']}", flush=True)
    json.dump(dict(nine=nine, wafer=rows,
                   note="three wafer-retrain seeds; seed 0 is the existing checkpoint; classical cuts not retuned"),
              open(SESS + "/wafer_retrain_three.json", "w"), indent=1)
    print("wrote wafer_retrain_three.json", flush=True)


if __name__ == "__main__":
    main()
