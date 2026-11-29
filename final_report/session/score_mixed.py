"""Score mixed-shape nets on the existing disc, ellipse, and blob test sets.

Same measurement draws as inverse_robustness_eval.py. The 1000x columns are
the four existing mixed seeds. The retuned-threshold numbers are read from the
stored robustness json (that retune was done on the test set; it is an upper bound).
"""

def _p(rel):
    import os
    root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
    return os.path.join(root, rel)

import json, os, sys
import numpy as np
import torch

sys.path.insert(0, _p("final_report/session"))
sys.path.insert(0, _p("milestone_voids/code"))
from score_inputs import UNet
from metrics import load, TEST
from inverse_common import SEED, fixed_measurement, load_unet, mask_scores, measure

OUT = _p("final_report/session")
R = _p("milestone_voids/results/followup")
CONDS = [(0.1, 1), (0.5, 1), (0.1, 2), (0.5, 4)]


def main():
    torch.set_num_threads(1)
    d = load(_p("milestone_voids/data/voids.npz"))
    rb = np.load(_p("milestone_voids/data/voids_robustness.npz"))
    sets = [
        ("discs", d["V"][TEST], d["T"][TEST], None),
        ("ellipses", rb["V_ellipse"], rb["T_ellipse"], 13),
        ("blobs", rb["V_irregular"], rb["T_irregular"], 14),
    ]
    P, T0 = d["P"][TEST], d["T_perfect"][TEST]
    here = os.getcwd()
    os.chdir(_p("milestone_voids/code"))
    old = [(f"discnet{s}", load_unet(f"{R}/model_inverse_mixed_seed{s}.pt")) for s in range(4)]
    os.chdir(here)
    new = []
    for s in (0, 1):
        path = f"{OUT}/model_mixed_shapes_seed{s}.pt"
        if not os.path.exists(path):
            continue
        ck = torch.load(path, map_location="cpu")
        net = UNet(3); net.load_state_dict(ck["state"]); net.eval()
        pm, ps = (d["P"][0:1800] / 1e6).mean(), (d["P"][0:1800] / 1e6).std()
        tm, ts = d["T_perfect"][0:1800].mean(), d["T_perfect"][0:1800].std()

        def predict(Tm, net=net, pm=pm, ps=ps, tm=tm, ts=ts):
            X = torch.tensor(np.stack([
                np.arcsinh((Tm - T0) / 0.5), (P / 1e6 - pm) / ps, (T0 - tm) / ts], 1)).float()
            with torch.no_grad():
                return torch.cat([net(X[i:i + 100]) for i in range(0, len(X), 100)]).squeeze(1).numpy() > 0
        new.append((f"mixed{s}", predict))
    stored = json.load(open(f"{R}/inverse_robustness.json"))["unseen"]
    name_of = {"discs": "training distribution (discs, 1000 x)",
               "ellipses": "ellipses, 1000 x", "blobs": "irregular blobs, 1000 x"}
    rows = []
    for name, V, T, salt in sets:
        V = V.astype(float); T = T.astype(float)
        for nz, f in CONDS:
            Tm = fixed_measurement(T, nz, f, "test") if salt is None else measure(
                T, nz, f, np.random.default_rng([SEED, int(nz * 1000), f, salt]))
            old_iou = [mask_scores(fn(Tm, P, T0), V)["iou"] for _, fn in old]
            new_iou = [mask_scores(fn(Tm), V)["iou"] for _, fn in new]
            key = f"noise{nz:g}_x{f}"
            prev = stored[name_of[name]][key]
            row = dict(set=name, noise_K=nz, pitch_um=50 * f, n_test=300,
                       discnet_iou=old_iou, discnet_mean=float(np.mean(old_iou)),
                       mixed_iou=new_iou,
                       stored_retuned_threshold=prev["threshold_retuned_upper_bound"],
                       stored_dT=prev["classical"]["dT_threshold"],
                       stored_dT_over_power=prev["classical"]["dT_over_power"])
            rows.append(row)
            print(f"{name:9} {nz:g} K {50*f:.0f} um  discnets {row['discnet_mean']:.3f}  "
                  f"mixed {new_iou}  retuned {row['stored_retuned_threshold']:.3f}", flush=True)
    json.dump(dict(rows=rows, note="retuned threshold is the stored test-set upper bound"),
              open(f"{OUT}/mixed_shapes_scores.json", "w"), indent=1)


if __name__ == "__main__":
    main()
