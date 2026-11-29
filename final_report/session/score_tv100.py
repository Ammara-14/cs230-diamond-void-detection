"""Four mixed seeds on the first 100 test maps, the same maps as the TV inversion.

Measurements are fixed_measurement, then sliced to 100, matching inverse_robustness_eval.py.
"""

def _p(rel):
    import os
    root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
    return os.path.join(root, rel)

import json, os, sys
import numpy as np

sys.path.insert(0, _p("milestone_voids/code"))
from metrics import load, TEST
from inverse_common import fixed_measurement, load_unet, mask_scores

R = _p("milestone_voids/results/followup")
CONDS = [(0.1, 1), (0.5, 1), (0.5, 4)]


def main():
    d = load(_p("milestone_voids/data/voids.npz"))
    P, V, T, T0 = d["P"][TEST], d["V"][TEST], d["T"][TEST], d["T_perfect"][TEST]
    here = os.getcwd()
    os.chdir(_p("milestone_voids/code"))
    nets = [load_unet(f"{R}/model_inverse_mixed_seed{s}.pt") for s in range(4)]
    os.chdir(here)
    stored = json.load(open(f"{R}/inverse_robustness.json"))["regularized"]
    rows = []
    for nz, f in CONDS:
        key = f"noise{nz:g}_x{f}"
        m = 100
        Tm = fixed_measurement(T, nz, f, "test")[:m]
        ious = [mask_scores(net(Tm, P[:m], T0[:m]), V[:m])["iou"] for net in nets]
        reg = stored[key]
        row = dict(condition=key, n_test=m, n_seeds=4, unet_iou=ious,
                   stored_unet_iou=reg["unet_iou"], stored_regularized=reg["regularized"],
                   stored_threshold=reg["best_threshold"])
        rows.append(row)
        print(f"{key} this {[round(x,3) for x in ious]} stored {[round(x,3) for x in reg['unet_iou']]} "
              f"tv {reg['regularized']:.3f} thr {reg['best_threshold']:.3f}", flush=True)
    json.dump(dict(rows=rows), open(_p("final_report/session/tv100.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
