"""False-alarm check for the two impact-weighted seeds. Evaluation only.

Noise 0.5 K, pitches 200, 320, 400 um. At logit > 0, validation and test
false-alarm pixel share on void-free maps. Then the logit is moved, on
validation only, to the item-1 matched false-alarm rate (the four-seed
majority at logit 0). Test counts of the 208 and all-disc detection are
computed after that choice.
"""

def _p(rel):
    import os
    root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
    return os.path.join(root, rel)

import json, sys
import numpy as np

sys.path.insert(0, _p("final_report/session"))
sys.path.insert(0, _p("milestone_voids/code"))
from op_point import (LOGIT_GRID, load_logits, measure_case, nearest, rates)
from metrics import load, VAL, TEST
from inverse_common import void_cells

OUT = _p("final_report/session")
CASES = [("200um", "factor", 4), ("320um", "ncam", 10), ("400um", "ncam", 8)]
# item-1 validation FA of the four-seed majority at logit 0
TARGET = {"200um": 0.0003551136363636364, "320um": 0.0007768110795454545, "400um": 0.001708984375}


def main():
    d = load(_p("milestone_voids/data/voids.npz"))
    discs = {s: void_cells(sl) for s, sl in (("val", VAL), ("test", TEST))}
    impact = np.load(_p("final_report/results/void_impact.npz"))
    hot = impact["mar_peak"] >= 2
    packs = {}
    for split, sl in (("val", VAL), ("test", TEST)):
        packs[split] = dict(P=d["P"][sl], V=d["V"][sl], T=d["T"][sl], T0=d["T_perfect"][sl])
    nets = [(f"weighted{s}", load_logits(f"{OUT}/model_weighted_a0.1_seed{s}_s1425.pt")) for s in (0, 1)]
    rows = []
    for pitch, kind, value in CASES:
        maps = {sp: measure_case(packs[sp]["T"], kind, value, sp) for sp in ("val", "test")}
        logits = {sp: {name: fn(maps[sp], packs[sp]["P"], packs[sp]["T0"]) for name, fn in nets} for sp in ("val", "test")}
        target = TARGET[pitch]
        for name, _ in nets:
            zero = {}
            for sp in ("val", "test"):
                h = hot if sp == "test" else None
                zero[sp] = rates(logits[sp][name] > 0, packs[sp]["V"], discs[sp], h)
            fa, det = [], []
            for t in LOGIT_GRID:
                r = rates(logits["val"][name] > t, packs["val"]["V"], discs["val"], None)
                fa.append(r["fa"]); det.append(r["det_all"])
            thr = float(LOGIT_GRID[nearest(fa, det, target)])
            matched = {}
            for sp in ("val", "test"):
                h = hot if sp == "test" else None
                matched[sp] = rates(logits[sp][name] > thr, packs[sp]["V"], discs[sp], h)
            row = dict(pitch=pitch, method=name, n_seeds=1, n_test=300, n_val=300,
                       n_void_free_test=zero["test"]["n_void_free"], n_void_free_val=zero["val"]["n_void_free"],
                       n_discs_test=zero["test"]["n_discs"],
                       logit0_val_fa=zero["val"]["fa"], logit0_test_fa=zero["test"]["fa"],
                       logit0_hot=zero["test"]["n_hot_found"], logit0_det=zero["test"]["det_all"],
                       target_val_fa=target, matched_threshold=thr,
                       matched_val_fa=matched["val"]["fa"], matched_test_fa=matched["test"]["fa"],
                       matched_hot=matched["test"]["n_hot_found"], matched_det=matched["test"]["det_all"],
                       n_hot=208)
            rows.append(row)
            print(f"{pitch} {name} logit0 valFA {row['logit0_val_fa']:.6f} testFA {row['logit0_test_fa']:.6f} "
                  f"hot {row['logit0_hot']}  matched thr {thr:.3f} valFA {row['matched_val_fa']:.6f} "
                  f"testFA {row['matched_test_fa']:.6f} hot {row['matched_hot']} det {row['matched_det']:.3f}", flush=True)
    json.dump(dict(rows=rows, target="item-1 validation FA of four-seed majority at logit 0"),
              open(f"{OUT}/weighted_fa.json", "w"), indent=1)
    print("wrote weighted_fa.json", flush=True)


if __name__ == "__main__":
    main()
