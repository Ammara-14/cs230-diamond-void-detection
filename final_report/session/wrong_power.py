"""Wrong power map, evaluation only. Measured temperature comes from the true field.

Scale: per-sample factor ~ N(1, std), clipped to mean ± 3 std (0.10 matches sparse_sensors.py).
Blur: Gaussian sigma 0.25 mm or 0.5 mm (5 or 10 pixels of 50 um). T0 and, for the sheet
method, Td are recomputed from the wrong map. The linear scale uses T0 * factor.

Classical method and smoothing are the validation-IoU choice on the true power map.
The threshold is then re-chosen on the validation split under that same wrong map.
Networks stay at logit > 0.
"""

def _p(rel):
    import os
    root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
    return os.path.join(root, rel)

import json, sys
import numpy as np
from scipy import ndimage

sys.path.insert(0, _p("final_report/session"))
sys.path.insert(0, _p("milestone_voids/code"))
sys.path.insert(0, _p("final_report/code"))
from op_point import load_logits
import voidlib as vl
from metrics import load, VAL, TEST
from inverse_common import classical_statistic, diamond_top, fixed_measurement, score, void_cells
from sparse_sensors import perfect_from_power

OUT = _p("final_report/session")
R = _p("milestone_voids/results/followup")
CONDS = [(0.1, 1), (0.5, 4)]


def main():
    d = load(_p("milestone_voids/data/voids.npz"))
    discs = {s: void_cells(sl) for s, sl in (("val", VAL), ("test", TEST))}
    cl = json.load(open(f"{R}/inverse_classical.json"))
    nets = [(f"mixed{s}", load_logits(f"{R}/model_inverse_mixed_seed{s}.pt")) for s in range(4)]
    dz, kap, ib = vl.z_grid()
    M = vl.fft_inverse(vl.N, dz, kap, ib, 1.0 / vl.R_BOND)
    # one scale draw per sample, shared by val and test indices of the full array
    alphas = {}
    for std in (0.05, 0.10):
        rng = np.random.default_rng([2026, int(std * 1000)])
        alphas[std] = np.clip(rng.normal(1.0, std, len(d["P"])), 1 - 3 * std, 1 + 3 * std)
    blurs = {}
    for mm, sig in ((0.25, 5.0), (0.5, 10.0)):
        Pb = ndimage.gaussian_filter(d["P"], (0, sig, sig), mode="wrap")
        print(f"T0 for blur {mm} mm", flush=True)
        blurs[mm] = (Pb, perfect_from_power(Pb, M, dz, kap))
    rows = []
    cases = [("exact", None)]
    cases += [(f"scale_std_{std:g}", ("scale", std)) for std in (0.05, 0.10)]
    cases += [(f"blur_{mm:g}mm", ("blur", mm)) for mm in (0.25, 0.5)]
    for nz, f in CONDS:
        info = cl[f"noise{nz:g}_x{f}"]
        method = max(info, key=lambda m: info[m]["val_iou"])
        smooth, smooth2 = info[method]["smooth_px"], info[method]["smooth2_px"]
        stored = info[method]["threshold"]
        Tm = {sp: fixed_measurement(d["T"][{"val": VAL, "test": TEST}[sp]], nz, f, sp) for sp in ("val", "test")}
        for name, spec in cases:
            def fields(sl, split):
                P, T0 = d["P"][sl], d["T_perfect"][sl]
                if spec is None:
                    return P, T0, diamond_top(P) if method == "sheet_inversion" else None
                if spec[0] == "scale":
                    a = alphas[spec[1]][sl]
                    return P * a[:, None, None], T0 * a[:, None, None], None
                Pb, T0b = blurs[spec[1]]
                return Pb[sl], T0b[sl], None
            pack = {}
            for sp, sl in (("val", VAL), ("test", TEST)):
                P, T0, Td = fields(sl, sp)
                if method == "sheet_inversion" and Td is None:
                    Td = diamond_top(P)
                elif Td is None:
                    Td = np.zeros_like(P)
                pack[sp] = (P, T0, Td)
            Sv = classical_statistic(method, Tm["val"], pack["val"][0], pack["val"][1], pack["val"][2], smooth, smooth2)
            true = d["V"][VAL] > 0.5
            best = (-1.0, stored)
            for q in np.linspace(0.5, 0.999, 80):
                thr = float(np.quantile(Sv, q))
                pred = Sv > thr
                iou = (pred & true).sum() / (pred | true).sum()
                if iou > best[0]:
                    best = (float(iou), thr)
            thr = best[1]
            St = classical_statistic(method, Tm["test"], pack["test"][0], pack["test"][1], pack["test"][2], smooth, smooth2)
            sc = score(St > thr, d["V"][TEST], discs["test"])
            sc.update(condition=f"noise{nz:g}_x{f}", power=name, method=f"classical:{method}",
                      rule="threshold retuned on validation under this power error",
                      val_iou=best[0], n_test=300, n_seeds=1)
            rows.append(sc)
            print(f"{nz:g} K x{f} {name:16s} {method:16s} val {best[0]:.3f} test IoU {sc['iou']:.3f} det {sc['detection_rate_all']:.3f}", flush=True)
            ious, dets = [], []
            for nm, fn in nets:
                pred = fn(Tm["test"], pack["test"][0], pack["test"][1]) > 0
                scn = score(pred, d["V"][TEST], discs["test"])
                scn.update(condition=f"noise{nz:g}_x{f}", power=name, method=nm, rule="logit>0",
                           n_test=300, n_seeds=1)
                rows.append(scn)
                ious.append(scn["iou"]); dets.append(scn["detection_rate_all"])
            print(f"    nets IoU {np.mean(ious):.3f} ({min(ious):.3f}-{max(ious):.3f}) det {np.mean(dets):.3f}", flush=True)
            json.dump(dict(rows=rows, note="scale clip is mean±3 std; blur sigma is the named length"),
                      open(f"{OUT}/wrong_power.json", "w"), indent=1)
    print("wrote wrong_power.json", flush=True)


if __name__ == "__main__":
    main()
