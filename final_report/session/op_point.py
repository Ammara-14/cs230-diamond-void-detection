"""Operating-point sweep. Evaluation only. Thresholds chosen on validation.

Noise 0.5 K. Pitches 50 and 200 um use fixed_measurement. 320 and 400 um use the
wafer-screen camera (10 and 8 pixels). False-alarm rate is the flagged-pixel share
on void-free samples. A disc is found when at least half of its cells are flagged.
The 208 discs are those with mar_peak >= 2 K in void_impact.npz, same order as void_cells(TEST).

The matched false-alarm target is the validation false-alarm rate of the four-seed
majority vote at logit 0. The threshold for each method is the validation threshold
closest to that rate. Test numbers are computed after that choice.
"""

def _p(rel):
    import os
    root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
    return os.path.join(root, rel)

import json, os, sys
import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, _p("milestone_voids/code"))
sys.path.insert(0, _p("final_report/code"))
import voidlib as vl
from metrics import load, TRAIN, VAL, TEST
from inverse_common import (SEED, classical_statistic, diamond_top, fixed_measurement, void_cells)
from wafer_screen import downsample, upsample

OUT = _p("final_report/session")
R = _p("milestone_voids/results/followup")
NOISE = 0.5
CASES = [("50um", "factor", 1), ("200um", "factor", 4), ("320um", "ncam", 10), ("400um", "ncam", 8)]
LOGIT_GRID = np.linspace(-8, 6, 57)


def block(ci, co):
    return nn.Sequential(nn.Conv2d(ci, co, 3, padding=1, padding_mode="circular"), nn.GELU(),
                         nn.Conv2d(co, co, 3, padding=1, padding_mode="circular"), nn.GELU())


class UNet(nn.Module):
    def __init__(self, cin, c=16):
        super().__init__()
        self.e1, self.e2, self.e3 = block(cin, c), block(c, 2 * c), block(2 * c, 4 * c)
        self.b = block(4 * c, 4 * c)
        self.d3, self.d2, self.d1 = block(8 * c, 2 * c), block(4 * c, c), block(2 * c, c)
        self.out = nn.Conv2d(c, 1, 1)
        self.pool, self.up = nn.AvgPool2d(2), nn.Upsample(scale_factor=2, mode="bilinear")

    def forward(self, x):
        e1 = self.e1(x); e2 = self.e2(self.pool(e1)); e3 = self.e3(self.pool(e2))
        b = self.b(self.pool(e3))
        y = self.d3(torch.cat([self.up(b), e3], 1))
        y = self.d2(torch.cat([self.up(y), e2], 1))
        y = self.d1(torch.cat([self.up(y), e1], 1))
        return self.out(y)


def load_logits(path):
    torch.set_num_threads(1)
    net = UNet(3)
    net.load_state_dict(torch.load(path, map_location="cpu")["state"])
    net.eval()
    d = load(_p("milestone_voids/data/voids.npz"))
    pm, ps = (d["P"][TRAIN] / 1e6).mean(), (d["P"][TRAIN] / 1e6).std()
    tm, ts = d["T_perfect"][TRAIN].mean(), d["T_perfect"][TRAIN].std()

    def logits(Tm, P, T0):
        X = torch.tensor(np.stack([
            np.arcsinh((Tm - T0) / 0.5), (P / 1e6 - pm) / ps, (T0 - tm) / ts], 1)).float()
        with torch.no_grad():
            return torch.cat([net(X[i:i + 100]) for i in range(0, len(X), 100)]).squeeze(1).numpy()
    return logits


def measure_case(T, kind, value, split):
    if kind == "factor":
        return fixed_measurement(T, NOISE, value, split)
    tag = 1 if split == "val" else 2
    rng = np.random.default_rng([SEED, int(round(NOISE * 1000)), value, tag])
    c = downsample(T, value)
    c = c + rng.normal(0.0, NOISE, c.shape)
    return upsample(c, T.shape[-1])


def rates(mask, V, discs, hot):
    novoid = V.reshape(len(V), -1).max(1) == 0
    found = np.array([mask[j][m].mean() >= 0.5 for j, _, m in discs])
    return dict(fa=float(mask[novoid].mean()) if novoid.any() else None,
                n_void_free=int(novoid.sum()),
                det_all=float(found.mean()), n_discs=int(len(found)),
                det_hot=float(found[hot].mean()) if hot is not None and hot.any() else None,
                n_hot=int(hot.sum()) if hot is not None else 0,
                n_hot_found=int(found[hot].sum()) if hot is not None else 0)


def nearest(fa, det, target):
    return min(range(len(fa)), key=lambda k: (abs(fa[k] - target), -det[k]))


def main():
    d = load(_p("milestone_voids/data/voids.npz"))
    discs = {s: void_cells(sl) for s, sl in (("val", VAL), ("test", TEST))}
    impact = np.load(_p("final_report/results/void_impact.npz"))
    hot = impact["mar_peak"] >= 2
    assert len(hot) == len(discs["test"])
    print(f"test discs {len(discs['test'])} val discs {len(discs['val'])} hot {int(hot.sum())}", flush=True)
    packs = {}
    for split, sl in (("val", VAL), ("test", TEST)):
        P, V, T, T0 = d["P"][sl], d["V"][sl], d["T"][sl], d["T_perfect"][sl]
        print(f"diamond_top {split}", flush=True)
        packs[split] = dict(P=P, V=V, T=T, T0=T0, Td=diamond_top(P))
    paths = [(f"mixed{s}", f"{R}/model_inverse_mixed_seed{s}.pt") for s in range(4)]
    paths.append(("wafer0", _p("final_report/results/model_inverse_wafer_seed0.pt")))
    nets = [(name, load_logits(path)) for name, path in paths]
    cl = json.load(open(f"{R}/inverse_classical.json"))
    wafer = json.load(open(_p("final_report/results/wafer_screen.json")))["rows"]
    rows = []
    for pitch, kind, value in CASES:
        maps = {sp: measure_case(packs[sp]["T"], kind, value, sp) for sp in ("val", "test")}
        if kind == "factor":
            info = cl[f"noise{NOISE:g}_x{value}"]
            method = max(info, key=lambda m: info[m]["val_iou"])
            smooth, smooth2 = info[method]["smooth_px"], info[method]["smooth2_px"]
            stored = info[method]["threshold"]
        else:
            rec = next(r for r in wafer if r["n_cam"] == value and r["noise_K"] == NOISE)
            method = max(rec["classical"], key=lambda m: rec["classical"][m]["val_iou"])
            smooth, smooth2 = rec["classical"][method]["smooth"], rec["classical"][method]["smooth2"]
            stored = rec["classical"][method]["threshold"]
        print(f"{pitch} classical {method} by val IoU", flush=True)
        stat = {sp: classical_statistic(method, maps[sp], packs[sp]["P"], packs[sp]["T0"], packs[sp]["Td"], smooth, smooth2)
                for sp in ("val", "test")}
        logits = {sp: {name: fn(maps[sp], packs[sp]["P"], packs[sp]["T0"]) for name, fn in nets} for sp in ("val", "test")}
        # majority at logit 0 on validation sets the matched false-alarm target
        maj0 = np.mean([logits["val"][f"mixed{s}"] > 0 for s in range(4)], 0) >= 0.5
        target = rates(maj0, packs["val"]["V"], discs["val"], None)["fa"]
        # classical threshold grid from validation quantiles, plus the stored cut
        qs = np.quantile(stat["val"], np.linspace(0.5, 0.999, 80))
        cgrid = np.unique(np.concatenate([qs, [stored]]))

        def eval_mask(split, mask):
            h = hot if split == "test" else None
            return rates(mask, packs[split]["V"], discs[split], h)

        def choose_logit(name):
            fa, det = [], []
            for t in LOGIT_GRID:
                r = eval_mask("val", logits["val"][name] > t)
                fa.append(r["fa"]); det.append(r["det_all"])
            return LOGIT_GRID[nearest(fa, det, target)]

        chosen = {name: float(choose_logit(name)) for name, _ in nets}
        # shared threshold for the majority, matched on validation
        fa, det = [], []
        for t in LOGIT_GRID:
            maj = np.mean([logits["val"][f"mixed{s}"] > t for s in range(4)], 0) >= 0.5
            r = eval_mask("val", maj)
            fa.append(r["fa"]); det.append(r["det_all"])
        chosen["majority4"] = float(LOGIT_GRID[nearest(fa, det, target)])
        fa, det = [], []
        for t in cgrid:
            r = eval_mask("val", stat["val"] > t)
            fa.append(r["fa"]); det.append(r["det_all"])
        chosen["classical"] = float(cgrid[nearest(fa, det, target)])

        specs = []
        for s in range(4):
            specs.append((f"mixed{s}", "logit>0", logits["test"][f"mixed{s}"] > 0, 0.0))
            specs.append((f"mixed{s}", "matched_fa", logits["test"][f"mixed{s}"] > chosen[f"mixed{s}"], chosen[f"mixed{s}"]))
        maj_def = np.mean([logits["test"][f"mixed{s}"] > 0 for s in range(4)], 0) >= 0.5
        maj_m = np.mean([logits["test"][f"mixed{s}"] > chosen["majority4"] for s in range(4)], 0) >= 0.5
        specs.append(("majority4", "logit>0", maj_def, 0.0))
        specs.append(("majority4", "matched_fa", maj_m, chosen["majority4"]))
        specs.append(("wafer0", "logit>0", logits["test"]["wafer0"] > 0, 0.0))
        specs.append(("wafer0", "matched_fa", logits["test"]["wafer0"] > chosen["wafer0"], chosen["wafer0"]))
        specs.append((f"classical:{method}", "stored_val_iou_cut", stat["test"] > stored, stored))
        specs.append((f"classical:{method}", "matched_fa", stat["test"] > chosen["classical"], chosen["classical"]))
        for name, rule, mask, thr in specs:
            rec = eval_mask("test", mask)
            # validation FA at the same threshold, for the record
            if name.startswith("classical"):
                vmask = stat["val"] > thr
            elif name == "majority4":
                vmask = np.mean([logits["val"][f"mixed{s}"] > thr for s in range(4)], 0) >= 0.5
            else:
                vmask = logits["val"][name] > thr
            vfa = eval_mask("val", vmask)["fa"]
            rec.update(pitch=pitch, method=name, rule=rule, threshold=thr, val_fa=vfa,
                       target_val_fa=target, noise_K=NOISE, n_test=int(len(packs["test"]["V"])),
                       n_val=int(len(packs["val"]["V"])))
            rows.append(rec)
            print(f"{pitch:5s} {name:22s} {rule:20s} valFA {vfa:.4f} testFA {rec['fa']:.4f} "
                  f"det {rec['det_all']:.3f} hot {rec['n_hot_found']}/{rec['n_hot']}", flush=True)
        json.dump(dict(assumption="noise 0.5 K per camera pixel; pitches 320 and 400 um are the wafer camera",
                       target_rule="validation FA of four-seed majority at logit 0",
                       rows=rows), open(f"{OUT}/op_point.json", "w"), indent=1)
    print("wrote op_point.json", flush=True)


if __name__ == "__main__":
    main()
