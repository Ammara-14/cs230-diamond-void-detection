"""Score finished input-ablation checkpoints on the original nine conditions.

Three-channel baseline is the four existing mixed seeds, scored on the same
fixed measurements. Detection by radius uses the test discs.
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
from metrics import load, TRAIN, TEST
from inverse_common import CONDITIONS, fixed_measurement, load_unet, score, void_cells

OUT = _p("final_report/session")
R = _p("milestone_voids/results/followup")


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


def main():
    torch.set_num_threads(1)
    d = load(_p("milestone_voids/data/voids.npz"))
    P, V, T, T0 = d["P"], d["V"][TEST], d["T"][TEST], d["T_perfect"]
    discs = void_cells(TEST)
    pm, ps = (P[TRAIN] / 1e6).mean(), (P[TRAIN] / 1e6).std()
    tmean, tstd = d["T"][TRAIN].mean(), d["T"][TRAIN].std()
    tm, ts = d["T_perfect"][TRAIN].mean(), d["T_perfect"][TRAIN].std()
    Pte, T0te = P[TEST], T0[TEST]

    def predict(net, mode, Tm):
        ch = []
        if mode in ("T", "TP"):
            ch.append((Tm - tmean) / tstd)
        if mode == "TP":
            ch.append((Pte / 1e6 - pm) / ps)
        if mode == "resid":
            ch.append(np.arcsinh((Tm - T0te) / 0.5))
        if mode == "three":
            ch = [np.arcsinh((Tm - T0te) / 0.5), (Pte / 1e6 - pm) / ps, (T0te - tm) / ts]
        X = torch.tensor(np.stack(ch, 1)).float()
        net.eval()
        with torch.no_grad():
            return torch.cat([net(X[i:i + 100]) for i in range(0, len(X), 100)]).squeeze(1).numpy() > 0

    models = []
    here = os.getcwd()
    os.chdir(_p("milestone_voids/code"))
    for s in range(4):
        models.append((f"three_seed{s}", "three", load_unet(f"{R}/model_inverse_mixed_seed{s}.pt")))
    os.chdir(here)
    # load_unet returns a closure, not a module. Handle both.
    closures = models
    modules = []
    for mode in ("T", "TP", "resid"):
        for s in (0, 1):
            path = f"{OUT}/model_input_{mode}_seed{s}.pt"
            if not os.path.exists(path):
                continue
            ck = torch.load(path, map_location="cpu")
            net = UNet(ck["cin"]); net.load_state_dict(ck["state"]); net.eval()
            modules.append((f"{mode}_seed{s}", mode, net))

    rows = []
    for nz, f in CONDITIONS:
        Tm = fixed_measurement(T, nz, f, "test")
        for name, mode, fn in closures:
            # closure ignores mode; it builds the three channels itself
            sc = score(fn(Tm, Pte, T0te), V, discs)
            rows.append(dict(model=name, noise_K=nz, pitch_um=50 * f, iou=sc["iou"],
                             detection=sc["detection_rate_all"],
                             by_radius=sc["detection_by_radius_in_healing_lengths"], n_test=300))
        for name, mode, net in modules:
            sc = score(predict(net, mode, Tm), V, discs)
            rows.append(dict(model=name, noise_K=nz, pitch_um=50 * f, iou=sc["iou"],
                             detection=sc["detection_rate_all"],
                             by_radius=sc["detection_by_radius_in_healing_lengths"], n_test=300))
        got = [r for r in rows if r["noise_K"] == nz and r["pitch_um"] == 50 * f]
        print(f"{nz:g} K {50*f:.0f} um " + " ".join(f"{r['model']} {r['iou']:.3f}" for r in got), flush=True)
    json.dump(dict(rows=rows, n_discs=len(discs)), open(f"{OUT}/input_ablation.json", "w"), indent=1)
    print("wrote input_ablation.json", flush=True)


if __name__ == "__main__":
    main()
