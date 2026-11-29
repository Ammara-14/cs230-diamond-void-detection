"""Score the impact-weighted nets against the four unweighted mixed seeds.

IoU on the original nine conditions, and IoU plus the 208 peak-moving discs
at 0.5 K for 200, 320, and 400 um. The weighted nets never saw 320 or 400 um.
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
sys.path.insert(0, _p("final_report/code"))
from score_inputs import UNet
from metrics import load, TRAIN, TEST
from inverse_common import CONDITIONS, fixed_measurement, load_unet, score, void_cells
from wafer_screen import downsample, upsample

OUT = _p("final_report/session")
R = _p("milestone_voids/results/followup")


def meas_ncam(T, nz, n_cam):
    if n_cam == 16:
        return fixed_measurement(T, nz, 4, "test")
    rng = np.random.default_rng([2026, int(round(nz * 1000)), n_cam, 2])
    c = downsample(T, n_cam)
    if nz > 0:
        c = c + rng.normal(0.0, nz, c.shape)
    return upsample(c, T.shape[-1])


def main():
    torch.set_num_threads(1)
    d = load(_p("milestone_voids/data/voids.npz"))
    P, V, T, T0 = d["P"][TEST], d["V"][TEST], d["T"][TEST], d["T_perfect"][TEST]
    discs = void_cells(TEST)
    impact = np.load(_p("final_report/results/void_impact.npz"))
    hot = impact["mar_peak"] >= 2
    pm, ps = (d["P"][TRAIN] / 1e6).mean(), (d["P"][TRAIN] / 1e6).std()
    tm, ts = d["T_perfect"][TRAIN].mean(), d["T_perfect"][TRAIN].std()

    def predict(net, Tm):
        X = torch.tensor(np.stack([
            np.arcsinh((Tm - T0) / 0.5), (P / 1e6 - pm) / ps, (T0 - tm) / ts], 1)).float()
        net.eval()
        with torch.no_grad():
            return torch.cat([net(X[i:i + 100]) for i in range(0, len(X), 100)]).squeeze(1).numpy() > 0

    models = []
    for s in (0, 1):
        path = f"{OUT}/model_weighted_a0.1_seed{s}_s1425.pt"
        ck = torch.load(path, map_location="cpu")
        net = UNet(3); net.load_state_dict(ck["state"]); net.eval()
        models.append((f"weighted{s}", lambda Tm, net=net: predict(net, Tm)))
    here = os.getcwd()
    os.chdir(_p("milestone_voids/code"))
    for s in range(4):
        fn = load_unet(f"{R}/model_inverse_mixed_seed{s}.pt")
        models.append((f"unweighted{s}", lambda Tm, fn=fn: fn(Tm, P, T0)))
    os.chdir(here)

    def found(mask):
        return np.array([mask[j][m].mean() >= 0.5 for j, _, m in discs])

    rows = []
    for nz, f in CONDITIONS:
        Tm = fixed_measurement(T, nz, f, "test")
        for name, fn in models:
            sc = score(fn(Tm), V, discs)
            rows.append(dict(model=name, noise_K=nz, pitch_um=50 * f, iou=sc["iou"], n_test=300))
        print(f"nine {nz:g} {50*f:.0f} " + " ".join(
            f"{r['model']} {r['iou']:.3f}" for r in rows if r["noise_K"] == nz and r["pitch_um"] == 50 * f), flush=True)
    pitches = [("200um", 16), ("320um", 10), ("400um", 8)]
    hot_rows = []
    for label, ncam in pitches:
        Tm = meas_ncam(T, 0.5, ncam)
        for name, fn in models:
            pred = fn(Tm)
            sc = score(pred, V, discs)
            n_hot = int((found(pred) & hot).sum())
            hot_rows.append(dict(model=name, pitch=label, noise_K=0.5, iou=sc["iou"],
                                 hot=n_hot, n_hot=int(hot.sum()), n_test=300))
            print(f"{label} {name} iou {sc['iou']:.3f} hot {n_hot}", flush=True)
    json.dump(dict(nine=rows, hot=hot_rows, alpha=0.1, clip_K=10),
              open(f"{OUT}/weighted_scores.json", "w"), indent=1)


if __name__ == "__main__":
    main()
