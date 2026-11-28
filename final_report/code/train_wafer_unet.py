"""One inverse U-Net, seed 0, with wafer pitches added to the nine training conditions.

Same network, loss, step budget, optimizer, and checkpoint rule as train_inverse.py mixed.
The nine original conditions stay (noise 0 / 0.1 / 0.5 K at 50, 100, 200 um). Added at the
same three noise levels: 12, 10, and 8 camera pixels on the 3.2 mm tile (266.7, 320, 400 um).
Those three use the area-weighted camera of wafer_screen.py. The original nine use measure().

Checkpoint selection is unchanged: mean validation IoU on (0 K, 50 um), (0.1 K, 100 um),
(0.5 K, 200 um). One seed. Does not write into milestone_voids/.

    python train_wafer_unet.py
"""
import copy, json, os, sys, time
import numpy as np
import torch
import torch.nn as nn

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "milestone_voids/code"))
sys.path.insert(0, os.path.join(ROOT, "final_report/code"))
from metrics import load, TRAIN, VAL
from inverse_common import CONDITIONS, measure, fixed_measurement
from wafer_screen import downsample, upsample

OUT = os.path.join(ROOT, "final_report/results")
SEED = 0
STEPS = 1425
# (noise K, "factor" or "ncam", value). ncam 12/10/8 are the added pitches.
EXTRA = [(nz, "ncam", nc) for nc in (12, 10, 8) for nz in (0.0, 0.1, 0.5)]
CONDS = [(nz, "factor", f) for nz, f in CONDITIONS] + EXTRA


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


def degrade(T, noise, kind, value, rng):
    if kind == "factor":
        return measure(T, noise, value, rng)
    c = downsample(T, value)
    if noise > 0:
        c = c + rng.normal(0.0, noise, c.shape)
    return c if value == T.shape[-1] else upsample(c, T.shape[-1])


def main():
    torch.manual_seed(SEED); torch.set_num_threads(1)
    rng = np.random.default_rng([SEED, 77])
    d = load(os.path.join(ROOT, "milestone_voids/data/voids.npz"))
    P, V, T, T0 = d["P"] / 1e6, d["V"], d["T"], d["T_perfect"]
    ntr = TRAIN.stop
    pm, ps = P[TRAIN].mean(), P[TRAIN].std()
    tm, ts = T0[TRAIN].mean(), T0[TRAIN].std()

    def feats(Tm, sl):
        return torch.tensor(np.stack([
            np.arcsinh((Tm - T0[sl]) / 0.5), (P[sl] - pm) / ps, (T0[sl] - tm) / ts], 1)).float()

    Y = torch.tensor(V[TRAIN]).unsqueeze(1).float()

    def train_inputs():
        Tm = np.empty_like(T[TRAIN]); which = rng.integers(0, len(CONDS), ntr)
        for k, (nz, kind, value) in enumerate(CONDS):
            sel = which == k
            if sel.any():
                Tm[sel] = degrade(T[TRAIN][sel], nz, kind, value, rng)
        return feats(Tm, TRAIN)

    def predict(net, sl, split, nz, factor):
        X = feats(fixed_measurement(T[sl], nz, factor, split), sl)
        net.eval()
        with torch.no_grad():
            out = torch.cat([net(X[i:i + 100]) for i in range(0, len(X), 100)]).squeeze(1).numpy()
        net.train()
        return out > 0.0

    def val_iou(net):
        true = V[VAL] > 0.5
        vals = []
        for nz, f in ((0.0, 1), (0.1, 2), (0.5, 4)):
            p = predict(net, VAL, "val", nz, f)
            vals.append((p & true).sum() / (p | true).sum())
        return float(np.mean(vals))

    net = UNet(3)
    steps_per_epoch = -(-ntr // 32)
    epochs = round(STEPS / steps_per_epoch)
    opt = torch.optim.Adam(net.parameters(), lr=2e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    lossf = nn.BCEWithLogitsLoss()
    history, best, t0, step = [], (-1.0, None, None), time.time(), 0
    print(f"conditions {len(CONDS)}  epochs {epochs}  steps/epoch {steps_per_epoch}  params {sum(p.numel() for p in net.parameters())}", flush=True)
    for ep in range(epochs):
        X = train_inputs(); perm = torch.randperm(ntr); run = 0.0
        for i in range(0, ntr, 32):
            idx = perm[i:i + 32]
            loss = lossf(net(X[idx]), Y[idx])
            opt.zero_grad(); loss.backward(); opt.step(); step += 1; run += loss.item()
        sched.step()
        if ep % 2 == 1 or ep == epochs - 1:
            v = val_iou(net)
            history.append(dict(epoch=ep + 1, step=step, train_bce=run / steps_per_epoch, val_iou=v, secs=time.time() - t0))
            if v > best[0]:
                best = (v, ep + 1, copy.deepcopy(net.state_dict()))
            print(f"[wafer seed {SEED}] epoch {ep + 1}/{epochs} train bce {run / steps_per_epoch:.4f} "
                  f"val IoU {v:.4f} ({time.time() - t0:.0f}s)", flush=True)
    train_secs = time.time() - t0
    net.load_state_dict(best[2])
    torch.save(dict(state=best[2], tag="wafer_seed0", seed=SEED, conditions=[list(c) for c in CONDS],
                    target_note="BCE-with-logits on void fraction; checkpoint on the original three val conditions"),
               OUT + "/model_inverse_wafer_seed0.pt")
    res = dict(seed=SEED, steps=step, epochs=epochs, best_epoch=best[1], best_val_iou=best[0], train_secs=train_secs,
               params=sum(p.numel() for p in net.parameters()),
               conditions=[dict(noise_K=nz, kind=kind, value=value) for nz, kind, value in CONDS],
               checkpoint="mean val IoU on (0 K, factor 1), (0.1 K, factor 2), (0.5 K, factor 4)",
               history=history)
    json.dump(res, open(OUT + "/train_wafer_unet_seed0.json", "w"), indent=1)
    print(f"saved best epoch {best[1]} val IoU {best[0]:.4f} in {train_secs:.0f}s", flush=True)


if __name__ == "__main__":
    main()
