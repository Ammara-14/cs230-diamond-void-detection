"""Impact-weighted BCE. Same data and three channels as the mixed-condition nets.

Per-pixel weight 1 + alpha * clip(T - T0, 0, 10 K). T and T0 are the clean
fields. Alpha and seed and step count from argv. The 10 K clip is an assumption.
Checkpoint is unweighted mean val IoU on the usual three conditions, so alpha
is chosen on the same metric as the other nets.
"""

def _p(rel):
    import os
    root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
    return os.path.join(root, rel)

import copy, json, sys, time
import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, _p("milestone_voids/code"))
from metrics import load, TRAIN, VAL
from inverse_common import CONDITIONS, fixed_measurement, measure

OUT = _p("final_report/session")
ALPHA, SEED, STEPS = float(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])
CLIP_K = 10.0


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
    torch.manual_seed(SEED); torch.set_num_threads(1)
    rng = np.random.default_rng([SEED, 77, int(ALPHA * 1000)])
    d = load(_p("milestone_voids/data/voids.npz"))
    P, V, T, T0 = d["P"] / 1e6, d["V"], d["T"], d["T_perfect"]
    ntr = TRAIN.stop
    pm, ps = P[TRAIN].mean(), P[TRAIN].std()
    tm, ts = T0[TRAIN].mean(), T0[TRAIN].std()
    rise = np.clip(T[TRAIN] - T0[TRAIN], 0.0, CLIP_K)
    W = torch.tensor(1.0 + ALPHA * rise).unsqueeze(1).float()

    def feats(Tm, sl):
        return torch.tensor(np.stack([
            np.arcsinh((Tm - T0[sl]) / 0.5), (P[sl] - pm) / ps, (T0[sl] - tm) / ts], 1)).float()

    Y = torch.tensor(V[TRAIN]).unsqueeze(1).float()

    def train_inputs():
        Tm = np.empty_like(T[TRAIN]); which = rng.integers(0, len(CONDITIONS), ntr)
        for k, (nz, f) in enumerate(CONDITIONS):
            sel = which == k
            if sel.any():
                Tm[sel] = measure(T[TRAIN][sel], nz, f, rng)
        return feats(Tm, TRAIN)

    def val_iou(net):
        true = V[VAL] > 0.5
        vals = []
        for nz, f in ((0.0, 1), (0.1, 2), (0.5, 4)):
            X = feats(fixed_measurement(T[VAL], nz, f, "val"), VAL)
            net.eval()
            with torch.no_grad():
                pred = torch.cat([net(X[i:i + 100]) for i in range(0, len(X), 100)]).squeeze(1).numpy() > 0
            net.train()
            vals.append((pred & true).sum() / (pred | true).sum())
        return float(np.mean(vals))

    net = UNet(3)
    steps_per_epoch = -(-ntr // 32)
    epochs = max(1, round(STEPS / steps_per_epoch))
    opt = torch.optim.Adam(net.parameters(), lr=2e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    lossf = nn.BCEWithLogitsLoss(reduction="none")
    history, best, t0, step = [], (-1.0, None, None), time.time(), 0
    print(f"alpha {ALPHA:g} seed {SEED} steps {STEPS} epochs {epochs}", flush=True)
    for ep in range(epochs):
        X = train_inputs(); perm = torch.randperm(ntr); run = 0.0
        for i in range(0, ntr, 32):
            idx = perm[i:i + 32]
            loss = (lossf(net(X[idx]), Y[idx]) * W[idx]).mean()
            opt.zero_grad(); loss.backward(); opt.step(); step += 1; run += loss.item()
        sched.step()
        if ep % 2 == 1 or ep == epochs - 1:
            v = val_iou(net)
            history.append(dict(epoch=ep + 1, step=step, train_bce=run / steps_per_epoch, val_iou=v, secs=time.time() - t0))
            if v > best[0]:
                best = (v, ep + 1, copy.deepcopy(net.state_dict()))
            print(f"[alpha {ALPHA:g} seed {SEED}] epoch {ep + 1}/{epochs} bce {run / steps_per_epoch:.4f} val IoU {v:.4f} ({time.time()-t0:.0f}s)", flush=True)
    tag = f"weighted_a{ALPHA:g}_seed{SEED}_s{STEPS}"
    torch.save(dict(state=best[2], alpha=ALPHA, seed=SEED, steps=step, clip_K=CLIP_K), f"{OUT}/model_{tag}.pt")
    json.dump(dict(alpha=ALPHA, seed=SEED, steps=step, epochs=epochs, best_epoch=best[1], best_val_iou=best[0],
                   clip_K=CLIP_K, train_secs=time.time() - t0, history=history),
              open(f"{OUT}/train_{tag}.json", "w"), indent=1)
    print(f"saved {tag} epoch {best[1]} val IoU {best[0]:.4f}", flush=True)


if __name__ == "__main__":
    main()
