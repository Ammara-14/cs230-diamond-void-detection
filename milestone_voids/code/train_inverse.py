"""Inverse check, learned model: U-Net maps (degraded surface-temperature map, power map) -> void mask.

    python train_inverse.py mixed <seed>             # one network for all nine measurement conditions
    python train_inverse.py <noise_K> <factor> <seed> # one network for a single condition
    python train_inverse.py varres <seed>            # as mixed, trained on void resistances of 100-3162 x bond

Same U-Net, optimizer, step budget and data split as train_void.py. Inputs: measured minus perfect-bond
temperature (asinh-scaled), power map, perfect-bond temperature. Output: void probability per cell,
trained with binary cross-entropy on the void fraction. Noise is redrawn every epoch; validation and
test use the same fixed degraded maps as inverse_classical.py. Checkpoint chosen on validation IoU.
"""
import sys, json, time, copy
import numpy as np
import torch
import torch.nn as nn
from metrics import load, TRAIN, VAL, TEST
from inverse_common import CONDITIONS, measure, fixed_measurement, void_cells, score

if sys.argv[1] in ("mixed", "varres"):
    conds, seed, tag = CONDITIONS, int(sys.argv[2]), f"{sys.argv[1]}_seed{sys.argv[2]}"
else:
    conds, seed = [(float(sys.argv[1]), int(sys.argv[2]))], int(sys.argv[3])
    tag = f"noise{conds[0][0]:g}_x{conds[0][1]}_seed{seed}"
steps = int(__import__("os").environ.get("STEPS", 1425))
torch.manual_seed(seed); torch.set_num_threads(1)
rng = np.random.default_rng([seed, 77])

d = load()
P, V, T, T0 = d["P"] / 1e6, d["V"], d["T"], d["T_perfect"]
if sys.argv[1] == "varres":                      # train and validate on a range of void resistances
    T = T.copy(); T[:VAL.stop] = np.load("../data/voids_varres.npz")["T"]
ntr = TRAIN.stop
pm, ps, tm, ts = P[TRAIN].mean(), P[TRAIN].std(), T0[TRAIN].mean(), T0[TRAIN].std()
feats = lambda Tm, sl: torch.tensor(np.stack([np.arcsinh((Tm - T0[sl]) / 0.5), (P[sl] - pm) / ps, (T0[sl] - tm) / ts], 1)).float()
Y = torch.tensor(V[TRAIN]).unsqueeze(1).float()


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


def train_inputs():
    """Fresh degraded training maps: each sample gets one of the run's conditions at random."""
    Tm = np.empty_like(T[TRAIN]); which = rng.integers(0, len(conds), ntr)
    for k, (nz, f) in enumerate(conds):
        sel = which == k
        if sel.any():
            Tm[sel] = measure(T[TRAIN][sel], nz, f, rng)
    return feats(Tm, TRAIN)


def predict(net, sl, split, nz, f):
    X = feats(fixed_measurement(T[sl], nz, f, split), sl)
    net.eval()
    with torch.no_grad():
        out = torch.cat([net(X[i:i + 100]) for i in range(0, len(X), 100)]).squeeze(1).numpy()
    net.train()
    return out > 0.0                                                    # probability > 0.5


def val_iou(net):
    sel = conds if len(conds) == 1 else [(0.0, 1), (0.1, 2), (0.5, 4)]
    true = V[VAL] > 0.5; v = []
    for nz, f in sel:
        p = predict(net, VAL, "val", nz, f); v.append((p & true).sum() / (p | true).sum())
    return float(np.mean(v))


net = UNet(3)
steps_per_epoch = -(-ntr // 32); epochs = round(steps / steps_per_epoch)
opt = torch.optim.Adam(net.parameters(), lr=2e-3)
sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
lossf = nn.BCEWithLogitsLoss()
history, best, t0, step = [], (-1.0, None, None), time.time(), 0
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
        print(f"[{tag}] epoch {ep + 1}/{epochs} train bce {run / steps_per_epoch:.4f} val IoU {v:.4f} ({time.time() - t0:.0f}s)", flush=True)
train_secs = time.time() - t0

net.load_state_dict(best[2])
torch.save(dict(state=best[2], tag=tag), f"../results/followup/model_inverse_{tag}.pt")
discs = void_cells(TEST)
test = {f"noise{nz:g}_x{f}": score(predict(net, TEST, "test", nz, f), V[TEST], discs) for nz, f in conds}
res = dict(tag=tag, conditions=conds, seed=seed, steps=step, best_epoch=best[1], best_val_iou=best[0], train_secs=train_secs,
           params=sum(p.numel() for p in net.parameters()), test=test, history=history)
json.dump(res, open(f"../results/followup/inverse_unet_{tag}.json", "w"), indent=1)
for k, r in test.items():
    print(f"test {k:14s} IoU {r['iou']:.3f} detection {r['detection_rate_all']:.3f} false-alarm share {r['false_alarm_pixel_share_in_void_free_samples']:.4f}")
