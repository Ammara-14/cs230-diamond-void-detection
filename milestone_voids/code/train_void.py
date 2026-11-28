"""U-Net surrogates for the bond-void dataset (same network and optimizer as the original train_nl.py).

    python train_void.py <mode> <n_train> <seed> [steps]

mode = plain    : inputs (power map, void map)                      -> temperature map
mode = residual : inputs (power map, void map, perfect-bond FFT solution) -> correction (T - T_perfect)

Split: samples 0-1799 train (first n_train used), 1800-2099 validation, 2100-2399 test.
Validation is evaluated during training and selects the checkpoint; the test set is evaluated once.
The total number of optimizer steps is fixed so runs with fewer maps get the same training budget.
"""
import sys, json, time, copy
import numpy as np
import torch
import torch.nn as nn
from metrics import load, metrics, TRAIN, VAL, TEST

mode, ntr, seed = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
steps = int(sys.argv[4]) if len(sys.argv) > 4 else 1425
tag = f"{mode}_{ntr}_seed{seed}"
torch.manual_seed(seed); torch.set_num_threads(1)

d = load()
P, V, T, T0 = d["P"] / 1e6, d["V"], d["T"], d["T_perfect"]
tr = slice(0, ntr)
std = lambda a: (a - a[tr].mean()) / a[tr].std()
if mode == "plain":
    X = torch.tensor(np.stack([std(P), V], 1)).float()
    target, base = T, np.zeros_like(T)
else:
    X = torch.tensor(np.stack([std(P), V, std(T0)], 1)).float()
    target, base = T - T0, T0
tm, ts = target[tr].mean(), target[tr].std()
Y = torch.tensor((target - tm) / ts).unsqueeze(1).float()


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


def predict(net, sl):
    net.eval()
    with torch.no_grad():
        out = torch.cat([net(X[sl][i:i + 100]) for i in range(0, sl.stop - sl.start, 100)]).squeeze(1).numpy() * ts + tm
    net.train()
    return out + base[sl]


net = UNet(X.shape[1])
steps_per_epoch = -(-ntr // 32)
epochs = max(1, round(steps / steps_per_epoch))
opt = torch.optim.Adam(net.parameters(), lr=2e-3)
sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
eval_every = max(1, round(57 / steps_per_epoch))                    # about every 57 steps
history, best, t0, step = [], (np.inf, None, None), time.time(), 0
for ep in range(epochs):
    perm = torch.randperm(ntr); run = 0.0
    for i in range(0, ntr, 32):
        idx = perm[i:i + 32]
        loss = ((net(X[idx]) - Y[idx]) ** 2).mean()
        opt.zero_grad(); loss.backward(); opt.step(); step += 1; run += loss.item()
    sched.step()
    if ep % eval_every == eval_every - 1 or ep == epochs - 1:
        pv = predict(net, VAL)
        val_mse = float(((pv - T[VAL]) ** 2).mean())
        val_peak = float(np.abs(pv.max((1, 2)) - T[VAL].max((1, 2))).mean())
        history.append(dict(epoch=ep + 1, step=step, train_mse_std=run / steps_per_epoch, val_mse_K2=val_mse,
                            val_peak_mae_K=val_peak, secs=time.time() - t0))
        if val_mse < best[0]:
            best = (val_mse, ep + 1, copy.deepcopy(net.state_dict()))
        print(f"[{tag}] epoch {ep + 1}/{epochs} step {step} train {run / steps_per_epoch:.3e} val mse {val_mse:.4f} K^2 "
              f"val peak MAE {val_peak:.3f} K ({time.time() - t0:.0f}s)", flush=True)
train_secs = time.time() - t0

net.load_state_dict(best[2])
torch.save(dict(state=best[2], mode=mode, n_train=ntr, seed=seed, target_mean=tm, target_std=ts), f"../results/model_{tag}.pt")
pv, pt = predict(net, VAL), predict(net, TEST)
np.save(f"../results/pred_test_{tag}.npy", pt.astype(np.float32))
t1 = time.time(); predict(net, TEST); infer_ms = (time.time() - t1) / 300 * 1e3
res = dict(mode=mode, n_train=ntr, seed=seed, steps=step, epochs=epochs, best_epoch=best[1], train_secs=train_secs,
           infer_ms_per_map_cpu_1thread=infer_ms, params=sum(p.numel() for p in net.parameters()),
           val=metrics(pv, T[VAL], T0[VAL]), test=metrics(pt, T[TEST], T0[TEST]), history=history)
json.dump(res, open(f"../results/train_{tag}.json", "w"), indent=1)
print(json.dumps({k: res[k] for k in ("mode", "n_train", "seed", "best_epoch", "train_secs", "infer_ms_per_map_cpu_1thread")}))
print("test:", json.dumps({k: v for k, v in res["test"].items() if not isinstance(v, dict)}))
