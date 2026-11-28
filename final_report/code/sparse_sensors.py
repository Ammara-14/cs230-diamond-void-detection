"""Sparse on-die sensors: can a small learned model beat the chip's own baseline?

Assessment only, on the existing 3.2 mm tile. Assumption, not a measured sensor layout:
point readings of the top-surface temperature on a regular grid, plus Gaussian noise.
Spacing is about a millimetre because that is the spacing named for built-in sensors.
A 3.2 mm tile then holds 1, 4, 9, or 16 sensors (one at the centre, or a 2/3/4 grid).
On a 26 x 33 mm die, tens to a few hundred sensors would be several millimetres apart,
so the single-sensor row is the closer analogue of that claim. Not checked against a
real floorplan, and no lid.

The region is the whole tile. The quantity is the void-induced rise of the tile peak,
max(T) - max(T_perfect). "Degraded" means that rise is at least 5 K.

Classical competitor: sensor reading minus the perfect-bond temperature at the same
point under the assumed power map. A threshold on the largest residual, and a ridge
fit from the residual vector to the peak rise. Both tuned on the validation set.

The learned model is a small MLP on the same residual vector, so it does not get
extra inputs. A second MLP is trained with a random 10% power-scale error, and is
reported separately.

Power errors at test time, applied to both methods:
  scale: the assumed power is the true power times a per-sample factor, std 0.10
  blur: the assumed power is the true map smoothed over 0.5 mm, so hot spots move

    python sparse_sensors.py
"""
import json, time
import numpy as np
from scipy import ndimage
import torch
import torch.nn as nn

import os, sys
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "milestone_voids/code"))
import voidlib as vl
from metrics import load, TRAIN, VAL, TEST

OUT = os.path.join(ROOT, "final_report/results")
DATA = os.path.join(ROOT, "milestone_voids/data/voids.npz")
NOISE = [0.0, 0.1, 0.5]
GRIDS = [1, 2, 3, 4]
DEGRADED_K = 5.0


def perfect_from_power(P, M, dz, kap):
    n = P.shape[-1]
    area = (vl.L / n) ** 2
    out = np.empty_like(P)
    for j in range(len(P)):
        b = np.zeros(len(dz) * n * n)
        b[: n * n] = (P[j] * area).ravel()
        out[j] = vl.surface(M(b), P[j], dz, kap)
    return out


def bilinear(F, xs, ys):
    """F (m, n, n), xs and ys in metres. Periodic."""
    n = F.shape[-1]
    dx = vl.L / n
    fx, fy = xs / dx - 0.5, ys / dx - 0.5
    x0 = np.floor(fx).astype(int) % n
    y0 = np.floor(fy).astype(int) % n
    tx, ty = fx - np.floor(fx), fy - np.floor(fy)
    x1, y1 = (x0 + 1) % n, (y0 + 1) % n
    return ((1 - tx) * (1 - ty) * F[:, x0, y0] + tx * (1 - ty) * F[:, x1, y0]
            + (1 - tx) * ty * F[:, x0, y1] + tx * ty * F[:, x1, y1])


def sensor_sites(n_side):
    s = (np.arange(n_side) + 0.5) / n_side * vl.L
    X, Y = np.meshgrid(s, s, indexing="ij")
    return X.ravel(), Y.ravel()


def ridge_fit(X, y, lam):
    Xb = np.concatenate([X, np.ones((len(X), 1))], 1)
    A = Xb.T @ Xb + lam * np.eye(Xb.shape[1])
    A[-1, -1] -= lam
    coef = np.linalg.solve(A, Xb.T @ y)
    return coef


def ridge_apply(coef, X):
    return X @ coef[:-1] + coef[-1]


def choose_ridge(Xtr, ytr, Xva, yva):
    best = None
    for lam in (0.0, 1e-4, 1e-2, 1e-1, 1.0, 10.0):
        coef = ridge_fit(Xtr, ytr, lam)
        mae = np.abs(ridge_apply(coef, Xva) - yva).mean()
        if best is None or mae < best[0]:
            best = (mae, lam, coef)
    return best


class MLP(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d, 32), nn.GELU(), nn.Linear(32, 32), nn.GELU(), nn.Linear(32, 1))

    def forward(self, x):
        return self.net(x).squeeze(1)


def train_mlp(Xtr, ytr, Xva, yva, seed, epochs=80):
    torch.manual_seed(seed)
    d = Xtr.shape[1]
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
    xt = torch.tensor((Xtr - mu) / sd, dtype=torch.float32)
    yt = torch.tensor(ytr, dtype=torch.float32)
    xv = torch.tensor((Xva - mu) / sd, dtype=torch.float32)
    model = MLP(d)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    lossf = nn.MSELoss()
    best, state = 1e9, None
    n = len(xt)
    for ep in range(epochs):
        perm = torch.randperm(n)
        for i in range(0, n, 64):
            idx = perm[i:i + 64]
            loss = lossf(model(xt[idx]), yt[idx])
            opt.zero_grad(); loss.backward(); opt.step()
        with torch.no_grad():
            mae = (model(xv) - torch.tensor(yva, dtype=torch.float32)).abs().mean().item()
        if mae < best:
            best, state = mae, {k: v.clone() for k, v in model.state_dict().items()}
    model.load_state_dict(state)

    def predict(X):
        with torch.no_grad():
            return model(torch.tensor((X - mu) / sd, dtype=torch.float32)).numpy()
    return predict


def bal_acc(pred_pos, true_pos):
    tp = (pred_pos & true_pos).sum()
    tn = (~pred_pos & ~true_pos).sum()
    p, n = true_pos.sum(), (~true_pos).sum()
    return float(0.5 * (tp / max(p, 1) + tn / max(n, 1)))


def tune_threshold(pred, y, level):
    true = y >= level
    best = ( -1.0, None)
    for thr in np.quantile(pred, np.linspace(0.05, 0.95, 37)):
        score = bal_acc(pred >= thr, true)
        if score > best[0]:
            best = (score, float(thr))
    return best


def metrics(pred, y, thr):
    err = pred - y
    return dict(mae=float(np.abs(err).mean()), median_ae=float(np.median(np.abs(err))),
                bal_acc_5K=bal_acc(pred >= thr, y >= DEGRADED_K), threshold_K=thr)


def main():
    t0 = time.time()
    torch.set_num_threads(1)
    d = load(DATA)
    P, T, T0 = d["P"], d["T"], d["T_perfect"]
    y = T.max((1, 2)) - T0.max((1, 2))
    dz, kap, ib = vl.z_grid()
    M = vl.fft_inverse(vl.N, dz, kap, ib, 1.0 / vl.R_BOND)
    # the operator that built T_perfect, checked on five maps
    chk = perfect_from_power(P[TEST][:5], M, dz, kap)
    print(f"perfect-bond operator vs stored, max abs {np.max(np.abs(chk - T0[TEST][:5])):.3e} K", flush=True)
    rng = np.random.default_rng(2026)
    alpha = np.clip(rng.normal(1.0, 0.10, len(P)), 0.7, 1.3)
    P_blur = ndimage.gaussian_filter(P, (0, 10, 10), mode="wrap")
    print("computing blurred-power baselines", flush=True)
    T_blur = perfect_from_power(P_blur, M, dz, kap)
    print(f"  {time.time()-t0:.0f}s", flush=True)
    power_cases = {
        "exact": T0,
        "scale_std_0.10": T0 * alpha[:, None, None],
        "blur_0.5mm": T_blur,
    }
    rows = []
    base_rate = float((y[TEST] >= DEGRADED_K).mean())
    print(f"test samples with peak rise >= {DEGRADED_K:.0f} K: {base_rate:.0%}, "
          f"median rise {np.median(y[TEST]):.1f} K", flush=True)
    for n_side in GRIDS:
        xs, ys = sensor_sites(n_side)
        pitch_mm = vl.L / n_side * 1e3
        true_s = bilinear(T, xs, ys)
        for nz in NOISE:
            # one noise draw per split, shared by every power case and both models
            noisy = true_s + (rng.normal(0, nz, true_s.shape) if nz else 0)
            for pname, Tbase in power_cases.items():
                resid = noisy - bilinear(Tbase, xs, ys)
                Xtr, Xva, Xte = resid[TRAIN], resid[VAL], resid[TEST]
                max_tr, max_va, max_te = Xtr.max(1), Xva.max(1), Xte.max(1)
                mae_max, lam_max, coef_max = choose_ridge(max_tr[:, None], y[TRAIN], max_va[:, None], y[VAL])
                pred_max = ridge_apply(coef_max, max_te[:, None])
                mae_r, lam, coef = choose_ridge(Xtr, y[TRAIN], Xva, y[VAL])
                pred_ridge = ridge_apply(coef, Xte)
                thr_max = tune_threshold(ridge_apply(coef_max, max_va[:, None]), y[VAL], DEGRADED_K)[1]
                thr_ridge = tune_threshold(ridge_apply(coef, Xva), y[VAL], DEGRADED_K)[1]
                predict = train_mlp(Xtr, y[TRAIN], Xva, y[VAL], seed=n_side * 10 + int(nz * 10))
                pred_mlp = predict(Xte)
                thr_mlp = tune_threshold(predict(Xva), y[VAL], DEGRADED_K)[1]
                rec = dict(n_sensors=int(n_side ** 2), spacing_mm=pitch_mm, noise_K=nz, power=pname,
                           base_rate_ge_5K=base_rate,
                           max_residual=metrics(pred_max, y[TEST], thr_max),
                           ridge=metrics(pred_ridge, y[TEST], thr_ridge),
                           mlp=metrics(pred_mlp, y[TEST], thr_mlp))
                rows.append(rec)
                print(f"{n_side**2:2d} sensors  noise {nz:g}  {pname:16s}  "
                      f"max {rec['max_residual']['mae']:.2f}  ridge {rec['ridge']['mae']:.2f}  "
                      f"mlp {rec['mlp']['mae']:.2f} K   bal5 {rec['max_residual']['bal_acc_5K']:.2f} "
                      f"{rec['ridge']['bal_acc_5K']:.2f} {rec['mlp']['bal_acc_5K']:.2f}", flush=True)
            json.dump(dict(degraded_definition_K=DEGRADED_K, rows=rows), open(OUT + "/sparse_sensors.json", "w"), indent=1)
    # one augmented MLP: 3x3 sensors, 0.1 K noise, trained with scale noise, tested on the scale error
    print("augmented MLP, 9 sensors, 0.1 K, tested under the scale error", flush=True)
    xs, ys = sensor_sites(3)
    true_s = bilinear(T, xs, ys)
    noisy = true_s + rng.normal(0, 0.1, true_s.shape)
    # training residuals use a fresh scale per sample
    a_tr = np.clip(np.random.default_rng(7).normal(1.0, 0.10, TRAIN.stop - TRAIN.start), 0.7, 1.3)
    Xtr = noisy[TRAIN] - bilinear(T0[TRAIN] * a_tr[:, None, None], xs, ys)
    Xva = noisy[VAL] - bilinear(power_cases["scale_std_0.10"][VAL], xs, ys)
    Xte = noisy[TEST] - bilinear(power_cases["scale_std_0.10"][TEST], xs, ys)
    predict = train_mlp(Xtr, y[TRAIN], Xva, y[VAL], seed=99, epochs=80)
    thr = tune_threshold(predict(Xva), y[VAL], DEGRADED_K)[1]
    aug = metrics(predict(Xte), y[TEST], thr)
    print(f"  augmented mlp mae {aug['mae']:.2f} K  bal5 {aug['bal_acc_5K']:.2f}", flush=True)
    json.dump(dict(degraded_definition_K=DEGRADED_K, augmented_9sensor_0p1K_scale=aug, rows=rows),
              open(OUT + "/sparse_sensors.json", "w"), indent=1)
    print(f"done {time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
