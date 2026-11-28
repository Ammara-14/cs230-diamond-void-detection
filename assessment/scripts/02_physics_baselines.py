"""No-learning baselines for the nonlinear (k(T)) silicon stack, scored with the same metrics
as train_nl.py on the same 400 held-out maps.

The draft compares the networks only against the linear Fourier solution with constant
k_Si = 120 W/mK ("linear model misses the peak by 23.2 K"). Here we check how much of that gap
cheap physics closes without any training data:

  lin120        : the draft's baseline (constant k = 120 W/mK)
  lin_kref      : same linear solver, k_Si evaluated per map at a 1D estimate of the mean Si temperature
  kirchhoff_1   : one-shot Kirchhoff transform applied pointwise to lin_kref (closed form, no iteration)
  kirchhoff_it  : Kirchhoff transform + FFT fixed-point on the Si/TIM interface. Solves the same
                  nonlinear PDE as the finite-volume solver (continuous in z), a few 2D FFTs per iteration.
  poly3_200     : pointwise cubic T_nl ~ poly(T_lin) fitted on the first 200 training maps (trivial "learning")

Run from assessment/rerun_original:  PYTHONPATH=. python ../scripts/02_physics_baselines.py
"""
import json, time
import numpy as np
from thermal import STACKS, transfer, N

L = 12.8e-3; dx = L / N
T_COOL = 318.15
K0, T0, NEXP = 148.0, 300.0, 1.3            # k(T) = K0 (T/T0)^-NEXP, as in fv.py


def k_si(T):
    return K0 * (T / T0) ** (-NEXP)


def kirchhoff(T, Tref):
    """theta = int_Tref^T k(s)/k(Tref) ds  (so theta ~ T - Tref near Tref)."""
    m = NEXP - 1.0
    return Tref / m * (1.0 - (T / Tref) ** (-m))


def kirchhoff_inv(theta, Tref):
    m = NEXP - 1.0
    return Tref * (1.0 - m * theta / Tref) ** (-1.0 / m)


d = np.load("data_coarse.npz")
P = d["P"].astype(np.float64); Tlin120 = d["Si"].astype(np.float64)
Tnl = np.concatenate([np.load("fv_si_0_1200.npz")["T"], np.load("fv_si_1200_2400.npz")["T"]]).astype(np.float64)
te = slice(2000, 2400); true = Tnl[te]

k1 = 2 * np.pi * np.fft.fftfreq(N, dx)
KX, KY = np.meshgrid(k1, k1, indexing="ij")
K_cont = np.sqrt(KX**2 + KY**2)
K_disc = np.sqrt((2 - 2 * np.cos(KX * dx)) + (2 - 2 * np.cos(KY * dx))) / dx     # 5-point lateral stencil of fv.py

si = STACKS["Si"]
d_si = si["layers"][0][2]
below = dict(layers=si["layers"][1:], h=si["h"])                 # TIM + lid + cold plate
R_below_1d = float(transfer(below, np.array([0.0]))[0])           # m^2K/W


def linear_with_k(Pm, kref, K):
    st = dict(layers=[("slab", kref, d_si)] + si["layers"][1:], h=si["h"])
    return np.real(np.fft.ifft2(transfer(st, K) * np.fft.fft2(Pm)))


def tref_of(Pm):
    """Per-map reference temperature: exact mean temperature of the Si bottom face (1D energy balance)."""
    return T_COOL + Pm.mean() * R_below_1d


def kirchhoff_iterated(Pm, K, iters=50, tol=1e-6):
    """Solve the k(T) problem on the continuous-in-z stack. Unknown: flux q_b leaving the Si bottom.
    In Si, theta is harmonic with conductivity kref; below Si everything is linear. The only
    nonlinearity is the pointwise relation theta_b = Kirchhoff(T_b) on the Si bottom plane."""
    Tref = tref_of(Pm); kref = k_si(Tref)
    Kc = np.where(K == 0, 1e-3, K)
    Zb = transfer(below, K)                                       # bottom-plane rise above coolant per unit flux
    ch, sh = np.cosh(Kc * d_si), np.sinh(Kc * d_si)
    Ph = np.fft.fft2(Pm)
    g = np.zeros_like(Pm)                                         # g = Kirchhoff(T_b) - (T_b - Tref), lagged
    for it in range(iters):
        C = np.fft.fft2(T_COOL - Tref + g)                        # theta_b = T_b' + (T_COOL - Tref) + g
        qb = (Ph - kref * Kc * sh * C) / (ch + kref * Kc * sh * Zb)
        Tb = T_COOL + np.real(np.fft.ifft2(Zb * qb))
        g_new = kirchhoff(Tb, Tref) - (Tb - Tref)
        chg = np.abs(g_new - g).max(); g = g_new
        if chg < tol:
            break
    th_b = np.fft.fft2(Tb - Tref + g)
    th_t = np.real(np.fft.ifft2(ch * th_b + sh / (kref * Kc) * qb))
    return kirchhoff_inv(th_t, Tref) - T_COOL, it + 1


def metrics(p, true=true):
    pk = p.max((1, 2)) - true.max((1, 2))
    fl = true - true.mean((1, 2), keepdims=True)
    return dict(peak_mae_K=float(np.abs(pk).mean()), peak_bias_K=float(pk.mean()),
                peak_p90_K=float(np.percentile(np.abs(pk), 90)), peak_max_abs_K=float(np.abs(pk).max()),
                relL2_fluct=float(np.median(np.linalg.norm((p - true).reshape(len(p), -1), axis=1) /
                                            np.linalg.norm(fl.reshape(len(p), -1), axis=1))),
                field_max_abs_err_K=float(np.abs(p - true).max()))


res = {"lin120": metrics(Tlin120[te])}
Pte = P[te]

for label, K in [("cont", K_cont), ("disc", K_disc)]:
    lin_kref = np.stack([linear_with_k(p, k_si(tref_of(p)), K) for p in Pte])
    res[f"lin_kref_{label}"] = metrics(lin_kref)
    k1shot = np.stack([kirchhoff_inv(T_COOL + t - tref_of(p), tref_of(p)) - T_COOL for p, t in zip(Pte, lin_kref)])
    res[f"kirchhoff_1shot_{label}"] = metrics(k1shot)
    t0 = time.perf_counter(); its = []
    kit = []
    for p in Pte:
        T, n = kirchhoff_iterated(p, K); kit.append(T); its.append(n)
    kit = np.stack(kit)
    res[f"kirchhoff_iter_{label}"] = dict(metrics(kit), sec_per_map=(time.perf_counter() - t0) / len(Pte),
                                         mean_iterations=float(np.mean(its)), max_iterations=int(np.max(its)))
    np.save(f"../results/pred_kirchhoff_iter_{label}.npy", kit.astype(np.float32))

# trivial pointwise fit on 200 training maps
coef = np.polyfit(Tlin120[:200].ravel(), Tnl[:200].ravel(), 3)
res["poly3_pointwise_200"] = metrics(np.polyval(coef, Tlin120[te]))

# the whole 2400-map dataset regenerated semi-analytically: time + agreement with the supplied FV data
t0 = time.perf_counter()
full = np.stack([kirchhoff_iterated(p, K_disc)[0] for p in P])
res["kirchhoff_iter_disc_all2400"] = dict(metrics(full, Tnl), total_seconds=time.perf_counter() - t0)

json.dump(res, open("../results/02_physics_baselines.json", "w"), indent=1)
for k, v in res.items():
    print(f"{k:28s}", {a: (round(b, 4) if isinstance(b, float) else b) for a, b in v.items()})
