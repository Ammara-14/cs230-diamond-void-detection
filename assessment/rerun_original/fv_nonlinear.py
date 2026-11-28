"""Nonlinear / non-uniform cases the Fourier solver cannot do, solved with hypre via hypredrive.
Compares against the linear Fourier baseline (constant k = 120 W/mK, uniform cooling)."""
import json, time
import numpy as np
from thermal import STACKS, N
from fv import solve, jet_array_h

L = 12.8e-3; dx = L / N
d = np.load("data_coarse.npz")
P_all = d["P"][2000:2020].astype(np.float64)                 # 20 test power maps
h_jet = jet_array_h(N, dx, STACKS["SCD"]["h"])
print(f"jet map: mean {h_jet.mean():.0f}, min {h_jet.min():.0f}, max {h_jet.max():.0f} W/m2K")

cases = {
    "Si, k(T)":            dict(stack="Si",  nz=[8, 8], k_of_T=True,  h=None),
    "SCD, k(T)":           dict(stack="SCD", nz=[2, 8], k_of_T=True,  h=None),
    "SCD, k(T) + jets":    dict(stack="SCD", nz=[2, 8], k_of_T=True,  h=h_jet),
}
out = {}
for label, c in cases.items():
    dpeak, dmean, times, solves, its, lin_err = [], [], [], [], [], []
    for i, P in enumerate(P_all):
        T_fft = d[c["stack"]][2000 + i].astype(np.float64)   # linear Fourier baseline
        T_lin, _ = solve(P, STACKS[c["stack"]], dx, c["nz"], grade=1.5, backend="hypre")
        T, s = solve(P, STACKS[c["stack"]], dx, c["nz"], grade=1.5, h=c["h"], k_of_T=c["k_of_T"], backend="hypre")
        dpeak.append(T.max() - T_lin.max()); dmean.append(T.mean() - T_lin.mean())
        lin_err.append(T_lin.max() - T_fft.max())
        times.append(s["time"]); solves.append(s["solves"]); its += s["iterations"]
    out[label] = dict(peak_shift_mean=float(np.mean(dpeak)), peak_shift_max=float(np.max(dpeak)),
                      mean_shift=float(np.mean(dmean)), fv_vs_fft_peak=float(np.mean(np.abs(lin_err))),
                      time_per_sample=float(np.mean(times)), picard=float(np.mean(solves)),
                      amg_its=(int(min(its)), int(max(its))))
    print(label, json.dumps(out[label]))
json.dump(out, open("fv_nonlinear.json", "w"), indent=1)

# benefit understated by the linear model?
ben_lin, ben_nl = [], []
for i, P in enumerate(P_all):
    a, _ = solve(P, STACKS["Si"], dx, [8, 8], grade=1.5, k_of_T=True, backend="hypre")
    b, _ = solve(P, STACKS["SCD"], dx, [2, 8], grade=1.5, k_of_T=True, h=h_jet, backend="hypre")
    ben_nl.append(a.max() - b.max())
    ben_lin.append(d["Si"][2000 + i].max() - d["SCD"][2000 + i].max())
print(f"diamond benefit on 20 maps: linear Fourier {np.mean(ben_lin):.1f} K, nonlinear FV {np.mean(ben_nl):.1f} K "
      f"(linear understates by {np.mean(np.array(ben_nl) - np.array(ben_lin)):.1f} K)")
