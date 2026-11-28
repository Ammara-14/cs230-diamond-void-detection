"""Generate the toy bond-void dataset (finite volumes + hypre through hypredrive).

    python make_void_data.py <start> <stop>      # samples [start, stop), written to ../data/voids_<start>_<stop>.npz
    python make_void_data.py merge               # concatenates the parts into ../data/voids.npz

Each sample is defined by (SEED, index) only, so the parts can run in parallel processes.
"""
import sys, glob, time
import numpy as np
import voidlib as vl

SEED = 2026

if sys.argv[1] == "merge":
    parts = sorted(glob.glob("../data/voids_*_*.npz"), key=lambda f: int(f.split("_")[-2]))
    d = [np.load(f) for f in parts]
    out = {k: np.concatenate([x[k] for x in d]) for k in d[0].files}
    np.savez_compressed("../data/voids.npz", **out)
    print("merged", [f.split("/")[-1] for f in parts], {k: v.shape for k, v in out.items()})
    sys.exit()

start, stop = int(sys.argv[1]), int(sys.argv[2])
n = stop - start
P = np.zeros((n, vl.N, vl.N), np.float32); V = np.zeros_like(P); T = np.zeros_like(P); T0 = np.zeros_like(P)
si_peak = np.zeros(n, np.float32); its = np.zeros(n, int); secs = np.zeros(n); nvoid = np.zeros(n, int)
t0 = time.time()
for j, i in enumerate(range(start, stop)):
    p = vl.sample_params(SEED, i)
    s = vl.solve_sample(p)
    P[j], V[j], T[j], T0[j] = s["P"], s["V"], s["T"], s["T_perfect"]
    si_peak[j] = vl.fourier_solve(s["P"], vl.SI).max(); its[j], secs[j], nvoid[j] = s["its"], s["secs"], len(p["voids"])
    if j % 200 == 199:
        print(f"{i + 1}: {time.time() - t0:.0f} s", flush=True)
np.savez_compressed(f"../data/voids_{start}_{stop}.npz", P=P, V=V, T=T, T_perfect=T0, si_peak=si_peak,
                    amg_its=its, solve_s=secs, n_voids=nvoid)
print(f"done {start}-{stop}: wall {time.time() - t0:.0f} s, solve {secs.mean():.3f} s/sample, AMG its {its.min()}-{its.max()}")
