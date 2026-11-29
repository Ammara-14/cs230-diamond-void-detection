"""Poster figures from the stored results. Labels only."""
import json, os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

FIG = os.path.join(os.path.dirname(__file__), "figures")
os.makedirs(FIG, exist_ok=True)
plt.rcParams.update({"font.size": 13, "axes.titlesize": 14, "axes.labelsize": 13})
CARD, BLUE, GRAY = "#8C1515", "#007C92", "#4D4F53"

# --- IoU vs noise, three pixel sizes ---
# four-seed means and best classical, inverse_robustness_tables.md
pixels = [50, 100, 200]
# noise order 0, 0.1, 0.5
unet = {
    50: [0.957, 0.956, 0.931],
    100: [0.951, 0.946, 0.892],
    200: [0.908, 0.897, 0.809],
}
clas = {
    50: [0.980, 0.911, 0.854],
    100: [0.911, 0.880, 0.787],
    200: [0.760, 0.756, 0.671],
}
noise = [0.0, 0.1, 0.5]
fig, ax = plt.subplots(figsize=(8.4, 1.7))
for px, ls in ((50, "-"), (100, "--"), (200, ":")):
    ax.plot(noise, unet[px], "o", ls=ls, color=CARD, ms=6, label=f"U-Net {px} µm")
    ax.plot(noise, clas[px], "s", ls=ls, color=BLUE, ms=5, label=f"classical {px} µm")
ax.set_xticks(noise)
ax.set_xlabel("noise per camera pixel [K]")
ax.set_ylabel("mask IoU")
ax.set_ylim(0.62, 1.03)
fig.tight_layout()
fig.savefig(os.path.join(FIG, "iou_vs_noise.pdf"))
plt.close()

# --- 208 peak-moving voids, 0.5 K, fixed cuts ---
# zero-shot majority (four seeds); three-seed retrain mean, range only at 400 um (187-192);
# classical from the stored cuts
labels = ["200 µm", "320 µm", "400 µm"]
zs = [207, 198, 182]
re = [207, 201, 190]
re_err = np.array([[0, 0, 3], [0, 0, 2]])
cl = [191, 203, 195]
x = np.arange(len(labels))
w = 0.25
fig, ax = plt.subplots(figsize=(8.4, 1.7))
ax.bar(x - w, zs, w, color=CARD, label="U-Net, 4 seeds")
ax.bar(x, re, w, color="#B83A3A", label="retrain, 3-seed mean",
       yerr=re_err, capsize=2, ecolor=GRAY)
ax.bar(x + w, cl, w, color=BLUE, label="classical")
ax.axhline(208, color=GRAY, lw=0.8, ls="--")
ax.set_xticks(x)
ax.set_xticklabels(labels)
ax.set_ylabel("of 208")
ax.set_ylim(0, 280)
ax.legend(ncol=3, fontsize=8, frameon=False, loc="upper center")
fig.tight_layout()
fig.savefig(os.path.join(FIG, "wafer_208.pdf"))
plt.close()

# --- hypredrive: iterations and time vs unknowns (3-D void stack) ---
# summary_tables.md, 20-sample refinement to 256 and 6-sample 512 row
unk = np.array([2560, 10240, 40960, 163840, 655360, 2621440])
secs = np.array([0.03, 0.04, 0.17, 0.75, 3.13, 12.42])
its = np.array([9, 9, 10, 9, 10, 10])
fig, ax = plt.subplots(figsize=(8.4, 2.3))
ax.loglog(unk, secs, "o-", color=CARD, ms=7)
for u, s, k in zip(unk, secs, its):
    ax.annotate(f"{k} it", (u, s), textcoords="offset points", xytext=(4, 4), fontsize=8, color=GRAY)
ax.set_xlabel("unknowns")
ax.set_ylabel("hypredrive PCG+AMG [s]")
fig.tight_layout()
fig.savefig(os.path.join(FIG, "hypre_scaling.pdf"))
plt.close()

# --- one test map: measured T, true mask, U-Net, classical ---
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "milestone_voids/code"))
import voidlib as vl
from metrics import load, TEST
from inverse_common import fixed_measurement, load_unet, classical_statistic, diamond_top

d = load(os.path.join(ROOT, "milestone_voids/data/voids.npz"))
P, V, T, T0 = d["P"][TEST], d["V"][TEST], d["T"][TEST], d["T_perfect"][TEST]
Tm = fixed_measurement(T, 0.5, 1, "test")
here = os.getcwd()
os.chdir(os.path.join(ROOT, "milestone_voids/code"))
net = load_unet(os.path.join(ROOT, "milestone_voids/results/followup/model_inverse_mixed_seed0.pt"))
os.chdir(here)
pred = net(Tm, P, T0)
Td = diamond_top(P)
S = classical_statistic("dT_over_power", Tm, P, T0, Td, 1, 0)
cmask = S > 1.4981891728280795e-06
# one disc, radius above one healing length, penalty 8-30 K
nvoid = (V.reshape(len(V), -1) > 0.5).any(1)  # placeholder
pen = T.max((1, 2)) - T0.max((1, 2))
# count discs via voidlib
pick = None
for i in range(TEST.start, TEST.stop):
    voids = vl.sample_params(2026, i)["voids"]
    j = i - TEST.start
    if len(voids) == 1 and voids[0][2] > vl.HEALING_LENGTH and 8 <= pen[j] <= 30:
        pick = j
        break
if pick is None:
    pick = int(np.argmin(np.abs(pen - np.median(pen))))
ext = [0, vl.L * 1e3, 0, vl.L * 1e3]
fig, ax = plt.subplots(1, 4, figsize=(10.4, 2.8))
panels = [
    (Tm[pick], "measured T [K]", "magma", None),
    (V[pick], "true void fraction", "gray_r", (0, 1)),
    (pred[pick].astype(float), "U-Net mask", "gray_r", (0, 1)),
    (cmask[pick].astype(float), r"classical $\Delta T/P$", "gray_r", (0, 1)),
]
for a, (F, title, cmap, lim) in zip(ax, panels):
    im = a.imshow(F.T, origin="lower", extent=ext, cmap=cmap,
                  vmin=None if lim is None else lim[0], vmax=None if lim is None else lim[1])
    a.set_title(title)
    a.set_xticks([]); a.set_yticks([])
    fig.colorbar(im, ax=a, fraction=0.046, pad=0.04)
fig.tight_layout()
fig.savefig(os.path.join(FIG, "example_maps.pdf"))
meta = dict(test_index=int(TEST.start + pick), penalty_K=float(pen[pick]),
            noise_K=0.5, pixel_um=50, unet="mixed seed 0", classical="dT_over_power")
json.dump(meta, open(os.path.join(FIG, "example_maps.json"), "w"), indent=1)
print("example", meta)
print("wrote", os.listdir(FIG))
