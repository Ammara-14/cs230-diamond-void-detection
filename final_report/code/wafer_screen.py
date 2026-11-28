"""Wafer-screening pixel sizes on the existing 3.2 mm tile. No retraining.

Camera arithmetic (inputs are claims, the division is checked here):
  A 640-pixel sensor width framing a 33 mm die side is 33e3/640 = 51.6 um.
  Framing the 26 mm side is 40.6 um. "About 50 um" matches the long side.
  A 200 mm wafer diameter across 640 pixels is 200e3/640 = 312.5 um.
  Assumed: one frame, the field of view fills the sensor width, square pixels,
  no lens distortion, and no extra blur from a lid or from the optics.
  Noise stays the assumed 0 / 0.1 / 0.5 K per camera pixel. Nothing here
  measures a real camera.

The 3.2 mm tile only divides evenly into 64 fine cells. Whole-wafer pitches
that land on an integer number of camera pixels are therefore
  16 pixels: 200 um,  12: 266.7 um,  10: 320 um,  8: 400 um.
320 um is the periodic tile's nearest stand-in for 312.5 um.
The networks were trained on 50/100/200 um only, so 267/320/400 um are
outside that training set.

    python wafer_screen.py
"""
import json, os, sys, time
import numpy as np
from scipy import ndimage

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "milestone_voids/code"))
import voidlib as vl
from metrics import load, VAL, TEST
from inverse_common import (SEED, classical_statistic, diamond_top, load_unet, score, void_cells, fixed_measurement)

OUT = os.path.join(ROOT, "final_report/results")
R = os.path.join(ROOT, "milestone_voids/results/followup")
DATA = os.path.join(ROOT, "milestone_voids/data/voids.npz")
METHODS = ["dT_threshold", "dT_over_power", "sheet_inversion"]
GRID = dict(dT_threshold=[(s, 0) for s in (0, 0.5, 1, 1.5, 2, 3)],
            dT_over_power=[(s, 0) for s in (0, 0.5, 1, 1.5, 2, 3)],
            sheet_inversion=[(s, s2) for s in (0, 0.5, 1, 1.5, 2) for s2 in (0, 0.5, 1, 2)])
# camera pixels across the 3.2 mm tile. 16 reproduces the existing 200 um case.
NCAM = [16, 12, 10, 8]
NOISE = [0.0, 0.1, 0.5]


def downsample(T, n_cam):
    """Area-weighted average of the 64-grid onto n_cam x n_cam periodic camera pixels."""
    n = T.shape[-1]
    edges = np.linspace(0, n, n_cam + 1)
    w = np.zeros((n_cam, n))
    cells = np.arange(n)
    for k in range(n_cam):
        overlap = np.minimum(edges[k + 1], cells + 1) - np.maximum(edges[k], cells)
        w[k] = np.maximum(overlap, 0.0)
    wn = w / w.sum(1, keepdims=True)
    return np.einsum("ai,mij,bj->mab", wn, T, wn, optimize=True)


def upsample(c, n=64):
    """Periodic bilinear upsample of camera pixels back to the 64-grid, matching the old model."""
    m, nc, _ = c.shape
    fx = (np.arange(n) + 0.5) * nc / n - 0.5
    x0 = np.floor(fx).astype(int) % nc
    tx = fx - np.floor(fx)
    x1 = (x0 + 1) % nc
    c00 = c[:, x0][:, :, x0]
    c01 = c[:, x0][:, :, x1]
    c10 = c[:, x1][:, :, x0]
    c11 = c[:, x1][:, :, x1]
    ty = tx
    return ((1 - tx)[:, None] * (1 - ty)[None, :] * c00 + (1 - tx)[:, None] * ty[None, :] * c01
            + tx[:, None] * (1 - ty)[None, :] * c10 + tx[:, None] * ty[None, :] * c11)


def measure_ncam(T, noise, n_cam, rng):
    c = downsample(T, n_cam)
    if noise > 0:
        c = c + rng.normal(0.0, noise, c.shape)
    if n_cam == T.shape[-1]:
        return c
    return upsample(c, T.shape[-1])


def flags(pred, discs):
    return np.array([pred[j][mask].mean() >= 0.5 for j, _, mask in discs], dtype=bool)


def tune(method, Tm, D, true):
    best = (-1.0, None, None, None)
    for s, s2 in GRID[method]:
        S = classical_statistic(method, Tm, D["P"], D["T0"], D["Td"], s, s2)
        for q in np.linspace(0.70, 0.995, 60):
            thr = np.quantile(S, q)
            pred = S > thr
            iou = (pred & true).sum() / (pred | true).sum()
            if iou > best[0]:
                best = (float(iou), s, s2, float(thr))
    return best


def describe(v):
    v = np.asarray(v, float)
    v = v[np.isfinite(v)]
    if not len(v):
        return dict(n=0)
    return dict(n=int(len(v)), median=float(np.median(v)), mean=float(v.mean()),
                p10=float(np.percentile(v, 10)), p90=float(np.percentile(v, 90)),
                share_lt_1=float((v < 1).mean()), share_lt_2=float((v < 2).mean()),
                share_ge_2=float((v >= 2).mean()), share_ge_5=float((v >= 5).mean()),
                max=float(v.max()))


def main():
    t0 = time.time()
    d = load(DATA)
    discs = {name: void_cells(sl) for name, sl in (("val", VAL), ("test", TEST))}
    data = {}
    for name, sl in (("val", VAL), ("test", TEST)):
        P, V, T, T0 = d["P"][sl], d["V"][sl], d["T"][sl], d["T_perfect"][sl]
        data[name] = dict(P=P, V=V, T=T, T0=T0, Td=diamond_top(P), true=V > 0.5)
    # sanity: area-weighted 16-pixel camera must match the old factor-4 block average, no noise
    old = d["T"][TEST].reshape(-1, 16, 4, 16, 4).mean(axis=(2, 4))
    new = downsample(d["T"][TEST], 16)
    err = np.max(np.abs(old - new))
    print(f"downsample vs factor-4 max abs {err:.3e}", flush=True)
    if err > 1e-6:
        raise SystemExit("downsample does not match the existing block average")
    here = os.getcwd()
    os.chdir(os.path.join(ROOT, "milestone_voids/code"))
    nets = [load_unet(R + f"/model_inverse_mixed_seed{s}.pt") for s in range(4)]
    os.chdir(here)
    impact = np.load(OUT + "/void_impact.npz")
    lab = np.load(OUT + "/void_labels.npz")
    assert np.allclose(lab["radius"], [r for _, r, _ in discs["test"]])
    rxi = lab["radius"] / vl.HEALING_LENGTH
    rows = []
    for n_cam in NCAM:
        pitch_um = vl.L / n_cam * 1e6
        for nz in NOISE:
            key = f"noise{nz:g}_cam{n_cam}"
            rec = dict(n_cam=n_cam, pitch_um=pitch_um, noise_K=nz, trained_on_this_pitch=pitch_um <= 200 + 1e-6)
            maps = {}
            for split, slname in (("val", "val"), ("test", "test")):
                rng = np.random.default_rng([SEED, int(round(nz * 1000)), n_cam, 1 if split == "val" else 2])
                # keep the milestone's exact 200 um noise for the sanity row
                if n_cam == 16:
                    maps[split] = fixed_measurement(data[slname]["T"], nz, 4, split)
                else:
                    maps[split] = measure_ncam(data[slname]["T"], nz, n_cam, rng)
            classical = {}
            best_name, best_iou = None, -1.0
            preds = {}
            for method in METHODS:
                val_iou, s, s2, thr = tune(method, maps["val"], data["val"], data["val"]["true"])
                pred = classical_statistic(method, maps["test"], data["test"]["P"], data["test"]["T0"], data["test"]["Td"], s, s2) > thr
                sc = score(pred, data["test"]["V"], discs["test"])
                classical[method] = dict(val_iou=val_iou, smooth=s, smooth2=s2, threshold=thr, iou=sc["iou"],
                                         detection=sc["detection_rate_all"], by_radius=sc["detection_by_radius_in_healing_lengths"])
                preds[method] = flags(pred, discs["test"])
                if sc["iou"] > best_iou:
                    best_name, best_iou = method, sc["iou"]
            seed_iou, seed_flags = [], []
            for net in nets:
                pred = net(maps["test"], data["test"]["P"], data["test"]["T0"])
                sc = score(pred, data["test"]["V"], discs["test"])
                seed_iou.append(sc["iou"])
                seed_flags.append(flags(pred, discs["test"]))
            found = np.mean(seed_flags, 0) >= 0.5
            lead = found & ~preds[best_name]
            both = found & preds[best_name]
            rec.update(classical=classical, best_classical=best_name, best_classical_iou=best_iou,
                       unet_iou=seed_iou, unet_iou_mean=float(np.mean(seed_iou)),
                       unet_detection=float(found.mean()),
                       n_lead=int(lead.sum()), n_both=int(both.sum()), n_missed_by_both=int((~found & ~preds[best_name]).sum()),
                       lead_radius=describe(rxi[lead]),
                       lead_local=describe(impact["mar_local"][lead]),
                       lead_peak=describe(impact["mar_peak"][lead]),
                       lead_peak_ge_1=int((impact["mar_peak"][lead] >= 1).sum()),
                       lead_peak_ge_2=int((impact["mar_peak"][lead] >= 2).sum()),
                       lead_peak_ge_5=int((impact["mar_peak"][lead] >= 5).sum()))
            # detection of the majority mask, by radius
            rbin = {}
            for lo, hi in ((0, 0.75), (0.75, 1), (1, 1.5), (1.5, 2), (2, 9)):
                sel = (rxi >= lo) & (rxi < hi)
                rbin[f"{lo:g}-{hi:g}"] = dict(n=int(sel.sum()), unet=float(found[sel].mean()) if sel.any() else None,
                                              classical=float(preds[best_name][sel].mean()) if sel.any() else None)
            rec["detection_by_radius"] = rbin
            rows.append(rec)
            print(f"{pitch_um:6.0f} um  noise {nz:g}  classical {best_name} {best_iou:.3f}  "
                  f"U-Net {np.mean(seed_iou):.3f} ({min(seed_iou):.3f}-{max(seed_iou):.3f})  "
                  f"lead {int(lead.sum())}  peak>=2K {rec['lead_peak_ge_2']}  ({time.time()-t0:.0f}s)", flush=True)
            json.dump(dict(assumptions=assumptions(), rows=rows), open(OUT + "/wafer_screen.json", "w"), indent=1)
    print(f"done {time.time()-t0:.0f}s", flush=True)


def assumptions():
    return dict(
        sensor_width_px=640,
        die_mm=[26, 33],
        die_pitch_um=dict(span_33mm=33e3 / 640, span_26mm=26e3 / 640),
        wafer_diameter_mm=200,
        wafer_pitch_um=200e3 / 640,
        optics="one frame, field of view fills the sensor width, square pixels, no distortion, no lid blur",
        noise_K=[0.0, 0.1, 0.5],
        tile_mm=vl.L * 1e3,
        pitches_um={str(k): vl.L / k * 1e6 for k in NCAM},
        training="existing four mixed seeds, trained on 50/100/200 um only",
        found="at least half the 64-grid cells inside the disc; network = majority of 4 seeds",
        classical="smoothing and threshold retuned on the validation set for each pitch and noise; best method chosen by test IoU",
    )


if __name__ == "__main__":
    main()
