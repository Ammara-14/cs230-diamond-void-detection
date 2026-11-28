"""Shared split and error metrics for the bond-void dataset."""
import numpy as np

N_TRAIN, N_VAL, N_TEST = 1800, 300, 300
TRAIN, VAL, TEST = slice(0, 1800), slice(1800, 2100), slice(2100, 2400)


def load(path="../data/voids.npz"):
    d = np.load(path)
    return {k: d[k].astype(np.float64) if d[k].dtype == np.float32 else d[k] for k in d.files}


def band_masks(n=64):
    k = np.fft.fftfreq(n) * n
    kr = np.sqrt(k[:, None] ** 2 + k[None, :] ** 2)
    return {"low (1-3)": (kr >= 1) & (kr < 4), "mid (4-10)": (kr >= 4) & (kr < 11), "high (11+)": kr >= 11}


def metrics(pred, true, perfect):
    """pred, true, perfect: (m, n, n) temperature rise fields [K]. perfect = same sample without voids."""
    m = len(true)
    pk = pred.max((1, 2)) - true.max((1, 2))
    penalty = true.max((1, 2)) - perfect.max((1, 2))                 # how much the voids raise the peak
    fl = true - true.mean((1, 2), keepdims=True)
    err = pred - true
    rel = np.linalg.norm(err.reshape(m, -1), axis=1) / np.linalg.norm(fl.reshape(m, -1), axis=1)
    E, S = np.abs(np.fft.fft2(err)) ** 2, np.abs(np.fft.fft2(fl)) ** 2
    out = dict(peak_mae_K=float(np.abs(pk).mean()), peak_bias_K=float(pk.mean()),
               peak_p90_K=float(np.percentile(np.abs(pk), 90)), peak_max_K=float(np.abs(pk).max()),
               field_mae_K=float(np.abs(err).mean()), field_maxabs_median_K=float(np.median(np.abs(err).max((1, 2)))),
               relL2_fluct_median=float(np.median(rel)),
               band_rel_err={b: float(np.sqrt(E[:, mk].sum() / S[:, mk].sum())) for b, mk in band_masks(true.shape[-1]).items()})
    edges = [(-1e9, 1.0), (1.0, 10.0), (10.0, 25.0), (25.0, 1e9)]
    out["by_void_penalty"] = {
        f"{'<1' if lo < 0 else ('>25' if hi > 1e8 else f'{lo:g}-{hi:g}')} K": dict(
            n=int(((penalty >= lo) & (penalty < hi)).sum()),
            peak_mae_K=float(np.abs(pk[(penalty >= lo) & (penalty < hi)]).mean()) if ((penalty >= lo) & (penalty < hi)).any() else None,
            peak_bias_K=float(pk[(penalty >= lo) & (penalty < hi)].mean()) if ((penalty >= lo) & (penalty < hi)).any() else None)
        for lo, hi in edges}
    return out
