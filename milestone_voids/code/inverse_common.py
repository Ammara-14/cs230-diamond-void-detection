"""Shared pieces of the inverse check: surface-temperature map (+ known power map) -> void mask.

Measurement model (ALL ASSUMED): the surface temperature is averaged over camera pixels that are
`factor` times coarser than the 50 um grid, independent Gaussian noise of `noise` kelvin is added per
camera pixel, and the map is interpolated back to 64 x 64. The power map and stack are known.
"""
import numpy as np
from scipy import ndimage
import voidlib as vl
from metrics import load, TRAIN, VAL, TEST

SEED = 2026
CONDITIONS = [(nz, f) for f in (1, 2, 4) for nz in (0.0, 0.1, 0.5)]            # (noise K, pixel factor)
XI_PX = vl.HEALING_LENGTH / (vl.L / vl.N)
SIZE_BINS = [(0.0, 0.75), (0.75, 1.0), (1.0, 1.5), (1.5, 2.0), (2.0, 9.0)]       # void radius in healing lengths


def measure(T, noise, factor, rng):
    """T: (m, n, n) true surface rise. Returns the degraded map on the original grid."""
    m, n, _ = T.shape
    c = T.reshape(m, n // factor, factor, n // factor, factor).mean(axis=(2, 4))
    if noise > 0:
        c = c + rng.normal(0.0, noise, c.shape)
    if factor == 1:
        return c
    return ndimage.zoom(c, (1, factor, factor), order=1, mode="grid-wrap", grid_mode=True)


def fixed_measurement(T, noise, factor, split):
    """Same degraded maps for every method (seeded by condition and split)."""
    rng = np.random.default_rng([SEED, int(round(noise * 1000)), factor, {"val": 1, "test": 2}[split]])
    return measure(T, noise, factor, rng)


def void_cells(split_slice):
    """For every void disc of the split: (sample index within split, radius [m], boolean cell mask)."""
    n = vl.N; x = (np.arange(n) + 0.5) * vl.L / n
    X, Y = np.meshgrid(x, x, indexing="ij")
    pd = lambda A, a0: (A - a0 + vl.L / 2) % vl.L - vl.L / 2
    out = []
    for j, i in enumerate(range(split_slice.start, split_slice.stop)):
        for x0, y0, r in vl.sample_params(SEED, i)["voids"]:
            out.append((j, r, pd(X, x0) ** 2 + pd(Y, y0) ** 2 < r * r))
    return out


def score(pred, V, discs):
    """pred: boolean (m, n, n) predicted void mask; V: void fraction; discs from void_cells()."""
    true = V > 0.5
    inter, union = (pred & true).sum(), (pred | true).sum()
    novoid = V.reshape(len(V), -1).max(1) == 0
    found = np.array([pred[j][mask].mean() >= 0.5 for j, r, mask in discs])
    rxi = np.array([r for _, r, _ in discs]) / vl.HEALING_LENGTH
    out = dict(iou=float(inter / union), precision=float(inter / max(pred.sum(), 1)), recall=float(inter / true.sum()),
               false_alarm_pixel_share_in_void_free_samples=float(pred[novoid].mean()) if novoid.any() else None,
               detection_rate_all=float(found.mean()), detection_by_radius_in_healing_lengths={})
    for lo, hi in SIZE_BINS:
        sel = (rxi >= lo) & (rxi < hi)
        out["detection_by_radius_in_healing_lengths"][f"{lo:g}-{hi:g}" if hi < 9 else f">{lo:g}"] = dict(
            n=int(sel.sum()), rate=float(found[sel].mean()) if sel.any() else None)
    return out


def diamond_top(P):
    """Diamond temperature just below the bond for the perfect-bond solution (used by the sheet inversion)."""
    dz, kap, ib = vl.z_grid(); n = P.shape[-1]
    M0 = vl.fft_inverse(n, dz, kap, ib, 1.0 / vl.R_BOND)
    out = np.empty_like(P)
    for j in range(len(P)):
        b = np.zeros(len(dz) * n * n); b[: n * n] = (P[j] * (vl.L / n) ** 2).ravel()
        out[j] = M0(b).reshape(len(dz), n, n)[ib + 1]
    return out


# ---------------------------------------------------------------- shared by the robustness scripts (added Nov 13)
def fixed_measurement_coarse(T, noise, factor, split):
    """The camera-pixel map behind fixed_measurement() (same random draws), before interpolation."""
    rng = np.random.default_rng([SEED, int(round(noise * 1000)), factor, {"val": 1, "test": 2}[split]])
    m, n, _ = T.shape
    c = T.reshape(m, n // factor, factor, n // factor, factor).mean(axis=(2, 4))
    return c + rng.normal(0.0, noise, c.shape) if noise > 0 else c


def classical_statistic(method, Tm, P, T0, Td, s, s2):
    """Void indicator of the three classical methods of inverse_classical.py (larger = more void-like)."""
    gs = lambda F, w: F if w == 0 else ndimage.gaussian_filter(F, (0, w, w), mode="wrap")
    if method == "dT_threshold":
        return gs(Tm - T0, s)
    if method == "dT_over_power":
        return gs(Tm - T0, s) / gs(P, max(s, 1.0))
    c_lat = vl.K_SI * vl.T_SI / (vl.L / vl.N) ** 2
    Ts = gs(Tm, s) - P * vl.T_SI / (2 * vl.K_SI)
    lap = sum(np.roll(Ts, sh, ax) for sh in (1, -1) for ax in (1, 2)) - 4 * Ts
    num = P + c_lat * lap; den = Ts - Td
    return -gs(num * den, s2) / (gs(den * den, s2) + 1e-12)


def mask_scores(pred, V):
    true = V > 0.5
    inter = (pred & true).sum()
    return dict(iou=float(inter / (pred | true).sum()), precision=float(inter / max(pred.sum(), 1)), recall=float(inter / true.sum()))


def load_unet(path):
    """Network saved by train_inverse.py, and a function mapping (measured map, P [W/m^2], T_perfect) -> mask."""
    import torch
    import torch.nn as nn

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

    torch.set_num_threads(1)
    net = UNet(3); net.load_state_dict(torch.load(path)["state"]); net.eval()
    d = load()
    Ptr, T0tr = d["P"][TRAIN] / 1e6, d["T_perfect"][TRAIN]
    pm, ps, tm, ts = Ptr.mean(), Ptr.std(), T0tr.mean(), T0tr.std()

    def predict(Tm, P, T0):
        X = torch.tensor(np.stack([np.arcsinh((Tm - T0) / 0.5), (P / 1e6 - pm) / ps, (T0 - tm) / ts], 1)).float()
        with torch.no_grad():
            return torch.cat([net(X[i:i + 100]) for i in range(0, len(X), 100)]).squeeze(1).numpy() > 0.0
    return predict
