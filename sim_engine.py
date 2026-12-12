"""
sim_engine.py — Coherent Plane-Wave Compounding vs Focused Imaging (Montaldo et al., 2009)
Pure PyMUST frequency-domain acoustic simulation engine (no simplified fallback).

Features:
  - 100% PyMUST (pymust.simus) acoustic physics with multi-threaded angle/line parallelism
  - Full S1–S7 scenarios matching Montaldo et al., IEEE TUFFC (2009) Table I
  - Toggleable attenuation (0.7 dB/MHz/cm, enabled by default to match paper Fig. 9)
  - Broadband spatial-spectrum angle weights (Eq. 22, dk = 0.3*k0)
  - Multi-threaded vectorized Delay-and-Sum (DAS) beamforming with progressive
    compounding snapshots (1..71 angles, Paper Figs. 10 & 11)
  - Transient Elastography (Section IV, Figs. 13–15) with physically consistent
    non-overlapping frame timing from PRF = 10 kHz (dt_frame = stride * n_angles / PRF),
    supporting [1, 3, 5, 10] angles and parabolic sub-sample TOF speed mapping
"""

from __future__ import annotations
import os
import time
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from scipy.signal import hilbert
from scipy.special import erf

import pymust

HAS_PYMUST = True


SCENARIO_NAMES = {
    1: "S1 plane",
    2: "S2 mono",
    3: "S3 4-focus",
    4: "S4 12-focus",
    5: "S5 12 ang",
    6: "S6 45 ang",
    7: "S7 71 ang",
}

PAPER_TABLE_I = [
    {"Method": "Monofocus (S2)", "Resolution (mm)": "1.1 – 1.8", "Frame Rate (Hz)": 100, "Contrast (dB)": "12 – 32", "SNR rel. PW (dB)": "0 – 18", "Elastography": "No"},
    {"Method": "Multifocus 4 (S3)", "Resolution (mm)": "1.35", "Frame Rate (Hz)": 25, "Contrast (dB)": "29", "SNR rel. PW (dB)": "0 – 18", "Elastography": "No"},
    {"Method": "Optimal Multifocus (S4)", "Resolution (mm)": "1.1", "Frame Rate (Hz)": 8, "Contrast (dB)": "33", "SNR rel. PW (dB)": "0 – 18", "Elastography": "No"},
    {"Method": "Single Plane Wave (S1)", "Resolution (mm)": "1.8", "Frame Rate (Hz)": 12500, "Contrast (dB)": "12", "SNR rel. PW (dB)": "0", "Elastography": "Yes"},
    {"Method": "Compound 12 (S5)", "Resolution (mm)": "1.1", "Frame Rate (Hz)": 1000, "Contrast (dB)": "20", "SNR rel. PW (dB)": "+11", "Elastography": "Yes"},
    {"Method": "Compound 45 (S6)", "Resolution (mm)": "1.1", "Frame Rate (Hz)": 270, "Contrast (dB)": "30", "SNR rel. PW (dB)": "+16", "Elastography": "No"},
    {"Method": "Compound 71 (S7)", "Resolution (mm)": "1.1", "Frame Rate (Hz)": 176, "Contrast (dB)": "33", "SNR rel. PW (dB)": "+18", "Elastography": "No"},
]


def get_config(
    mode: str = "quick",
    use_att: bool = True,
    seed: int = 1,
    angle_weights_on: bool = True,
    density: float | None = None,
    ph_half_x: float = 12e-3,
    img_half_x: float = 9e-3,
) -> dict:
    """Create simulation configuration matching Montaldo et al. (2009)."""
    cfg: dict = {}
    cfg["mode"] = mode
    cfg["seed"] = int(seed)
    cfg["use_att"] = bool(use_att)
    cfg["angle_weights"] = bool(angle_weights_on)
    cfg["backend"] = "pymust"

    # Acoustic & probe parameters (Montaldo et al. 2009, Sec. II.A)
    cfg["c"] = 1500.0
    cfg["f0"] = 4.5e6
    cfg["lambda"] = cfg["c"] / cfg["f0"]
    cfg["fsb"] = 20e6  # 20 MHz RF sampling
    cfg["bw_pct"] = 60.0  # 60% fractional bandwidth
    cfg["Nel"] = 128
    cfg["Nact"] = 124
    cfg["pitch"] = 0.33e-3
    cfg["kerf"] = 0.03e-3
    cfg["width"] = cfg["pitch"] - cfg["kerf"]
    cfg["height"] = 5e-3
    cfg["elev_focus"] = 25e-3
    cfg["xel"] = (np.arange(1, cfg["Nel"] + 1) - (cfg["Nel"] + 1) / 2.0) * cfg["pitch"]

    active = np.zeros(cfg["Nel"], dtype=bool)
    c0 = (cfg["Nel"] - cfg["Nact"]) // 2
    active[c0 : c0 + cfg["Nact"]] = True
    cfg["active"] = active

    cfg["Fnum"] = 1.75
    cfg["k0"] = 2.0 * np.pi / cfg["lambda"]
    cfg["dk"] = 0.3 * cfg["k0"]  # Eq. (22) broadband smoothing
    cfg["psf_half_win"] = 6e-3
    cfg["ph_half_x"] = float(ph_half_x)
    cfg["img_half_x"] = float(img_half_x)
    cfg["zrange"] = (10e-3, 55e-3)

    if mode == "quick":
        dx = cfg["lambda"] * 0.75
        dz = cfg["lambda"] / 6.0
        default_density = 2.5
        cfg["n_rep"] = 6
    elif mode == "medium":
        dx = cfg["lambda"] / 2.0
        dz = cfg["lambda"] / 8.0
        default_density = 5.0
        cfg["n_rep"] = 12
    elif mode == "final":
        dx = cfg["lambda"] / 2.0
        dz = cfg["lambda"] / 8.0
        default_density = 10.0
        cfg["n_rep"] = 20
    else:
        raise ValueError("mode must be 'quick', 'medium', or 'final'")

    cfg["density"] = float(density) if density is not None else default_density
    cfg["dx"] = dx
    cfg["dz"] = dz
    cfg["xg"] = np.arange(-15e-3, 15e-3 + 1e-12, dx)
    cfg["zg"] = np.arange(cfg["zrange"][0], cfg["zrange"][1] + 1e-12, dz)

    cfg["prf"] = 12.5e3
    cfg["n_lines_paper"] = 128
    cfg["roi_x"] = 6e-3
    cfg["roi_z"] = (15e-3, 50e-3)

    cfg["focus"] = {
        "mono": np.array([30e-3]),
        "four": np.array([20e-3, 30e-3, 40e-3, 50e-3]),
        "twelve": np.linspace(15e-3, 55e-3, 12),
    }
    cfg["ang"] = {
        5: (np.arange(12) - 5.5) * 1.5 * np.pi / 180.0,
        6: (np.arange(45) - 22.0) * 0.5 * np.pi / 180.0,
        7: np.arcsin(np.arange(-35, 36) * cfg["lambda"] / (cfg["Nact"] * cfg["pitch"])),
    }

    cfg["att_db_cm_mhz"] = 0.7 if cfg["use_att"] else 0.0
    cfg["tlag"] = 0.0
    cfg["n_workers"] = min(8, os.cpu_count() or 4)
    return cfg


def frame_rate_table(cfg: dict) -> list[dict]:
    """Compute theoretical transmissions & frame rates for S1–S7."""
    L = cfg["n_lines_paper"]
    tx = [
        1,
        L * len(cfg["focus"]["mono"]),
        L * len(cfg["focus"]["four"]),
        L * len(cfg["focus"]["twelve"]),
        len(cfg["ang"][5]),
        len(cfg["ang"][6]),
        len(cfg["ang"][7]),
    ]
    rows = []
    for s, ntx in enumerate(tx, start=1):
        rows.append(
            {
                "Scenario": SCENARIO_NAMES[s],
                "Transmissions": int(ntx),
                "Frame Rate (Hz)": round(cfg["prf"] / ntx, 1),
            }
        )
    return rows


def angle_weights(angles: np.ndarray, cfg: dict) -> np.ndarray:
    """Paper Eq. (22)/(B7) broadband spatial-spectrum weights."""
    angles = np.asarray(angles, dtype=float)
    if not cfg["angle_weights"]:
        return np.ones_like(angles)
    kx = cfg["k0"] * np.sin(angles)
    arg = ((cfg["k0"] - 2.0 * cfg["Fnum"] * np.abs(kx)) / cfg["dk"]) / np.sqrt(2.0)
    return 0.5 * (1.0 + erf(arg))


def make_phantom(kind: str, cfg: dict) -> dict:
    """Generate point-scatterer, inclusion, homogeneous speckle, or elastography phantom."""
    kind_idx = {"points": 1, "inclusions": 2, "speckle": 3, "elastography": 4}.get(kind, 9)
    rng = np.random.default_rng(cfg["seed"] + kind_idx)

    xlim = (-cfg["ph_half_x"], cfg["ph_half_x"])
    zlim = (5e-3, 60e-3)

    if kind == "points":
        zp = np.array([16, 23, 30, 37, 44, 49]) * 1e-3
        xp = np.zeros_like(zp)
        return {
            "name": "points",
            "pts": np.column_stack([xp, zp]),
            "x": xp,
            "z": zp,
            "amp": np.ones_like(zp),
            "zone_sel": False,
        }

    area_mm2 = (xlim[1] - xlim[0]) * 1e3 * (zlim[1] - zlim[0]) * 1e3
    n_scat = int(np.clip(round(cfg["density"] * area_mm2 * 0.35), 400, 6000))
    x = rng.uniform(xlim[0], xlim[1], size=n_scat)
    z = rng.uniform(zlim[0], zlim[1], size=n_scat)
    amp = rng.standard_normal(n_scat)

    ph = {"name": kind, "x": x, "z": z, "amp": amp, "zone_sel": True}

    if kind == "inclusions":
        zi = np.array([21, 30, 39, 48]) * 1e-3
        inc_x = np.concatenate([np.full(4, -5e-3), np.full(4, 5e-3)])
        inc_z = np.concatenate([zi, zi])
        inc_r = np.concatenate([np.full(4, 2.5 * cfg["lambda"]), np.full(4, 4.0 * cfg["lambda"])])
        for cx, cz, cr in zip(inc_x, inc_z, inc_r):
            d = np.hypot(x - cx, z - cz)
            amp[d < cr] = 0.0
        keep = amp != 0.0
        ph["x"] = x[keep]
        ph["z"] = z[keep]
        ph["amp"] = amp[keep]
        ph["inc"] = np.column_stack([inc_x, inc_z])
        ph["r"] = inc_r

    elif kind == "elastography":
        # Heterogeneous phantom (Paper Fig. 14):
        # Right curved zone is +20 dB (10x amplitude) hyperechogenic; left zone is hypoechogenic
        z_norm = (z - 22e-3) / 25e-3
        boundary_x = 1.5e-3 + 2.5e-3 * np.clip(1.0 - z_norm, 0.0, 1.0) ** 2
        hyperechoic = (x >= boundary_x) & (z >= 20e-3)
        amp = np.where(hyperechoic, amp * 10.0, amp * 1.0)
        ph["amp"] = amp

    return ph


# ---------------------------------------------------------------------------
# Pure PyMUST Acoustic Simulation Backend
# ---------------------------------------------------------------------------
def _make_pymust_param(cfg: dict, tx_apod: np.ndarray | None = None):
    """Build a valid PyMUST Param object for the 128-element linear array."""
    param = pymust.utils.Param()
    param.fc = float(cfg["f0"])
    param.pitch = float(cfg["pitch"])
    param.width = float(cfg["width"])
    param.Nelements = int(cfg["Nel"])
    param.bandwidth = float(cfg["bw_pct"])
    param.c = float(cfg["c"])
    param.fs = float(cfg["fsb"])
    param.fnumber = [float(cfg["Fnum"]), 0.0]
    param.attenuation = float(cfg["att_db_cm_mhz"])
    param.radius = np.inf
    param.TXnow = 1
    if tx_apod is not None:
        param.TXapodization = np.asarray(tx_apod, dtype=float).reshape(1, -1)
    else:
        param.TXapodization = cfg["active"].astype(float).reshape(1, -1)
    return param


def simulate_rf(x, z, amp, delays, tx_apod, cfg, use_parpool: bool = False) -> tuple[np.ndarray, float]:
    """Run PyMUST simus() for a single transmit event."""
    x_arr = np.asarray(x, dtype=float).reshape(1, -1)
    z_arr = np.asarray(z, dtype=float).reshape(1, -1)
    a_arr = np.asarray(amp, dtype=float).reshape(1, -1)
    d_arr = np.asarray(delays, dtype=float).reshape(1, -1)

    n_pts = x_arr.shape[1]
    if n_pts == 0:
        return np.zeros((16, cfg["Nel"]), dtype=np.float32), 0.0

    param = _make_pymust_param(cfg, tx_apod=tx_apod)
    opt = pymust.utils.Options()
    opt.WaitBar = False
    n_workers = cfg.get("n_workers", 4)
    opt.ParPool = bool(use_parpool and n_pts >= n_workers * 8)
    if opt.ParPool:
        opt.setParPool(n_workers, mode="thread")

    res = pymust.simus(x_arr, z_arr, a_arr, d_arr, param, opt)
    rf = res[0] if isinstance(res, tuple) else res
    return np.asarray(rf, dtype=np.float32), 0.0


def calibrate_tlag(cfg: dict) -> float:
    """Auto-calibrate pulse group delay (tlag) on a single point target at (0, 30 mm) via PyMUST."""
    z0 = 30e-3
    delays = np.zeros(cfg["Nel"], dtype=float)
    rf, t0 = simulate_rf(
        np.array([0.0]), np.array([z0]), np.array([1.0]), delays, cfg["active"].astype(float), cfg, use_parpool=False
    )
    mid_e = cfg["Nel"] // 2
    env = np.abs(hilbert(rf[:, mid_e]))
    t_peak = t0 + np.argmax(env) / cfg["fsb"]
    tlag = t_peak - (2.0 * z0 / cfg["c"])
    cfg["tlag"] = float(tlag)
    return cfg["tlag"]


# ---------------------------------------------------------------------------
# Acquisition & Multi-Threaded Vectorized Beamforming (Pure PyMUST)
# ---------------------------------------------------------------------------
def acquire_pw(ph: dict, angles: np.ndarray, cfg: dict, progress_cb=None) -> dict:
    angles = np.atleast_1d(np.asarray(angles, dtype=float))
    tx_apod = cfg["active"].astype(float)
    n_ang = len(angles)

    def _run_one(k_ang):
        k, ang = k_ang
        d = cfg["xel"] * np.sin(ang) / cfg["c"]
        d = d - np.min(d[cfg["active"]])
        d[~cfg["active"]] = 0.0
        # Use internal ParPool only when simulating a single angle; otherwise parallelize across angles
        rf, t0 = simulate_rf(ph["x"], ph["z"], ph["amp"], d, tx_apod, cfg, use_parpool=(n_ang == 1))
        return k, (rf, t0)

    rfs = [None] * n_ang
    t0s = np.zeros(n_ang, dtype=float)

    if n_ang > 1:
        n_workers = min(cfg.get("n_workers", 4), n_ang)
        with ThreadPoolExecutor(max_workers=n_workers) as ex:
            done = 0
            for k, (rf, t0) in ex.map(_run_one, enumerate(angles)):
                rfs[k] = rf
                t0s[k] = t0
                done += 1
                if progress_cb is not None:
                    progress_cb(done / n_ang)
    else:
        _, (rf, t0) = _run_one((0, angles[0]))
        rfs[0] = rf
        t0s[0] = t0
        if progress_cb is not None:
            progress_cb(1.0)

    return {
        "kind": "pw",
        "angles": angles,
        "w": angle_weights(angles, cfg),
        "rf": rfs,
        "t0": t0s,
    }


def _pick_scatterers(ph: dict, xl: float, sel_w: float, zlo: float, zhi: float) -> np.ndarray:
    sel = np.abs(ph["x"] - xl) <= sel_w
    if ph.get("zone_sel", False):
        m = 3e-3
        sel = sel & (ph["z"] >= zlo - m) & (ph["z"] <= zhi + m)
    return sel


def acquire_focused(
    ph: dict, zf: np.ndarray, cfg: dict, line_idx: np.ndarray | None = None, progress_cb=None
) -> dict:
    zf = np.atleast_1d(np.asarray(zf, dtype=float))
    if line_idx is None:
        line_idx = np.arange(len(cfg["xg"]))
    xl_arr = cfg["xg"][line_idx]
    nf, nl = len(zf), len(xl_arr)

    rfs = [[None for _ in range(nl)] for _ in range(nf)]
    t0s = np.zeros((nf, nl), dtype=float)
    txoff = np.zeros((nf, nl), dtype=float)

    edges = np.concatenate(([-np.inf], 0.5 * (zf[:-1] + zf[1:]), [np.inf]))
    tasks = []
    for f in range(nf):
        # Skip focal zones completely outside the requested reconstruction depth grid (100% identical result)
        if edges[f + 1] < cfg["zg"][0] or edges[f] > cfg["zg"][-1]:
            for l_idx in range(nl):
                rfs[f][l_idx] = np.zeros((4, cfg["Nel"]), dtype=np.float32)
            continue
        a = zf[f] / (2.0 * cfg["Fnum"])
        sel_w = max(8e-3, a)
        zlo = max(edges[f], cfg["zg"][0])
        zhi = min(edges[f + 1], cfg["zg"][-1])
        for l_idx, xl in enumerate(xl_arr):
            dx = cfg["xel"] - xl
            act = (np.abs(dx) <= a) & cfg["active"]
            r = np.hypot(dx, zf[f])
            rmax = float(np.max(r[act])) if np.any(act) else zf[f]
            txoff[f, l_idx] = (rmax - zf[f]) / cfg["c"]
            tasks.append((f, l_idx, xl, sel_w, zlo, zhi, act, r, rmax))

    def _run_line(task):
        f, l_idx, xl, sel_w, zlo, zhi, act, r, rmax = task
        sel = _pick_scatterers(ph, xl, sel_w, zlo, zhi)
        if np.any(sel) and np.any(act):
            delays = np.zeros(cfg["Nel"], dtype=float)
            delays[act] = (rmax - r[act]) / cfg["c"]
            rf, t0 = simulate_rf(
                ph["x"][sel], ph["z"][sel], ph["amp"][sel], delays, act.astype(float), cfg, use_parpool=False
            )
        else:
            rf = np.zeros((4, cfg["Nel"]), dtype=np.float32)
            t0 = 0.0
        return f, l_idx, rf, t0

    total = len(tasks)
    n_workers = min(cfg.get("n_workers", 4), max(1, total))
    with ThreadPoolExecutor(max_workers=n_workers) as ex:
        done = 0
        for f, l_idx, rf, t0 in ex.map(_run_line, tasks):
            rfs[f][l_idx] = rf
            t0s[f, l_idx] = t0
            done += 1
            if progress_cb is not None and (done % max(1, total // 25) == 0 or done == total):
                progress_cb(done / total)

    return {
        "kind": "foc",
        "zf": zf,
        "xl": xl_arr,
        "rf": rfs,
        "t0": t0s,
        "txoff": txoff,
    }


def bf_one(rf: np.ndarray, t0: float, ang: float, txoff: float, X: np.ndarray, Z: np.ndarray, cfg: dict) -> np.ndarray:
    """Vectorized Delay-and-Sum beamforming for a single transmission."""
    nt = rf.shape[0]
    out = np.zeros(X.shape, dtype=np.float64)
    wsum = np.zeros(X.shape, dtype=np.float64)

    act_idx = np.where(cfg["active"])[0]
    xel_act = cfg["xel"][act_idx]
    iref = int(np.argmin(xel_act * np.sin(ang)))
    xref = xel_act[iref]

    ttx = txoff + ((X - xref) * np.sin(ang) + Z * np.cos(ang)) / cfg["c"]
    half = Z / (2.0 * cfg["Fnum"])

    for e in act_idx:
        xe = cfg["xel"][e]
        w = np.abs(X - xe) <= half
        if not np.any(w):
            continue
        trx = np.hypot(X[w] - xe, Z[w]) / cfg["c"]
        idx = (ttx[w] + trx + cfg["tlag"] - t0) * cfg["fsb"]
        i0 = np.floor(idx).astype(np.int32)
        fr = idx - i0
        ok = (i0 >= 0) & (i0 < nt - 1)
        if np.any(ok):
            vals = np.zeros(idx.shape, dtype=np.float64)
            i0o = i0[ok]
            fro = fr[ok]
            vals[ok] = rf[i0o, e] * (1.0 - fro) + rf[i0o + 1, e] * fro
            out[w] += vals
            wsum[w] += ok.astype(np.float64)

    return out / np.maximum(wsum, 1e-12)


def bf_pw(
    rfd: dict,
    xg: np.ndarray,
    zg: np.ndarray,
    cfg: dict,
    progressive_counts: list[int] | None = None,
):
    """Multi-threaded vectorized Delay-and-Sum beamformer for plane waves."""
    X, Z = np.meshgrid(xg.astype(np.float32), zg.astype(np.float32))
    nz, nx = X.shape
    angles = rfd["angles"]
    w_ang = rfd["w"].astype(np.float32)
    K = len(angles)
    c = np.float32(cfg["c"])
    fs = np.float32(cfg["fsb"])
    tlag = np.float32(cfg["tlag"])
    Fnum = np.float32(cfg["Fnum"])
    xel = cfg["xel"].astype(np.float32)
    act_idx = np.where(cfg["active"])[0]

    nt_max = max(rf.shape[0] for rf in rfd["rf"])
    RF = np.zeros((cfg["Nel"], K, nt_max), dtype=np.float32)
    for k, rf in enumerate(rfd["rf"]):
        RF[:, k, : rf.shape[0]] = rf.T

    ttx_all = np.empty((K, nz, nx), dtype=np.float32)
    for k, ang in enumerate(angles):
        xref = xel[act_idx[int(np.argmin(xel[act_idx] * np.sin(ang)))]]
        ttx_all[k] = (
            ((X - xref) * np.float32(np.sin(ang)) + Z * np.float32(np.cos(ang))) / c
            + tlag
            - np.float32(rfd["t0"][k])
        )

    half = Z / (np.float32(2.0) * Fnum)
    k_off = (np.arange(K, dtype=np.int32) * nt_max)[:, None]

    if progressive_counts is not None:
        order = np.argsort(np.abs(angles))
        prog_counts_valid = sorted({min(K, max(1, int(n))) for n in progressive_counts})
        W_list = []
        for n in prog_counts_valid:
            sel = np.zeros(K, dtype=np.float32)
            sel[order[:n]] = w_ang[order[:n]]
            W_list.append(sel)
        W_mat = np.stack(W_list, axis=0)
        W_sums = np.sum(W_mat, axis=1)
    else:
        W_mat = w_ang[None, :]
        W_sums = np.array([np.sum(w_ang)], dtype=np.float32)
        prog_counts_valid = [K]

    P = W_mat.shape[0]

    def _proc_elements(e_list):
        acc_local = np.zeros((P, nz, nx), dtype=np.float32)
        wsum_local = np.zeros((nz, nx), dtype=np.float32)
        for e in e_list:
            xe = xel[e]
            mask = np.abs(X - xe) <= half
            if not np.any(mask):
                continue
            wsum_local[mask] += 1.0
            Xm = X[mask]
            Zm = Z[mask]
            trx_m = np.hypot(Xm - xe, Zm) / c
            idx = (ttx_all[:, mask] + trx_m[None, :]) * fs
            i0 = np.floor(idx).astype(np.int32)
            fr = idx - i0
            ok = (i0 >= 0) & (i0 < nt_max - 1)
            i0c = np.clip(i0, 0, nt_max - 2)
            flat = RF[e].ravel()
            fidx = k_off + i0c
            val = (flat[fidx] * (np.float32(1.0) - fr) + flat[fidx + 1] * fr) * ok
            acc_local[:, mask] += W_mat @ val
        return acc_local, wsum_local

    n_workers = cfg.get("n_workers", 4)
    chunks = np.array_split(act_idx, n_workers)
    with ThreadPoolExecutor(max_workers=n_workers) as ex:
        parts = list(ex.map(_proc_elements, chunks))

    acc = sum(p[0] for p in parts)
    wsum = np.maximum(sum(p[1] for p in parts), np.float32(1e-12))

    if progressive_counts is None:
        return (acc[0] / (wsum * W_sums[0])).astype(np.float64)

    snaps = {}
    for p_i, n in enumerate(prog_counts_valid):
        snaps[n] = (acc[p_i] / (wsum * W_sums[p_i])).astype(np.float64)
    return snaps[prog_counts_valid[-1]], snaps


def bf_focused(rfd: dict, cfg: dict, zg_override: np.ndarray | None = None) -> np.ndarray:
    zg = cfg["zg"] if zg_override is None else zg_override
    xl_arr = rfd["xl"]
    zf = rfd["zf"]
    img = np.zeros((len(zg), len(xl_arr)), dtype=np.float64)
    edges = np.concatenate(([-np.inf], 0.5 * (zf[:-1] + zf[1:]), [np.inf]))
    for f in range(len(zf)):
        zone = (zg >= edges[f]) & (zg < edges[f + 1])
        if not np.any(zone):
            continue
        zv = zg[zone]
        for l_idx, xl in enumerate(xl_arr):
            xv = np.full_like(zv, xl)
            img[zone, l_idx] = bf_one(
                rfd["rf"][f][l_idx],
                float(rfd["t0"][f, l_idx]),
                0.0,
                float(rfd["txoff"][f, l_idx]),
                xv,
                zv,
                cfg,
            )
    return img


def run_scenario(
    s: int, ph: dict, cfg: dict, progress_cb=None, progressive_counts: list[int] | None = None
) -> dict:
    """Run one scenario (S1–S7) on a given phantom using PyMUST."""
    t_start = time.perf_counter()
    is_spk = ph["name"] == "speckle"

    if s == 1:
        mode, angles = "pw", np.array([0.0])
    elif s == 2:
        mode, zf = "foc", cfg["focus"]["mono"]
    elif s == 3:
        mode, zf = "foc", cfg["focus"]["four"]
    elif s == 4:
        mode, zf = "foc", cfg["focus"]["twelve"]
    elif s in (5, 6, 7):
        mode, angles = "pw", cfg["ang"][s]
    else:
        raise ValueError("Scenario s must be 1..7")

    progressive_bmode = None
    if mode == "pw":
        rfd = acquire_pw(ph, angles, cfg, progress_cb=progress_cb)
        fr = cfg["prf"] / len(angles)
        if is_spk:
            rfi = None
        elif progressive_counts is not None and len(angles) > 1:
            rfi, snaps_rf = bf_pw(rfd, cfg["xg"], cfg["zg"], cfg, progressive_counts=progressive_counts)
            progressive_bmode = {}
            for n_k, rf_k in snaps_rf.items():
                env_k = np.abs(hilbert(rf_k, axis=0))
                bm_k = 20.0 * np.log10(env_k / (np.max(env_k) + 1e-15) + 1e-15)
                progressive_bmode[n_k] = {"env": env_k, "bmode": bm_k, "frame_rate": cfg["prf"] / n_k}
        else:
            rfi = bf_pw(rfd, cfg["xg"], cfg["zg"], cfg)
    else:
        line_idx = np.where(np.abs(cfg["xg"]) <= cfg["roi_x"])[0] if is_spk else np.arange(len(cfg["xg"]))
        rfd = acquire_focused(ph, zf, cfg, line_idx=line_idx, progress_cb=progress_cb)
        fr = cfg["prf"] / (cfg["n_lines_paper"] * len(zf))
        rfi = None if is_spk else bf_focused(rfd, cfg)

    out = {
        "scenario": s,
        "name": SCENARIO_NAMES[s],
        "frame_rate": float(fr),
        "runtime_s": float(time.perf_counter() - t_start),
        "ph": ph,
        "rfdata": rfd,
        "xg": cfg["xg"].copy(),
        "zg": cfg["zg"].copy(),
        "progressive": progressive_bmode,
    }

    if is_spk:
        out["rf"] = None
        out["env"] = None
        out["bmode"] = None
    else:
        env = np.abs(hilbert(rfi, axis=0))
        out["rf"] = rfi
        out["env"] = env
        out["bmode"] = 20.0 * np.log10(env / (np.max(env) + 1e-15) + 1e-15)
    return out


def run_points(s: int, ph: dict, cfg: dict, progress_cb=None) -> dict:
    """Simulate each isolated point target individually for exact Eq. (24) PSF metrics."""
    t_start = time.perf_counter()
    np_pts = len(ph["pts"])
    env_each = []
    rf_sum = np.zeros((len(cfg["zg"]), len(cfg["xg"])), dtype=np.float64)
    fr = 0.0
    win_z = cfg["psf_half_win"] + 1.5e-3

    for k in range(np_pts):
        zp_k = ph["pts"][k, 1]
        z_mask = np.abs(cfg["zg"] - zp_k) <= win_z
        cfg_k = dict(cfg)
        cfg_k["zg"] = cfg["zg"][z_mask]

        pk = {
            "name": "points",
            "pts": ph["pts"][k : k + 1],
            "x": ph["x"][k : k + 1],
            "z": ph["z"][k : k + 1],
            "amp": ph["amp"][k : k + 1],
            "zone_sel": False,
        }
        o = run_scenario(s, pk, cfg_k)
        full_rf = np.zeros_like(rf_sum)
        full_rf[z_mask, :] = o["rf"]
        full_env = np.zeros_like(rf_sum)
        full_env[z_mask, :] = o["env"]

        env_each.append(full_env)
        rf_sum += full_rf
        fr = o["frame_rate"]
        if progress_cb is not None:
            progress_cb((k + 1) / np_pts)

    env = np.abs(hilbert(rf_sum, axis=0))
    return {
        "scenario": s,
        "name": SCENARIO_NAMES[s],
        "frame_rate": float(fr),
        "runtime_s": float(time.perf_counter() - t_start),
        "ph": ph,
        "env_each": env_each,
        "rf": rf_sum,
        "env": env,
        "bmode": 20.0 * np.log10(env / (np.max(env) + 1e-15) + 1e-15),
        "xg": cfg["xg"].copy(),
        "zg": cfg["zg"].copy(),
    }


# ---------------------------------------------------------------------------
# Quantitative Metrics (Montaldo et al., 2009)
# ---------------------------------------------------------------------------
def contrast_metrics(env: np.ndarray, ph: dict, xg: np.ndarray, zg: np.ndarray, do_cnr: bool = False) -> np.ndarray:
    X, Z = np.meshgrid(xg, zg)
    vals = np.zeros(len(ph["inc"]), dtype=float)
    for k, ((cx, cz), r) in enumerate(zip(ph["inc"], ph["r"])):
        d = np.hypot(X - cx, Z - cz)
        inside = d < 0.6 * r
        bg = (d > 1.5 * r) & (d < 2.5 * r)
        mi = float(np.mean(env[inside]))
        mb = float(np.mean(env[bg]))
        if do_cnr:
            si = float(np.std(env[inside]))
            sb = float(np.std(env[bg]))
            vals[k] = abs(mb - mi) / np.sqrt(si ** 2 + sb ** 2 + 1e-15)
        else:
            vals[k] = 20.0 * np.log10((mi + 1e-15) / (mb + 1e-15))
    return vals


def psf_contrast(env_each: list[np.ndarray], ph: dict, xg: np.ndarray, zg: np.ndarray, cfg: dict):
    """Paper Eq. (24): ratio of PSF energy outside 5-lambda circle to total PSF energy."""
    X, Z = np.meshgrid(xg, zg)
    zp = ph["pts"][:, 1]
    xp = ph["pts"][:, 0]
    R = 2.5 * cfg["lambda"]
    pc = np.full(len(zp), np.nan)
    for k in range(len(zp)):
        win = np.abs(Z - zp[k]) < cfg["psf_half_win"]
        d = np.hypot(X - xp[k], Z - zp[k])
        e_norm = env_each[k] / (np.max(env_each[k]) + 1e-15)
        h2 = e_norm ** 2
        tot_e = float(np.sum(h2[win]))
        out_e = float(np.sum(h2[win & (d > R)]))
        pc[k] = 10.0 * np.log10(max(out_e / max(tot_e, 1e-15), 1e-15))
    return pc, zp


def _interp_cross(x: np.ndarray, p: np.ndarray, ip: int, direction: int, level: float = -10.0) -> float:
    i = ip
    while 0 <= i + direction < len(p):
        if p[i + direction] <= level:
            p0, p1 = p[i], p[i + direction]
            x0, x1 = x[i], x[i + direction]
            if abs(p1 - p0) < 1e-12:
                return float(x1)
            return float(x0 + (level - p0) * (x1 - x0) / (p1 - p0))
        i += direction
    return np.nan


def lateral_width(env_each: list[np.ndarray], ph: dict, xg: np.ndarray, zg: np.ndarray):
    zp = ph["pts"][:, 1]
    w = np.full(len(zp), np.nan)
    for k in range(len(zp)):
        rows = np.abs(zg - zp[k]) < 2e-3
        prof = np.max(env_each[k][rows, :], axis=0)
        prof_db = 20.0 * np.log10(prof / (np.max(prof) + 1e-15) + 1e-15)
        ip = int(np.argmax(prof_db))
        xl = _interp_cross(xg, prof_db, ip, -1)
        xr = _interp_cross(xg, prof_db, ip, +1)
        w[k] = xr - xl
    return w, zp


def channel_rms(rfd: dict) -> float:
    arr = np.asarray(rfd["rf"][0], dtype=np.float64)
    return float(np.sqrt(np.mean(arr ** 2)))


def snr_metric(rfd: dict, sigma: float, cfg: dict):
    """K noisy repetitions of the homogeneous speckle phantom (Paper Fig. 9)."""
    K = cfg["n_rep"]
    zg = cfg["zg"][(cfg["zg"] >= cfg["roi_z"][0]) & (cfg["zg"] <= cfg["roi_z"][1])]
    xg = cfg["xg"][np.abs(cfg["xg"]) <= cfg["roi_x"]]
    rng = np.random.default_rng(cfg["seed"] + 100)

    imgs = np.zeros((len(zg), len(xg), K), dtype=np.float64)
    for k in range(K):
        if rfd["kind"] == "pw":
            r_noisy = dict(rfd)
            r_noisy["rf"] = [
                rf + (sigma * rng.standard_normal(rf.shape)).astype(np.float32)
                for rf in rfd["rf"]
            ]
            rfi = bf_pw(r_noisy, xg, zg, cfg)
        else:
            r_noisy = dict(rfd)
            r_noisy["rf"] = [
                [
                    rf + (sigma * rng.standard_normal(rf.shape)).astype(np.float32)
                    for rf in row
                ]
                for row in rfd["rf"]
            ]
            rfi = bf_focused(r_noisy, cfg, zg_override=zg)
        imgs[:, :, k] = np.abs(hilbert(rfi, axis=0))

    mu = np.mean(imgs, axis=2)
    sd = np.std(imgs, axis=2, ddof=1)
    snr_total = float(20.0 * np.log10(np.mean(mu) / (np.mean(sd) + 1e-15)))

    raw_curve = 20.0 * np.log10(np.mean(mu, axis=1) / (np.mean(sd, axis=1) + 1e-15))
    win = min(21, len(raw_curve))
    kernel = np.ones(win) / win
    snr_z = np.convolve(raw_curve, kernel, mode="same")
    return snr_total, snr_z, zg


# ---------------------------------------------------------------------------
# Transient Elastography (Paper Sec. IV, Figs. 13–15 — Pure PyMUST)
# ---------------------------------------------------------------------------
def run_elastography(
    n_angles: int,
    cfg: dict,
    c_shear: float = 2.5,
    f_shear: float = 200.0,
    peak_disp_um: float = 12.0,
    t_total_ms: float = 8.0,
    noise_db: float = 25.0,
    progress_cb=None,
) -> dict:
    """
    Simulate a propagating planar shear wave in a heterogeneous phantom (Paper Figs. 13–15)
    using pure PyMUST with physically consistent, non-overlapping frame timing from PRF = 10 kHz:
      - tx_duration = n_angles / PRF (0.1 ms for 1 ang, 0.3 ms for 3, 0.5 ms for 5, 1.0 ms for 10)
      - stride = max(1, ceil(0.5 ms / tx_duration)) so dt_frame = stride * tx_duration >= tx_duration
        * 5 angles -> exact 0.5 ms (2000 Hz, Paper Fig. 13)
        * 10 angles -> exact 1.0 ms (1000 Hz, Paper Fig. 15)
        * 1 & 3 angles -> exact physical Tx timing (0.1 & 0.3 ms) sampled every 0.5 / 0.6 ms
    """
    cfg_e = dict(cfg)
    cfg_e["xg"] = np.arange(-9e-3, 9e-3 + 1e-12, cfg["lambda"] * 0.75)
    cfg_e["zg"] = np.arange(18e-3, 48e-3 + 1e-12, cfg["lambda"] / 6.0)
    cfg_e["density"] = max(cfg["density"], 3.0)
    ph0 = make_phantom("elastography", cfg_e)
    keep_z = (ph0["z"] >= 15e-3) & (ph0["z"] <= 51e-3)
    ph0["x"] = ph0["x"][keep_z]
    ph0["z"] = ph0["z"][keep_z]
    ph0["amp"] = ph0["amp"][keep_z]

    # Steering angles separated by 1.5 deg (Paper Fig. 15)
    if n_angles == 1:
        angles = np.array([0.0])
    else:
        angles = (np.arange(n_angles) - (n_angles - 1) / 2.0) * 1.5 * np.pi / 180.0

    # Exact Fig. 13 physical chronology (PRF = 10 kHz)
    prf_elasto = 10e3
    dt_tx = 1.0 / prf_elasto              # 0.1 ms per plane-wave emission
    tx_duration = n_angles * dt_tx        # 0.1, 0.3, 0.5, or 1.0 ms per compounded frame
    frame_rate_hz = prf_elasto / n_angles # 10000, 3333.3, 2000, or 1000 Hz

    # Non-overlapping physical sampling interval covering t_total_ms
    stride = max(1, int(np.ceil(0.5e-3 / tx_duration)))
    dt_frame = stride * tx_duration
    t_total = max(t_total_ms * 1e-3, 8.0 * dt_frame)
    n_frames = max(9, int(np.floor(t_total / dt_frame)) + 1)

    x_push = 6.5e-3  # push beam inside right hyperechogenic zone (Paper Fig. 14/15)
    peak_disp = peak_disp_um * 1e-6

    # Calibrate electronic noise using PyMUST reference shot
    d0 = np.zeros(cfg_e["Nel"], dtype=float)
    rf_ref, _ = simulate_rf(
        ph0["x"], ph0["z"], ph0["amp"], d0, cfg_e["active"].astype(float), cfg_e, use_parpool=True
    )
    sigma_noise = float(np.sqrt(np.mean(rf_ref.astype(np.float64) ** 2))) * (10.0 ** (-(noise_db + 10.0) / 20.0))
    rng = np.random.default_rng(cfg_e["seed"] + 400 + n_angles)

    rf_frames = []
    bmode_frames = []
    times_ms = np.arange(n_frames) * dt_frame * 1e3
    sigma_sw = 0.38 / f_shear

    # Precompute steering delays for each angle
    angle_delays = []
    for ang in angles:
        d = cfg_e["xel"] * np.sin(ang) / cfg_e["c"]
        d = d - np.min(d[cfg_e["active"]])
        d[~cfg_e["active"]] = 0.0
        angle_delays.append(d)

    for fr_i in range(n_frames):
        t_frame_start = fr_i * dt_frame

        def _sim_angle(a_i):
            t_now = t_frame_start + a_i * dt_tx
            dist = np.abs(ph0["x"] - x_push)
            tau = t_now - dist / c_shear
            u_z = peak_disp * np.exp(-0.5 * ((tau - 0.8 * sigma_sw) / sigma_sw) ** 2) * np.sin(
                2.0 * np.pi * f_shear * (tau - 0.8 * sigma_sw)
            )
            z_t = ph0["z"] + u_z
            rf, t0 = simulate_rf(
                ph0["x"],
                z_t,
                ph0["amp"],
                angle_delays[a_i],
                cfg_e["active"].astype(float),
                cfg_e,
                use_parpool=(n_angles == 1),
            )
            return a_i, rf, t0

        if n_angles > 1:
            with ThreadPoolExecutor(max_workers=min(cfg_e.get("n_workers", 4), n_angles)) as ex:
                res_list = list(ex.map(_sim_angle, range(n_angles)))
        else:
            res_list = [_sim_angle(0)]

        rfs_frame = []
        t0s_frame = []
        for _, rf, t0 in sorted(res_list, key=lambda x: x[0]):
            if sigma_noise > 0:
                rf = rf + (sigma_noise * rng.standard_normal(rf.shape)).astype(np.float32)
            rfs_frame.append(rf)
            t0s_frame.append(t0)

        rfd = {
            "kind": "pw",
            "angles": angles,
            "w": angle_weights(angles, cfg_e),
            "rf": rfs_frame,
            "t0": np.array(t0s_frame),
        }
        rfi = bf_pw(rfd, cfg_e["xg"], cfg_e["zg"], cfg_e)
        rf_frames.append(rfi)
        env_i = np.abs(hilbert(rfi, axis=0))
        bmode_frames.append(20.0 * np.log10(env_i / (np.max(env_i) + 1e-15) + 1e-15))

        if progress_cb is not None:
            progress_cb((fr_i + 1) / n_frames)

    rf_stack = np.stack(rf_frames, axis=0)  # (n_frames, nz, nx)

    # Axial displacement via Kasai autocorrelation (analytic IQ phase) with 2D speckle smoothing
    iq = hilbert(rf_stack, axis=1)
    conj_step = iq[1:] * np.conj(iq[:-1])
    dz_e = cfg_e["zg"][1] - cfg_e["zg"][0]
    win_z = max(7, int(round(3.5 * cfg_e["lambda"] / dz_e)))
    kz = np.ones(win_z, dtype=np.float64) / win_z
    sm_re = np.apply_along_axis(lambda v: np.convolve(v, kz, mode="same"), 1, np.real(conj_step))
    sm_im = np.apply_along_axis(lambda v: np.convolve(v, kz, mode="same"), 1, np.imag(conj_step))
    kx = np.array([0.25, 0.5, 0.25], dtype=np.float64)
    sm_re = np.apply_along_axis(lambda v: np.convolve(v, kx, mode="same"), 2, sm_re)
    sm_im = np.apply_along_axis(lambda v: np.convolve(v, kx, mode="same"), 2, sm_im)
    dphi_step = np.arctan2(sm_im, sm_re)
    disp_step_um = (dphi_step * cfg_e["c"] / (4.0 * np.pi * cfg_e["f0"])) * 1e6
    disp_um = np.cumsum(disp_step_um, axis=0)

    # Time-of-flight (TOF) local shear speed map in hypoechogenic zone (x < 1.0 mm)
    # Choose lateral TOF baseline >= 1.2 * c_shear * dt_frame so lag >= 1 frame even at 10 angles (1.0 ms)!
    dx_grid = cfg_e["xg"][1] - cfg_e["xg"][0]
    target_dx_tof = max(3.0e-3, 1.35 * c_shear * dt_frame)
    step_cols = max(4, int(round(target_dx_tof / dx_grid)))
    dx_tof = step_cols * dx_grid

    hypo_cols = np.where((cfg_e["xg"] >= -8.0e-3) & (cfg_e["xg"] <= 1.0e-3))[0]
    speed_map = np.full((len(cfg_e["zg"]), len(cfg_e["xg"])), np.nan)

    T_len = disp_step_um.shape[0]
    lags = np.arange(-(T_len - 1), T_len)

    for col in hypo_cols:
        if col + step_cols >= len(cfg_e["xg"]):
            continue
        for rz in range(len(cfg_e["zg"])):
            s1 = disp_step_um[:, rz, col + step_cols]  # closer to push source
            s2 = disp_step_um[:, rz, col]              # further from push source
            s1 = s1 - np.mean(s1)
            s2 = s2 - np.mean(s2)
            n1 = np.linalg.norm(s1)
            n2 = np.linalg.norm(s2)
            if n1 < 1e-3 or n2 < 1e-3:
                continue
            corr = np.correlate(s2, s1, mode="full") / (n1 * n2 + 1e-12)
            pos_mask = (lags >= 1) & (lags <= T_len - 2)
            pos_idx = np.where(pos_mask)[0]
            if len(pos_idx) == 0:
                continue
            best_local = int(np.argmax(corr[pos_idx]))
            best_idx = pos_idx[best_local]
            peak_corr = float(corr[best_idx])

            if peak_corr > 0.55:
                lag_est = float(lags[best_idx])
                if 0 < best_idx < len(corr) - 1:
                    y_l, y_c, y_r = corr[best_idx - 1], corr[best_idx], corr[best_idx + 1]
                    denom = y_l - 2.0 * y_c + y_r
                    if abs(denom) > 1e-9:
                        lag_est += 0.5 * (y_l - y_r) / denom
                if lag_est > 0.35:
                    est_c = dx_tof / (lag_est * dt_frame)
                    if 0.8 <= est_c <= 4.5:
                        speed_map[rz, col] = est_c

    valid_hypo = speed_map[:, hypo_cols]
    failed_pct = float(100.0 * np.mean(np.isnan(valid_hypo)))
    std_speed = float(np.nanstd(valid_hypo)) if np.any(~np.isnan(valid_hypo)) else np.nan
    mean_speed = float(np.nanmean(valid_hypo)) if np.any(~np.isnan(valid_hypo)) else np.nan
    youngs_kpa = float(3.0 * (mean_speed ** 2)) if not np.isnan(mean_speed) else np.nan

    return {
        "n_angles": n_angles,
        "frame_rate_hz": frame_rate_hz,
        "dt_frame_ms": dt_frame * 1e3,
        "tx_duration_ms": tx_duration * 1e3,
        "stride": stride,
        "bmode": bmode_frames[0],
        "bmode_frames": np.stack(bmode_frames, axis=0),
        "disp_um": disp_um,
        "disp_vel_um": disp_step_um,
        "times_ms": times_ms[1:],
        "speed_map": speed_map,
        "xg": cfg_e["xg"],
        "zg": cfg_e["zg"],
        "failed_pct": failed_pct,
        "mean_speed": mean_speed,
        "std_speed": std_speed,
        "youngs_kpa": youngs_kpa,
        "true_speed": c_shear,
    }
