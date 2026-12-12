"""
export_static_data.py — Offline PyMUST Static Dataset Exporter for Vercel Deployment
Runs real PyMUST (pymust.simus) offline once to generate compact JSON bundles in:
    frontend/public/data/

Outputs:
  - 12 B-Mode / Quantitative Metrics files:
        {points|inclusions|speckle}_att{0|1}_w{0|1}.json
    (Smart optimization: runs PyMUST RF simulation ONCE per (phantom, att) and
     beamforms both w1 (Eq. 22 broadband) and w0 (equal weights) from the same RF!)
  - Transient Elastography files (angles = [1, 3, 5, 10]):
        elasto_att{0|1}_c{speed}_f{freq}.json
  - manifest.json listing every available dataset and preset for the React UI.

Usage:
    python export_static_data.py --mode quick
    python export_static_data.py --mode medium --elasto-grid full
"""

from __future__ import annotations
import argparse
import datetime
import json
import os
import time
import numpy as np
from scipy.signal import hilbert

import sim_engine as se
from server import _encode_f32, _downsample_z, _clean_float, _clean_list

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(BASE_DIR, "frontend", "public", "data")

ALL_SCENARIOS = [1, 2, 3, 4, 5, 6, 7]
PROG_COUNTS = [1, 3, 5, 9, 12, 21, 35, 45, 71]
ELASTO_ANGLES = [1, 3, 5, 10]


def _save_json(path: str, data: dict):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, separators=(",", ":"))
    kb = os.path.getsize(path) / 1024.0
    print(f"    -> saved {os.path.basename(path)} ({kb:.1f} KB)")


def _package_scenario_output(phantom: str, s: int, o: dict, ph: dict, cfg: dict, sigma: float | None = None):
    """Format one scenario output identically to server.py /api/run_scenarios."""
    item = {
        "scenario": s,
        "name": o["name"],
        "frame_rate": round(float(o["frame_rate"]), 1),
        "runtime_s": round(float(o["runtime_s"]), 2),
        "xg_mm": [round(float(x * 1e3), 3) for x in o["xg"]],
        "zg_mm": [round(float(z * 1e3), 3) for z in o["zg"]],
    }

    if o.get("bmode") is not None:
        item["bmode"] = _encode_f32(_downsample_z(o["bmode"], 320))

    progressive_payload = None

    if phantom == "inclusions":
        cr = se.contrast_metrics(o["env"], ph, o["xg"], o["zg"], False)
        cnr = se.contrast_metrics(o["env"], ph, o["xg"], o["zg"], True)
        sm = ph["r"] < 3.0 * cfg["lambda"]
        lg = ~sm
        item["metrics"] = {
            "depths_mm": _clean_list(ph["inc"][sm, 1] * 1e3),
            "cr_small": _clean_list(cr[sm]),
            "cr_large": _clean_list(cr[lg]),
            "cnr_small": _clean_list(cnr[sm]),
            "cnr_large": _clean_list(cnr[lg]),
            "mean_cr_small": _clean_float(np.mean(cr[sm])),
            "mean_cr_large": _clean_float(np.mean(cr[lg])),
            "mean_cnr_small": _clean_float(np.mean(cnr[sm])),
            "mean_cnr_large": _clean_float(np.mean(cnr[lg])),
        }
        if o.get("progressive"):
            progressive_payload = []
            for nk in sorted(o["progressive"].keys()):
                snap = o["progressive"][nk]
                cr_k = se.contrast_metrics(snap["env"], ph, o["xg"], o["zg"], False)
                progressive_payload.append(
                    {
                        "n_angles": int(nk),
                        "frame_rate": round(float(snap["frame_rate"]), 1),
                        "cr_small": _clean_float(np.mean(cr_k[sm])),
                        "cr_large": _clean_float(np.mean(cr_k[lg])),
                        "bmode": _encode_f32(_downsample_z(snap["bmode"], 320)),
                    }
                )

    elif phantom == "points":
        w, zp = se.lateral_width(o["env_each"], ph, o["xg"], o["zg"])
        pc, _ = se.psf_contrast(o["env_each"], ph, o["xg"], o["zg"], cfg)
        kp = int(np.argmin(np.abs(ph["pts"][:, 1] - 37e-3)))
        rows_z = np.abs(o["zg"] - ph["pts"][kp, 1]) < 2e-3
        prof = np.max(o["env_each"][kp][rows_z, :], axis=0)
        prof_db = 20.0 * np.log10(prof / (np.max(prof) + 1e-15) + 1e-15)
        item["metrics"] = {
            "depths_mm": _clean_list(zp * 1e3),
            "lat_mm": _clean_list(w * 1e3),
            "psf_contrast_db": _clean_list(pc),
            "mean_lat_mm": _clean_float(np.nanmean(w) * 1e3),
            "mean_psf_db": _clean_float(np.nanmean(pc)),
            "profile_x_mm": _clean_list((o["xg"] - ph["pts"][kp, 0]) * 1e3),
            "profile_db": _clean_list(np.clip(prof_db, -55.0, 0.0)),
        }

    elif phantom == "speckle" and sigma is not None:
        snr_tot, snr_z, zr = se.snr_metric(o["rfdata"], sigma, cfg)
        step = max(1, len(zr) // 60)
        item["metrics"] = {
            "snr_abs": _clean_float(snr_tot),
            "depths_mm": _clean_list(zr[::step] * 1e3),
            "snr_z": _clean_list(snr_z[::step]),
        }

    return item, progressive_payload


def _rebeamform_pw(o: dict, cfg_w: dict, progressive_counts: list[int] | None = None) -> dict:
    """Re-beamform already-simulated PyMUST RF data with different angle weights (w1 vs w0)."""
    rfd = dict(o["rfdata"])
    rfd["w"] = se.angle_weights(rfd["angles"], cfg_w)
    out = dict(o)
    out["rfdata"] = rfd

    if o["ph"]["name"] == "speckle":
        return out

    if progressive_counts is not None and len(rfd["angles"]) > 1:
        rfi, snaps_rf = se.bf_pw(rfd, cfg_w["xg"], cfg_w["zg"], cfg_w, progressive_counts=progressive_counts)
        prog_bm = {}
        for nk, rf_k in snaps_rf.items():
            env_k = np.abs(hilbert(rf_k, axis=0))
            bm_k = 20.0 * np.log10(env_k / (np.max(env_k) + 1e-15) + 1e-15)
            prog_bm[nk] = {"env": env_k, "bmode": bm_k, "frame_rate": cfg_w["prf"] / nk}
        out["progressive"] = prog_bm
    else:
        rfi = se.bf_pw(rfd, cfg_w["xg"], cfg_w["zg"], cfg_w)

    env = np.abs(hilbert(rfi, axis=0))
    out["rf"] = rfi
    out["env"] = env
    out["bmode"] = 20.0 * np.log10(env / (np.max(env) + 1e-15) + 1e-15)
    return out


def export_bmode_pair(phantom: str, use_att: bool, mode: str, density: float | None, seed: int, noise_db: float, force: bool):
    """Export both w1 (Eq. 22) and w0 (equal) JSON files for a (phantom, use_att) pair."""
    att_tag = 1 if use_att else 0
    f_w1 = os.path.join(OUT_DIR, f"{phantom}_att{att_tag}_w1.json")
    f_w0 = os.path.join(OUT_DIR, f"{phantom}_att{att_tag}_w0.json")

    if not force and os.path.exists(f_w1) and os.path.exists(f_w0):
        print(f"[SKIP] {phantom} att={att_tag} (already exported)")
        return [os.path.basename(f_w1), os.path.basename(f_w0)]

    print(f"\n=== Exporting {phantom} | use_att={use_att} (w1 & w0) ===")
    cfg_w1 = se.get_config(mode=mode, use_att=use_att, seed=seed, angle_weights_on=True, density=density)
    cfg_w0 = se.get_config(mode=mode, use_att=use_att, seed=seed, angle_weights_on=False, density=density)
    if phantom != "points":
        mask_x = np.abs(cfg_w1["xg"]) <= cfg_w1["img_half_x"] + 1e-9
        cfg_w1["xg"] = cfg_w1["xg"][mask_x]
        cfg_w0["xg"] = cfg_w0["xg"][mask_x]

    tlag = se.calibrate_tlag(cfg_w1)
    cfg_w0["tlag"] = tlag
    ph = se.make_phantom(phantom, cfg_w1)
    print(f"  Phantom scatterers: {len(ph['x'])} | tlag = {tlag*1e6:.3f} us")

    sigma = None
    if phantom == "speckle":
        rfd_s1 = se.acquire_pw(ph, np.array([0.0]), cfg_w1)
        sigma = se.channel_rms(rfd_s1) * (10.0 ** (-noise_db / 20.0))

    sc_w1, sc_w0 = {}, {}
    prog_w1, prog_w0 = None, None

    for s in ALL_SCENARIOS:
        t0 = time.perf_counter()
        if phantom == "points":
            # For points, run_points is very fast (~0.03s/shot); run both w1 & w0 cleanly
            o1 = se.run_points(s, ph, cfg_w1)
            item1, _ = _package_scenario_output(phantom, s, o1, ph, cfg_w1)
            sc_w1[str(s)] = item1

            if s in (5, 6, 7):
                o0 = se.run_points(s, ph, cfg_w0)
                item0, _ = _package_scenario_output(phantom, s, o0, ph, cfg_w0)
                sc_w0[str(s)] = item0
            else:
                sc_w0[str(s)] = item1
        else:
            use_prog = PROG_COUNTS if (s == 7 and phantom == "inclusions") else None
            o1 = se.run_scenario(s, ph, cfg_w1, progressive_counts=use_prog)
            item1, p1 = _package_scenario_output(phantom, s, o1, ph, cfg_w1, sigma=sigma)
            sc_w1[str(s)] = item1
            if p1 is not None:
                prog_w1 = p1

            if s in (5, 6, 7):
                # Re-beamform same PyMUST RF data with equal weights (zero extra simus time!)
                o0 = _rebeamform_pw(o1, cfg_w0, progressive_counts=use_prog)
                item0, p0 = _package_scenario_output(phantom, s, o0, ph, cfg_w0, sigma=sigma)
                sc_w0[str(s)] = item0
                if p0 is not None:
                    prog_w0 = p0
            else:
                sc_w0[str(s)] = item1

        print(f"  S{s} ({se.SCENARIO_NAMES[s]}) done in {time.perf_counter()-t0:.1f}s")

    for fname, sc_dict, prog_pay, w_flag in [
        (f_w1, sc_w1, prog_w1, True),
        (f_w0, sc_w0, prog_w0, False),
    ]:
        _save_json(
            fname,
            {
                "phantom": phantom,
                "use_att": use_att,
                "angle_weights": w_flag,
                "n_scatterers": int(len(ph["x"])),
                "tlag_us": round(tlag * 1e6, 3),
                "scenarios": sc_dict,
                "progressive": prog_pay,
            },
        )
    return [os.path.basename(f_w1), os.path.basename(f_w0)]


def export_elastography_preset(use_att: bool, c_shear: float, f_shear: float, mode: str, density: float | None, seed: int, force: bool):
    att_tag = 1 if use_att else 0
    c_str = f"{c_shear:.1f}"
    f_int = int(round(f_shear))
    fname = f"elasto_att{att_tag}_c{c_str}_f{f_int}.json"
    fpath = os.path.join(OUT_DIR, fname)

    if not force and os.path.exists(fpath):
        print(f"[SKIP] {fname} (already exported)")
        return {"use_att": use_att, "c_shear": c_shear, "f_shear": f_int, "file": fname}

    print(f"\n=== Exporting Elastography | att={att_tag} | c={c_shear} m/s | f={f_int} Hz ===")
    cfg = se.get_config(mode=mode, use_att=use_att, seed=seed, density=density)
    se.calibrate_tlag(cfg)

    runs = {}
    for na in ELASTO_ANGLES:
        t0 = time.perf_counter()
        re = se.run_elastography(n_angles=na, cfg=cfg, c_shear=c_shear, f_shear=float(f_int), t_total_ms=8.0)
        smap = np.where(np.isnan(re["speed_map"]), -1.0, re["speed_map"])
        mid_z = re["disp_um"].shape[1] // 2
        band = re["disp_um"][:, max(0, mid_z - 4) : mid_z + 5, :]
        wave_1d = np.mean(band, axis=1)

        runs[str(na)] = {
            "n_angles": na,
            "frame_rate_hz": round(float(re["frame_rate_hz"]), 1),
            "dt_frame_ms": round(float(re["dt_frame_ms"]), 2),
            "tx_duration_ms": round(float(re["tx_duration_ms"]), 2),
            "failed_pct": round(float(re["failed_pct"]), 1),
            "mean_speed": _clean_float(re["mean_speed"]),
            "std_speed": _clean_float(re["std_speed"]),
            "youngs_kpa": _clean_float(re["youngs_kpa"]),
            "true_speed": c_shear,
            "xg_mm": [round(float(x * 1e3), 3) for x in re["xg"]],
            "zg_mm": [round(float(z * 1e3), 3) for z in re["zg"]],
            "times_ms": [round(float(t), 2) for t in re["times_ms"]],
            "bmode": _encode_f32(_downsample_z(re["bmode"], 220)),
            "disp_um": _encode_f32(_downsample_z(re["disp_um"], 160)),
            "speed_map": _encode_f32(_downsample_z(smap, 160)),
            "wave_1d": [[round(float(v), 2) for v in row] for row in wave_1d],
        }
        print(
            f"  {na:2d} ang ({time.perf_counter()-t0:.1f}s) | failed={re['failed_pct']:.1f}% | "
            f"mean={re['mean_speed']:.2f} m/s | std={re['std_speed']:.2f}"
        )

    _save_json(
        fpath,
        {
            "use_att": use_att,
            "c_shear": c_shear,
            "f_shear": f_int,
            "runs": runs,
        },
    )
    return {"use_att": use_att, "c_shear": c_shear, "f_shear": f_int, "file": fname}


def main():
    parser = argparse.ArgumentParser(description="Export pure PyMUST static datasets for Vercel")
    parser.add_argument("--mode", choices=["quick", "medium", "final"], default="quick")
    parser.add_argument("--density", type=float, default=None)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--noise-db", type=float, default=20.0)
    parser.add_argument(
        "--elasto-grid",
        choices=["compact", "full"],
        default="compact",
        help="compact: c=[1.5,2.5,4.0]@200Hz + f=[150,300]@2.5m/s; full: all 3x3 combinations",
    )
    parser.add_argument("--force", action="store_true", help="Overwrite existing JSON files")
    args = parser.parse_args()

    os.makedirs(OUT_DIR, exist_ok=True)
    t_all = time.perf_counter()

    # 1. Export all 12 B-Mode / Metrics JSON files
    bmode_files = []
    for ph_name in ["points", "inclusions", "speckle"]:
        for use_att in [True, False]:
            files = export_bmode_pair(
                ph_name, use_att, args.mode, args.density, args.seed, args.noise_db, args.force
            )
            bmode_files.extend(files)

    # 2. Export Elastography presets
    c_speeds = [1.5, 2.5, 4.0]
    f_freqs = [150, 200, 300]
    if args.elasto_grid == "full":
        combos = [(att, c, f) for att in [True, False] for c in c_speeds for f in f_freqs]
    else:
        combos = []
        for att in [True, False]:
            for c in c_speeds:
                combos.append((att, c, 200))
            for f in [150, 300]:
                combos.append((att, 2.5, f))

    elasto_entries = []
    for att, c, f in combos:
        entry = export_elastography_preset(att, c, f, args.mode, args.density, args.seed, args.force)
        elasto_entries.append(entry)

    # 3. Write manifest.json
    cfg_ref = se.get_config(mode=args.mode)
    manifest = {
        "generated_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "engine": "PyMUST (pymust.simus)",
        "mode": args.mode,
        "paper_table_i": se.PAPER_TABLE_I,
        "frame_rate_table": se.frame_rate_table(cfg_ref),
        "scenario_names": {str(k): v for k, v in se.SCENARIO_NAMES.items()},
        "bmode_files": sorted(set(bmode_files)),
        "elasto_presets": elasto_entries,
        "elasto_speeds": sorted({e["c_shear"] for e in elasto_entries}),
        "elasto_freqs": sorted({e["f_shear"] for e in elasto_entries}),
        "defaults": {
            "use_att": True,
            "angle_weights": True,
            "c_shear": 2.5,
            "f_shear": 200,
        },
    }
    _save_json(os.path.join(OUT_DIR, "manifest.json"), manifest)
    print(f"\nALL DONE in {(time.perf_counter() - t_all) / 60.0:.1f} min! Static data ready in: {OUT_DIR}")


if __name__ == "__main__":
    main()
