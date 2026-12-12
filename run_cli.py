"""
run_cli.py — Command-line batch runner (PyMUST port of US_Project_Final.m)
Usage:
    python run_cli.py --mode medium --phantoms points inclusions --scenarios 1 2 5 6 7
    python run_cli.py --mode final --phantoms points inclusions speckle --scenarios 1 2 3 4 5 6 7 --att
"""

import argparse
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import sim_engine as se


def main():
    parser = argparse.ArgumentParser(description="Coherent Plane-Wave Compounding (PyMUST)")
    parser.add_argument("--mode", choices=["quick", "medium", "final"], default="medium")
    parser.add_argument("--phantoms", nargs="+", choices=["points", "inclusions", "speckle"], default=["points", "inclusions"])
    parser.add_argument("--scenarios", nargs="+", type=int, default=[1, 2, 5, 6, 7])
    parser.add_argument("--no-att", action="store_true", help="Disable 0.7 dB/MHz/cm attenuation")
    parser.add_argument("--no-weights", action="store_true", help="Disable Eq. (22) broadband weights")
    parser.add_argument("--noise-db", type=float, default=20.0)
    parser.add_argument("--density", type=float, default=None)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--out", default="us_pymust_batch.npz")
    args = parser.parse_args()

    cfg = se.get_config(
        mode=args.mode,
        use_att=not args.no_att,
        seed=args.seed,
        angle_weights_on=not args.no_weights,
        density=args.density,
    )
    print(f"Engine: {cfg['backend']} | Mode: {args.mode} | Attenuation: {cfg['att_db_cm_mhz']} dB/cm/MHz")
    print(pd.DataFrame(se.frame_rate_table(cfg)).to_string(index=False))

    save_dict = {}
    for ph_name in args.phantoms:
        cfg_p = dict(cfg)
        if ph_name != "points":
            cfg_p["xg"] = cfg["xg"][np.abs(cfg["xg"]) <= cfg["img_half_x"] + 1e-9]
        se.calibrate_tlag(cfg_p)
        ph = se.make_phantom(ph_name, cfg_p)
        print(f"\n=== Phantom: {ph_name} ({len(ph['x'])} scatterers) ===")

        sigma = None
        if ph_name == "speckle":
            rfd_s1 = se.acquire_pw(ph, np.array([0.0]), cfg_p)
            sigma = se.channel_rms(rfd_s1) * (10.0 ** (-args.noise_db / 20.0))

        for s in args.scenarios:
            out = se.run_points(s, ph, cfg_p) if ph_name == "points" else se.run_scenario(s, ph, cfg_p)
            print(f"  {out['name']:<12s} done in {out['runtime_s']:6.2f} s  ({out['frame_rate']:7.1f} Hz)")
            if ph_name == "inclusions":
                cr = se.contrast_metrics(out["env"], ph, out["xg"], out["zg"], False)
                sm = ph["r"] < 3.0 * cfg["lambda"]
                print(f"      CR small(5λ)={np.mean(cr[sm]):.1f} dB | large(8λ)={np.mean(cr[~sm]):.1f} dB")
            elif ph_name == "points":
                w, _ = se.lateral_width(out["env_each"], ph, out["xg"], out["zg"])
                pc, _ = se.psf_contrast(out["env_each"], ph, out["xg"], out["zg"], cfg_p)
                print(f"      Lateral(-10dB)={np.nanmean(w)*1e3:.2f} mm | PSF contrast={np.nanmean(pc):.1f} dB")
            elif ph_name == "speckle" and sigma is not None:
                snr_tot, snr_z, zr = se.snr_metric(out["rfdata"], sigma, cfg_p)
                print(f"      SNR abs={snr_tot:.1f} dB")
                save_dict[f"speckle_S{s}_snr_abs"] = np.array([snr_tot])
                save_dict[f"speckle_S{s}_snr_z"] = snr_z
                save_dict[f"speckle_S{s}_zr"] = zr

            if out.get("bmode") is not None:
                save_dict[f"{ph_name}_S{s}_bmode"] = out["bmode"]
                save_dict[f"{ph_name}_S{s}_env"] = out["env"]
                save_dict[f"{ph_name}_S{s}_xg"] = out["xg"]
                save_dict[f"{ph_name}_S{s}_zg"] = out["zg"]
                save_dict[f"{ph_name}_S{s}_fr"] = np.array([out["frame_rate"]])

    np.savez_compressed(args.out, **save_dict)
    print(f"\nSaved batch results to: {args.out}")


if __name__ == "__main__":
    main()
