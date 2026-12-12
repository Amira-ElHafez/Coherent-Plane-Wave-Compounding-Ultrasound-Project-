"""
server.py — Zero-dependency Python HTTP API + Static React Server
Serves the 60 FPS React + HTML5 Canvas Ultrasound Workstation at http://localhost:8000

Run with:
    python server.py
"""

from __future__ import annotations
import base64
import json
import mimetypes
import os
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse
import numpy as np

import sim_engine as se

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DIST_DIR = os.path.join(BASE_DIR, "frontend", "dist")


def _encode_f32(arr: np.ndarray) -> dict:
    """Encode a NumPy array as base64 little-endian float32 + shape for instant JS Float32Array decoding."""
    a = np.ascontiguousarray(arr, dtype="<f4")
    return {
        "shape": list(a.shape),
        "b64": base64.b64encode(a.tobytes()).decode("ascii"),
    }


def _downsample_z(arr: np.ndarray, max_rows: int = 320) -> np.ndarray:
    """Subsample along axial axis (axis 0 for 2D, axis 1 for 3D) for fast 60 FPS browser canvas transfer."""
    if arr.ndim == 2:
        step = max(1, arr.shape[0] // max_rows)
        return arr[::step, :]
    if arr.ndim == 3:
        step = max(1, arr.shape[1] // max_rows)
        return arr[:, ::step, :]
    return arr


def _clean_float(v):
    if v is None or (isinstance(v, float) and (np.isnan(v) or np.isinf(v))):
        return None
    return float(v)


def _clean_list(arr):
    return [_clean_float(float(x)) for x in arr]


def handle_run_scenarios(body: dict) -> dict:
    phantom = body.get("phantom", "inclusions")
    scenarios = [int(s) for s in body.get("scenarios", [1, 5, 7])]
    mode = body.get("mode", "quick")
    use_att = bool(body.get("use_att", True))
    angle_weights = bool(body.get("angle_weights", True))
    density = float(body.get("density", 2.5))
    seed = int(body.get("seed", 1))
    noise_db = float(body.get("noise_db", 20.0))

    cfg = se.get_config(
        mode=mode,
        use_att=use_att,
        seed=seed,
        angle_weights_on=angle_weights,
        density=density,
    )
    if phantom != "points":
        cfg["xg"] = cfg["xg"][np.abs(cfg["xg"]) <= cfg["img_half_x"] + 1e-9]

    tlag = se.calibrate_tlag(cfg)
    ph = se.make_phantom(phantom, cfg)

    sigma = None
    if phantom == "speckle":
        rfd_s1 = se.acquire_pw(ph, np.array([0.0]), cfg)
        sigma = se.channel_rms(rfd_s1) * (10.0 ** (-noise_db / 20.0))

    prog_counts = [1, 3, 5, 9, 12, 21, 35, 45, 71]
    out_scenarios = {}
    progressive_payload = None

    for s in scenarios:
        if phantom == "points":
            o = se.run_points(s, ph, cfg)
        else:
            use_prog = prog_counts if (s == 7 and phantom == "inclusions") else None
            o = se.run_scenario(s, ph, cfg, progressive_counts=use_prog)

        item = {
            "scenario": s,
            "name": o["name"],
            "frame_rate": round(o["frame_rate"], 1),
            "runtime_s": round(o["runtime_s"], 2),
            "xg_mm": [round(float(x * 1e3), 3) for x in o["xg"]],
            "zg_mm": [round(float(z * 1e3), 3) for z in o["zg"]],
        }

        if o.get("bmode") is not None:
            item["bmode"] = _encode_f32(_downsample_z(o["bmode"], 320))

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

        out_scenarios[str(s)] = item

    return {
        "phantom": phantom,
        "n_scatterers": int(len(ph["x"])),
        "tlag_us": round(tlag * 1e6, 3),
        "scenarios": out_scenarios,
        "progressive": progressive_payload,
    }


def handle_run_elastography(body: dict) -> dict:
    angles_list = body.get("angles_list", [5])
    if isinstance(angles_list, int):
        angles_list = [angles_list]
    c_shear = float(body.get("c_shear", 2.5))
    f_shear = float(body.get("f_shear", 200.0))
    t_total_ms = float(body.get("t_total_ms", 8.0))
    mode = body.get("mode", "quick")
    use_att = bool(body.get("use_att", True))
    seed = int(body.get("seed", 1))

    cfg = se.get_config(mode=mode, use_att=use_att, seed=seed)
    se.calibrate_tlag(cfg)

    runs = {}
    for na in angles_list:
        na = int(na)
        re = se.run_elastography(
            n_angles=na,
            cfg=cfg,
            c_shear=c_shear,
            f_shear=f_shear,
            t_total_ms=t_total_ms,
        )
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

    return {"runs": runs}


class UltrasoundHandler(BaseHTTPRequestHandler):
    def log_message(self, format, *args):
        print(f"[API] {self.address_string()} - {format % args}")

    def _send_cors(self):
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")

    def _send_json(self, data: dict, status: int = 200):
        payload = json.dumps(data).encode("utf-8")
        self.send_response(status)
        self._send_cors()
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def do_OPTIONS(self):
        self.send_response(204)
        self._send_cors()
        self.end_headers()

    def do_GET(self):
        parsed = urlparse(self.path)
        path = parsed.path

        if path == "/api/info":
            cfg = se.get_config(mode="quick")
            self._send_json(
                {
                    "has_pymust": se.HAS_PYMUST,
                    "scenario_names": se.SCENARIO_NAMES,
                    "paper_table_i": se.PAPER_TABLE_I,
                    "frame_rate_table": se.frame_rate_table(cfg),
                }
            )
            return

        # Serve static React production build from frontend/dist
        if path == "/" or not os.path.exists(os.path.join(DIST_DIR, path.lstrip("/"))):
            file_path = os.path.join(DIST_DIR, "index.html")
        else:
            file_path = os.path.join(DIST_DIR, path.lstrip("/"))

        if os.path.isfile(file_path):
            ctype, _ = mimetypes.guess_type(file_path)
            with open(file_path, "rb") as f:
                content = f.read()
            self.send_response(200)
            self._send_cors()
            self.send_header("Content-Type", ctype or "application/octet-stream")
            self.send_header("Content-Length", str(len(content)))
            self.end_headers()
            self.wfile.write(content)
        else:
            self._send_json({"error": "Frontend not built yet. Run npm run build in frontend/"}, status=404)

    def do_POST(self):
        parsed = urlparse(self.path)
        length = int(self.headers.get("Content-Length", 0))
        raw = self.rfile.read(length) if length > 0 else b"{}"
        try:
            body = json.loads(raw.decode("utf-8"))
            if parsed.path == "/api/run_scenarios":
                res = handle_run_scenarios(body)
                self._send_json(res)
            elif parsed.path == "/api/run_elastography":
                res = handle_run_elastography(body)
                self._send_json(res)
            else:
                self._send_json({"error": f"Unknown endpoint: {parsed.path}"}, status=404)
        except Exception as e:
            traceback.print_exc()
            self._send_json({"error": str(e)}, status=500)


def main():
    port = int(os.environ.get("PORT", 8000))
    server = ThreadingHTTPServer(("0.0.0.0", port), UltrasoundHandler)
    print(f"\n  Ultrasound Coherent Plane-Wave Workstation running at:")
    print(f"  -> http://localhost:{port}\n")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down server.")
        server.server_close()


if __name__ == "__main__":
    main()
