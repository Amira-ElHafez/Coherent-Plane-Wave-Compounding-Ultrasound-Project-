# Coherent Plane-Wave Compounding & Transient Elastography Workstation

Interactive 60 FPS **React + Vite + HTML5 Canvas** medical ultrasound workstation backed by a Python/PyMUST acoustic simulation engine, implementing **Montaldo et al., IEEE TUFFC (2009)** (*"Coherent Plane-Wave Compounding for Very High Frame Rate Ultrasonography and Transient Elastography"*).

---

## Features

- **100% Pure PyMUST Acoustic Engine (`sim_engine.py`)**
  - Uses **`pymust.simus()`** frequency-domain acoustic physics exclusively (with multi-threaded angle/line parallelism and vectorized Delay-and-Sum beamforming).
- **All 7 Paper Scenarios (S1–S7, Table I):**
  - `S1` Single plane wave (12.5 kHz) · `S2` Monofocus 30 mm (100 Hz) · `S3` 4-Focus (25 Hz) · `S4` 12-Focus optimal (8 Hz)
  - `S5` 12 angles (1 kHz) · `S6` 45 angles (278 Hz) · `S7` 71 angles (176 Hz, $\alpha_i = \arcsin(i\lambda/L)$)
  - Toggleable broadband spatial-spectrum angle weights (**Eq. 22**, $\Delta k = 0.3 k_0$) and tissue attenuation ($0.7\text{ dB/MHz/cm}$).
- **60 FPS Real-Time Clinical Light UI (`frontend/` + `server.py`):**
  - **Tab 1 — B-Mode & Live Compounding:** Live progressive compounding animation (1 → 71 angles, **Fig. 11**), instant angle scrubber, live Dynamic Range & colormap controls, and S1–S7 B-mode gallery (**Fig. 3**).
  - **Tab 2 — Quantitative Metrics & Paper Table I:** Inclusion CR/CNR, Contrast vs. Number of Plane Waves (**Fig. 10**), `-10 dB` Lateral Resolution (**Fig. 6**), PSF Contrast **Eq. 24** (**Fig. 8**), SNR vs. Depth (**Fig. 9**), and **Table I** benchmark.
  - **Tab 3 — Real-Time Shear Wave Elastography (Sec. IV):** 60 FPS propagating planar shear wave in a heterogeneous phantom (+20 dB hyperechogenic vs. hypoechogenic, **Fig. 14**), live deforming tissue mesh, live 1D waveform, 2D local shear speed map (**Fig. 15**), Young's modulus ($E = 3\rho c_s^2$), and 1 vs. 3 vs. 5 angle comparison.
  - **Tab 4 — Instant Demo Mode:** Export and reload full simulation sessions (`.json`) with zero wait time.

---

## Quick Start (One Command — Works Offline)

The React + Vite frontend is pre-built in `frontend/dist/` and served directly by `server.py`.

### 1. Setup Python Environment (first time only)
```powershell
python -m venv venv
.\venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Launch the Workstation
```powershell
.\venv\Scripts\python.exe server.py
```
Open **http://localhost:8000** in your browser.

---

## Frontend Development Mode (Vite Hot Reload)

If you want to edit the React UI with live hot-reloading:

```powershell
# Terminal 1 — Python API backend (port 8000)
.\venv\Scripts\python.exe server.py

# Terminal 2 — Vite dev server (port 5173, proxies /api -> 8000)
cd frontend
npm install
npm run dev
```
Open **http://localhost:5173**. When finished editing, rebuild the offline bundle with `npm run build`.

---

## Frontend-Only Static Deployment (Vercel + Google Sites Embed)

To deploy the full 60 FPS workstation on **Vercel** with zero Python backend online:

1. **Generate all PyMUST static JSON datasets once offline** (supports automatic resume if stopped):
   ```powershell
   .\venv\Scripts\python.exe -u export_static_data.py --mode quick --density 2.0 --elasto-grid compact
   ```
   This populates `frontend/public/data/` with all 12 B-Mode/Metrics JSON files (`{points|inclusions|speckle}_att{0|1}_w{0|1}.json`), the Elastography preset JSONs (`elasto_att{0|1}_c*_f*.json`), and `manifest.json`.
2. **Deploy `frontend/` to Vercel** (Root Directory = `frontend`, Build Command = `npm run build`, Output Directory = `dist`). `frontend/vercel.json` is already configured with `frame-ancestors *` for **Google Sites Full-Page Embed** and fast immutable caching for `/data/*.json`.
3. The React app **auto-detects** Live local mode (`/api/info`) vs. Static mode (`/data/manifest.json`), caches every JSON in memory (0 ms toggle switching), and auto-loads the default dataset immediately on page load.

## CLI Batch Mode (for heavy `final`-mode runs)

```powershell
.\venv\Scripts\python.exe run_cli.py --mode final --phantoms points inclusions speckle --scenarios 1 2 3 4 5 6 7
```

---

## Project Structure

```text
ultrasound_pymust_app/
├── sim_engine.py          # Acoustic physics, beamforming, metrics & elastography engine
├── server.py              # Zero-dependency Python HTTP API + static React server (port 8000)
├── frontend/              # React + Vite + HTML5 Canvas 60 FPS workstation
│   ├── src/
│   │   ├── App.jsx
│   │   ├── index.css
│   │   ├── components/LineChart.jsx
│   │   └── utils/canvasRender.js
│   └── dist/              # Pre-built offline production bundle
├── run_cli.py             # Batch CLI runner
└── requirements.txt       # Python dependencies
```
