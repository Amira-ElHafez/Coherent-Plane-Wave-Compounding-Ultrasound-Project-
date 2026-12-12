import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import LineChart from './components/LineChart.jsx'
import {
  decodeF32,
  drawBMode,
  drawDeformingTissueCanvas,
  drawDisplacementCanvas,
  drawSpeedMapCanvas,
} from './utils/canvasRender.js'

// Feature flag: flip to true anytime to instantly restore Tab 1 (B-Mode & Compounding)
const SHOW_BMODE_TAB = false

const SCENARIO_LIST = [
  { id: 1, label: 'S1 plane (12.5 kHz)' },
  { id: 2, label: 'S2 mono (100 Hz)' },
  { id: 3, label: 'S3 4-focus (25 Hz)' },
  { id: 4, label: 'S4 12-focus (8 Hz)' },
  { id: 5, label: 'S5 12 ang (1 kHz)' },
  { id: 6, label: 'S6 45 ang (278 Hz)' },
  { id: 7, label: 'S7 71 ang (176 Hz)' },
]

function ColorBar({ gradient, ticks, unit, height = 270 }) {
  return (
    <div style={{ display: 'flex', alignItems: 'stretch', gap: 5, height, userSelect: 'none' }}>
      <div
        style={{
          width: 13,
          height: '100%',
          borderRadius: 4,
          border: '1px solid #cbd5e1',
          background: gradient,
        }}
      />
      <div
        style={{
          display: 'flex',
          flexDirection: 'column',
          justifyContent: 'space-between',
          fontSize: '0.7rem',
          fontWeight: 600,
          color: '#475569',
          lineHeight: 1,
          minWidth: 34,
        }}
      >
        {ticks.map((t, i) => (
          <span key={i}>{t}</span>
        ))}
      </div>
      {unit && (
        <div
          style={{
            writingMode: 'vertical-rl',
            transform: 'rotate(180deg)',
            fontSize: '0.7rem',
            fontWeight: 700,
            color: '#334155',
            textAlign: 'center',
          }}
        >
          {unit}
        </div>
      )}
    </div>
  )
}

const RDBU_GRADIENT =
  'linear-gradient(to bottom, rgb(255,46,38) 0%, rgb(255,150,146) 25%, rgb(255,255,255) 50%, rgb(145,181,255) 75%, rgb(36,107,255) 100%)'

const TURBO_GRADIENT =
  'linear-gradient(to bottom, rgb(128,0,0) 0%, rgb(255,64,0) 18%, rgb(255,255,0) 38%, rgb(0,255,128) 58%, rgb(0,191,255) 78%, rgb(0,0,128) 100%)'

function BModeCanvas({ encoded, dynRange, cmap, title, subtitle, aspect = 0.42 }) {
  const ref = useRef(null)
  const decoded = useMemo(() => decodeF32(encoded), [encoded])

  useEffect(() => {
    if (ref.current && decoded) {
      drawBMode(ref.current, decoded, dynRange, cmap)
    }
  }, [decoded, dynRange, cmap])

  return (
    <div className="canvas-box">
      <canvas ref={ref} style={{ height: 330, width: Math.round(330 * aspect) }} />
      <div className="canvas-caption">{title}</div>
      {subtitle && <div style={{ fontSize: '0.73rem', color: '#64748b' }}>{subtitle}</div>}
    </div>
  )
}

function SpeedMapCard({ run }) {
  const ref = useRef(null)
  const bDec = useMemo(() => decodeF32(run?.bmode), [run])
  const sDec = useMemo(() => decodeF32(run?.speed_map), [run])

  useEffect(() => {
    if (ref.current && bDec && sDec) {
      drawSpeedMapCanvas(ref.current, bDec, sDec)
    }
  }, [bDec, sDec])

  return (
    <div className="canvas-box">
      <canvas ref={ref} style={{ maxHeight: 290, objectFit: 'contain' }} />
      <div className="canvas-caption">
        {run.n_angles} Angle{run.n_angles > 1 ? 's' : ''} ({run.frame_rate_hz} Hz)
      </div>
      <div style={{ fontSize: '0.74rem', color: '#475569' }}>
        Failed: <b>{run.failed_pct}%</b> | Mean:{' '}
        <b>{run.mean_speed != null ? `${run.mean_speed.toFixed(2)} m/s` : 'N/A'}</b> | σ:{' '}
        <b>{run.std_speed != null ? `${run.std_speed.toFixed(2)}` : 'N/A'}</b>
      </div>
    </div>
  )
}

export default function App() {
  // 'detecting' | 'live' | 'static'
  const [runtimeMode, setRuntimeMode] = useState('detecting')
  const [manifest, setManifest] = useState(null)
  const [info, setInfo] = useState(null)
  const [activeTab, setActiveTab] = useState(SHOW_BMODE_TAB ? 'tab1' : 'tab3')

  // In-memory cache for static JSON files (0 ms repeat toggle switching!)
  const dataCacheRef = useRef({})

  // Sidebar controls (Attenuation 0.7 dB/MHz/cm & Eq. 22 angle weights always ON per Montaldo et al., 2009)
  const [mode, setMode] = useState('quick')
  const useAtt = true
  const angleWeights = true
  const [density, setDensity] = useState(2.5)
  const [seed, setSeed] = useState(1)
  const [dynRange, setDynRange] = useState(60)
  const [cmap, setCmap] = useState('gray')
  const [noiseDb, setNoiseDb] = useState(20)

  // Tab 1 state
  const [phantom, setPhantom] = useState('inclusions')
  const [selectedScenarios, setSelectedScenarios] = useState([1, 2, 5, 7])
  const [results, setResults] = useState({ inclusions: {}, points: {}, speckle: {} })
  const [progressive, setProgressive] = useState(null)
  const [progIdx, setProgIdx] = useState(0)
  const [progPlaying, setProgPlaying] = useState(true)

  // Tab 3 (Elastography) state
  const [elAngles, setElAngles] = useState(5)
  const [cShear, setCShear] = useState(2.5)
  const [fShear, setFShear] = useState(200)
  const [tTotalMs, setTTotalMs] = useState(8.0)
  const [elRuns, setElRuns] = useState({})
  const [activeElKey, setActiveElKey] = useState(null)
  const [elPlaying, setElPlaying] = useState(true)
  const [elSpeed, setElSpeed] = useState(1.0)
  const [showMesh, setShowMesh] = useState(true)
  const [elFrameFloat, setElFrameFloat] = useState(0)

  // Loading & error
  const [loadingMsg, setLoadingMsg] = useState('')
  const [errorMsg, setErrorMsg] = useState('')

  // Refs for 60 FPS canvases
  const tissueCanvasRef = useRef(null)
  const dispCanvasRef = useRef(null)
  const speedCanvasRef = useRef(null)
  const progCanvasRef = useRef(null)

  const fetchStaticJson = useCallback(async (filename) => {
    if (dataCacheRef.current[filename]) {
      return dataCacheRef.current[filename]
    }
    const url = filename === 'manifest.json' ? `/data/manifest.json?v=${Date.now()}` : `/data/${filename}`
    const res = await fetch(url, filename === 'manifest.json' ? { cache: 'no-store' } : undefined)
    if (!res.ok) {
      throw new Error(`Dataset not found: ${filename}`)
    }
    const json = await res.json()
    dataCacheRef.current[filename] = json
    return json
  }, [])

  // Auto-detect Live Python backend vs. Static Vercel/Frontend-only mode
  useEffect(() => {
    let cancelled = false
    async function detect() {
      // 1. Try local Python API (/api/info) with short timeout
      const ctrl = new AbortController()
      const timer = setTimeout(() => ctrl.abort(), 1200)
      try {
        const res = await fetch('/api/info', { signal: ctrl.signal })
        clearTimeout(timer)
        if (res.ok) {
          const ct = res.headers.get('content-type') || ''
          if (ct.includes('application/json')) {
            const d = await res.json()
            if (!cancelled && d && d.paper_table_i) {
              setInfo(d)
              setRuntimeMode('live')
              return
            }
          }
        }
      } catch {
        clearTimeout(timer)
      }

      // 2. Fallback to Static Mode (/data/manifest.json)
      try {
        const m = await fetchStaticJson('manifest.json')
        if (cancelled) return
        setManifest(m)
        setInfo({
          has_pymust: true,
          scenario_names: m.scenario_names,
          paper_table_i: m.paper_table_i,
          frame_rate_table: m.frame_rate_table,
        })
        if (m.defaults) {
          setCShear(Number(m.defaults.c_shear))
          setFShear(Number(m.defaults.f_shear))
        }
        setSelectedScenarios([1, 2, 5, 6, 7])
        setRuntimeMode('static')
      } catch (e) {
        if (!cancelled) {
          setErrorMsg('Neither local Python server nor /data/manifest.json was found.')
          setRuntimeMode('static')
        }
      }
    }
    detect()
    return () => {
      cancelled = true
    }
  }, [fetchStaticJson])

  // Static Mode: auto-load all 3 B-mode phantoms whenever useAtt or angleWeights changes
  useEffect(() => {
    if (runtimeMode !== 'static' || !manifest) return
    let cancelled = false
    const attTag = useAtt ? 1 : 0
    const wTag = angleWeights ? 1 : 0

    async function loadBModeAll() {
      const files = ['inclusions', 'points', 'speckle'].map((p) => `${p}_att${attTag}_w${wTag}.json`)
      const allCached = files.every((f) => Boolean(dataCacheRef.current[f]))
      if (!allCached) setLoadingMsg('Loading PyMUST dataset...')
      setErrorMsg('')
      try {
        const [incData, ptData, spkData] = await Promise.all(
          files.map((f) => fetchStaticJson(f).catch(() => null))
        )
        if (cancelled) return
        setResults({
          inclusions: incData?.scenarios || {},
          points: ptData?.scenarios || {},
          speckle: spkData?.scenarios || {},
        })
        if (incData?.progressive) {
          setProgressive(incData.progressive)
          setProgIdx((prev) => Math.min(prev, incData.progressive.length - 1))
        }
      } catch (e) {
        if (!cancelled) setErrorMsg(e.message)
      } finally {
        if (!cancelled) setLoadingMsg('')
      }
    }
    loadBModeAll()
    return () => {
      cancelled = true
    }
  }, [runtimeMode, manifest, useAtt, angleWeights, fetchStaticJson])

  // Static Mode: find exact matching elastography preset and load immediately
  const resolveElastoPreset = useCallback(
    (attVal, cVal, fVal) => {
      if (!manifest?.elasto_presets?.length) return null
      const presets = manifest.elasto_presets
      const exact = presets.find(
        (p) => Boolean(p.use_att) === Boolean(attVal) && Number(p.c_shear) === Number(cVal) && Number(p.f_shear) === Number(fVal)
      )
      if (exact) return exact
      // Snap to nearest preset with same attenuation & speed (or same attenuation)
      const sameAttSpeed = presets.find((p) => Boolean(p.use_att) === Boolean(attVal) && Number(p.c_shear) === Number(cVal))
      if (sameAttSpeed) return sameAttSpeed
      const sameAtt = presets.find((p) => Boolean(p.use_att) === Boolean(attVal))
      return sameAtt || presets[0]
    },
    [manifest]
  )

  useEffect(() => {
    if (runtimeMode !== 'static' || !manifest) return
    let cancelled = false
    const preset = resolveElastoPreset(useAtt, cShear, fShear)
    if (!preset) return

    // Keep UI state snapped to exact available preset
    if (Number(preset.f_shear) !== Number(fShear)) {
      setFShear(Number(preset.f_shear))
      return
    }
    if (Number(preset.c_shear) !== Number(cShear)) {
      setCShear(Number(preset.c_shear))
      return
    }

    async function loadElasto() {
      const cached = Boolean(dataCacheRef.current[preset.file])
      if (!cached) setLoadingMsg('Loading PyMUST shear-wave dataset...')
      try {
        const data = await fetchStaticJson(preset.file)
        if (cancelled) return
        setElRuns(data.runs || {})
        setActiveElKey((prev) => (prev && data.runs?.[prev] ? prev : data.runs?.['5'] ? '5' : Object.keys(data.runs || {})[0] || null))
        setElFrameFloat(0)
      } catch (e) {
        if (!cancelled) setErrorMsg(e.message)
      } finally {
        if (!cancelled) setLoadingMsg('')
      }
    }
    loadElasto()
    return () => {
      cancelled = true
    }
  }, [runtimeMode, manifest, useAtt, cShear, fShear, resolveElastoPreset, fetchStaticJson])

  // Progressive compounding auto-play loop
  useEffect(() => {
    if (!progressive || progressive.length === 0 || !progPlaying || activeTab !== 'tab1') return
    const timer = setInterval(() => {
      setProgIdx((prev) => (prev + 1) % progressive.length)
    }, 650)
    return () => clearInterval(timer)
  }, [progressive, progPlaying, activeTab])

  // Render active progressive compounding frame onto canvas at 60 FPS
  const activeProgSnap = progressive && progressive[progIdx] ? progressive[progIdx] : null
  const activeProgDec = useMemo(() => decodeF32(activeProgSnap?.bmode), [activeProgSnap])
  useEffect(() => {
    if (progCanvasRef.current && activeProgDec) {
      drawBMode(progCanvasRef.current, activeProgDec, dynRange, cmap)
    }
  }, [activeProgDec, dynRange, cmap])

  // Decode active elastography run once
  const activeElRun = activeElKey && elRuns[activeElKey] ? elRuns[activeElKey] : null
  const elBmodeDec = useMemo(() => decodeF32(activeElRun?.bmode), [activeElRun])
  const elDispDec = useMemo(() => decodeF32(activeElRun?.disp_um), [activeElRun])
  const elSpeedDec = useMemo(() => decodeF32(activeElRun?.speed_map), [activeElRun])
  const elVmax = useMemo(() => {
    if (!elDispDec) return 10
    let mx = 0
    for (let i = 0; i < elDispDec.data.length; i += 7) {
      const a = Math.abs(elDispDec.data[i])
      if (a > mx) mx = a
    }
    return Math.max(5, Math.min(20, mx * 0.85))
  }, [elDispDec])

  // 60 FPS smooth requestAnimationFrame loop for Shear Wave Propagation
  useEffect(() => {
    if (!activeElRun || !elDispDec || activeTab !== 'tab3') return
    const nT = elDispDec.shape[0]
    let rafId = null
    let lastTs = performance.now()
    let curFrame = elFrameFloat

    const tick = (now) => {
      const dt = (now - lastTs) / 1000
      lastTs = now
      if (elPlaying) {
        curFrame = (curFrame + dt * 5.0 * elSpeed) % nT
        setElFrameFloat(curFrame)
      }
      drawDeformingTissueCanvas(tissueCanvasRef.current, elBmodeDec, elDispDec, curFrame, elVmax, showMesh)
      drawDisplacementCanvas(dispCanvasRef.current, elDispDec, curFrame, elVmax)
      if (elPlaying) {
        rafId = requestAnimationFrame(tick)
      }
    }

    drawDeformingTissueCanvas(tissueCanvasRef.current, elBmodeDec, elDispDec, curFrame, elVmax, showMesh)
    drawDisplacementCanvas(dispCanvasRef.current, elDispDec, curFrame, elVmax)
    if (elPlaying) {
      rafId = requestAnimationFrame(tick)
    }
    return () => {
      if (rafId) cancelAnimationFrame(rafId)
    }
  }, [activeElRun, elBmodeDec, elDispDec, elVmax, elPlaying, elSpeed, showMesh, activeTab])

  // Update canvases immediately when user drags frame scrubber while paused
  useEffect(() => {
    if (!elPlaying && activeElRun && elBmodeDec && elDispDec) {
      drawDeformingTissueCanvas(tissueCanvasRef.current, elBmodeDec, elDispDec, elFrameFloat, elVmax, showMesh)
      drawDisplacementCanvas(dispCanvasRef.current, elDispDec, elFrameFloat, elVmax)
    }
  }, [elFrameFloat, elPlaying, activeElRun, elBmodeDec, elDispDec, elVmax, showMesh])

  useEffect(() => {
    if (speedCanvasRef.current && elBmodeDec && elSpeedDec) {
      drawSpeedMapCanvas(speedCanvasRef.current, elBmodeDec, elSpeedDec)
    }
  }, [elBmodeDec, elSpeedDec, activeTab])

  // Live Backend API Calls (only used when runtimeMode === 'live')
  async function runScenarios(overrideScenarios = null, overridePhantom = null) {
    if (runtimeMode !== 'live') return
    const scList = overrideScenarios || selectedScenarios
    const phName = overridePhantom || phantom
    if (scList.length === 0) return
    setErrorMsg('')
    setLoadingMsg(`Simulating ${phName} (${scList.map((s) => 'S' + s).join(', ')})...`)
    try {
      const res = await fetch('/api/run_scenarios', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          phantom: phName,
          scenarios: scList,
          mode,
          use_att: useAtt,
          angle_weights: angleWeights,
          density: Number(density),
          seed: Number(seed),
          noise_db: Number(noiseDb),
        }),
      })
      const data = await res.json()
      if (!res.ok) throw new Error(data.error || 'Simulation failed')
      setResults((prev) => ({
        ...prev,
        [phName]: { ...prev[phName], ...data.scenarios },
      }))
      if (data.progressive) {
        setProgressive(data.progressive)
        setProgIdx(0)
        setProgPlaying(true)
      }
    } catch (e) {
      setErrorMsg(e.message)
    } finally {
      setLoadingMsg('')
    }
  }

  async function runElastography(anglesList) {
    if (runtimeMode !== 'live') return
    setErrorMsg('')
    setLoadingMsg(`Simulating moving tissue shear wave (${anglesList.join(', ')} angles)...`)
    try {
      const res = await fetch('/api/run_elastography', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          angles_list: anglesList,
          c_shear: Number(cShear),
          f_shear: Number(fShear),
          t_total_ms: Number(tTotalMs),
          mode,
          use_att: useAtt,
          seed: Number(seed),
        }),
      })
      const data = await res.json()
      if (!res.ok) throw new Error(data.error || 'Elastography failed')
      setElRuns((prev) => ({ ...prev, ...data.runs }))
      const lastKey = String(anglesList[anglesList.length - 1])
      setActiveElKey(lastKey)
      setElFrameFloat(0)
      setElPlaying(true)
    } catch (e) {
      setErrorMsg(e.message)
    } finally {
      setLoadingMsg('')
    }
  }

  function toggleScenario(id) {
    setSelectedScenarios((prev) =>
      prev.includes(id) ? prev.filter((x) => x !== id) : [...prev, id].sort((a, b) => a - b)
    )
  }

  const isStatic = runtimeMode === 'static'
  const currentPhResults = results[phantom] || {}
  const visiblePhKeys = Object.keys(currentPhResults)
    .map(Number)
    .filter((s) => (!isStatic ? true : selectedScenarios.includes(s)))
    .sort((a, b) => a - b)

  // Available static elastography speeds & freqs for current useAtt
  const staticElastoSpeeds = useMemo(() => {
    if (!manifest?.elasto_presets) return [1.5, 2.5, 4.0]
    return [...new Set(manifest.elasto_presets.filter((p) => Boolean(p.use_att) === Boolean(useAtt)).map((p) => p.c_shear))].sort(
      (a, b) => a - b
    )
  }, [manifest, useAtt])

  const staticElastoFreqs = useMemo(() => {
    if (!manifest?.elasto_presets) return [150, 200, 300]
    return [
      ...new Set(
        manifest.elasto_presets
          .filter((p) => Boolean(p.use_att) === Boolean(useAtt) && Number(p.c_shear) === Number(cShear))
          .map((p) => p.f_shear)
      ),
    ].sort((a, b) => a - b)
  }, [manifest, useAtt, cShear])

  // Live 1D shear wave curve for current animation frame
  const curIntFrame = activeElRun ? Math.floor(elFrameFloat) % activeElRun.wave_1d.length : 0
  const curTimeMs = activeElRun ? activeElRun.times_ms[curIntFrame] : 0

  const showSidebar = !isStatic || SHOW_BMODE_TAB

  return (
    <div className="layout" style={!showSidebar ? { gridTemplateColumns: '1fr' } : undefined}>
      {/* SIDEBAR — Minimal & Clean */}
      {showSidebar && (
        <aside className="sidebar">
        <h3>Display</h3>

        {!isStatic && (
          <div className="field">
            <label>Quality Preset</label>
            <select value={mode} onChange={(e) => setMode(e.target.value)}>
              <option value="quick">Quick (Fast)</option>
              <option value="medium">Medium (λ/2 × λ/8)</option>
              <option value="final">Final (High Quality)</option>
            </select>
          </div>
        )}

        <div className="field">
          <label>
            <span>Dynamic Range</span>
            <span style={{ color: '#1d4ed8' }}>{dynRange} dB</span>
          </label>
          <input type="range" min="30" max="80" step="2" value={dynRange} onChange={(e) => setDynRange(Number(e.target.value))} />
        </div>

        <div className="field">
          <label>Colormap</label>
          <select value={cmap} onChange={(e) => setCmap(e.target.value)}>
            <option value="gray">Grayscale</option>
            <option value="bone">Bone</option>
            <option value="inferno">Inferno</option>
          </select>
        </div>

        {!isStatic && (
          <details className="adv-details">
            <summary>Advanced Parameters</summary>
            <div style={{ display: 'flex', flexDirection: 'column', gap: 10 }}>
              <div className="grid-2" style={{ gap: 8 }}>
                <div className="field">
                  <label>Density</label>
                  <input type="number" min="1" max="20" step="0.5" value={density} onChange={(e) => setDensity(e.target.value)} />
                </div>
                <div className="field">
                  <label>Seed</label>
                  <input type="number" min="0" max="999" value={seed} onChange={(e) => setSeed(e.target.value)} />
                </div>
              </div>
              <div className="field">
                <label>
                  <span>SNR Noise Level</span>
                  <span style={{ color: '#1d4ed8' }}>-{noiseDb} dB</span>
                </label>
                <input type="range" min="10" max="35" step="5" value={noiseDb} onChange={(e) => setNoiseDb(Number(e.target.value))} />
              </div>
            </div>
          </details>
        )}
      </aside>
      )}

      {/* MAIN CONTENT */}
      <main className="main" style={!showSidebar ? { margin: '0 auto' } : undefined}>
        <div className="hero">
          <div>
            <div className="hero-title">Coherent Plane-Wave Compounding &amp; Elastography</div>
            <div className="hero-meta">
              Montaldo et al. (2009) · 124 Active Elements · 4.5 MHz · F# 1.75 · PRF 12.5 kHz
            </div>
          </div>
        </div>

        {/* TABS */}
        <div className="tabs">
          {SHOW_BMODE_TAB && (
            <button className={`tab-btn ${activeTab === 'tab1' ? 'active' : ''}`} onClick={() => setActiveTab('tab1')}>
              1. B-Mode &amp; Compounding
            </button>
          )}
          <button className={`tab-btn ${activeTab === 'tab3' ? 'active' : ''}`} onClick={() => setActiveTab('tab3')}>
            {SHOW_BMODE_TAB ? '3. Shear Wave Elastography' : '1. Shear Wave Elastography'}
          </button>
          <button className={`tab-btn ${activeTab === 'tab2' ? 'active' : ''}`} onClick={() => setActiveTab('tab2')}>
            {SHOW_BMODE_TAB ? '2. Metrics & Table I' : '2. Metrics & Table I'}
          </button>
        </div>

        {loadingMsg && (
          <div className="status-bar">
            <div className="spinner" />
            <span>{loadingMsg}</span>
          </div>
        )}
        {errorMsg && (
          <div className="status-bar" style={{ background: '#fff1f2', borderColor: '#fecdd3', color: '#be123c' }}>
            ⚠️ {errorMsg}
          </div>
        )}

        {/* ==================== TAB 1 ==================== */}
        {activeTab === 'tab1' && (
          <>
            <div className="card">
              <h4>Phantom &amp; Scenarios (S1–S7)</h4>
              <div className="chip-row">
                {[
                  { id: 'inclusions', label: 'Inclusions (5λ & 8λ Cysts)' },
                  { id: 'points', label: 'Point Targets (PSF)' },
                  { id: 'speckle', label: 'Homogeneous Speckle (SNR)' },
                ].map((p) => (
                  <button
                    key={p.id}
                    className={`chip ${phantom === p.id ? 'selected' : ''}`}
                    onClick={() => setPhantom(p.id)}
                  >
                    {p.label}
                  </button>
                ))}
              </div>

              <div className="chip-row">
                {SCENARIO_LIST.map((sc) => (
                  <button
                    key={sc.id}
                    className={`chip ${selectedScenarios.includes(sc.id) ? 'selected' : ''}`}
                    onClick={() => toggleScenario(sc.id)}
                  >
                    {sc.label}
                  </button>
                ))}
                {isStatic && (
                  <button
                    className="chip"
                    onClick={() =>
                      setSelectedScenarios(selectedScenarios.length === 7 ? [1, 5, 7] : [1, 2, 3, 4, 5, 6, 7])
                    }
                  >
                    {selectedScenarios.length === 7 ? 'Compact (S1, S5, S7)' : 'Show All (S1–S7)'}
                  </button>
                )}
              </div>

              {!isStatic && (
                <div style={{ display: 'flex', gap: 10, flexWrap: 'wrap', marginTop: 4 }}>
                  <button className="btn btn-primary" disabled={!!loadingMsg} onClick={() => runScenarios()}>
                    ▶ Run Selected
                  </button>
                </div>
              )}
            </div>

            {/* Progressive Compounding Live Player (Paper Fig. 11) */}
            {phantom === 'inclusions' && progressive && activeProgSnap && (
              <div className="card">
                <h4>🎬 Live Progressive Compounding (Paper Fig. 11 — 1 → 71 Angles)</h4>
                <div className="grid-2" style={{ gridTemplateColumns: 'auto 1fr', alignItems: 'center', gap: 22 }}>
                  <div className="canvas-box" style={{ padding: '12px 18px' }}>
                    <div style={{ display: 'flex', alignItems: 'center', gap: 10 }}>
                      <canvas ref={progCanvasRef} style={{ height: 350, width: 158 }} />
                      <ColorBar
                        height={350}
                        gradient={
                          cmap === 'inferno'
                            ? 'linear-gradient(to bottom, #ffffff, #f59e0b, #b91c1c, #3b0764, #000000)'
                            : cmap === 'bone'
                              ? 'linear-gradient(to bottom, #ffffff, #cbd5e1, #64748b, #1e293b, #000000)'
                              : 'linear-gradient(to bottom, #ffffff, #94a3b8, #475569, #000000)'
                        }
                        ticks={['0', `-${Math.round(dynRange / 2)}`, `-${dynRange}`]}
                        unit="dB"
                      />
                    </div>
                    <div className="canvas-caption">
                      {activeProgSnap.n_angles} Angle{activeProgSnap.n_angles > 1 ? 's' : ''} · {activeProgSnap.frame_rate} Hz
                    </div>
                  </div>
                  <div style={{ display: 'flex', flexDirection: 'column', gap: 14 }}>
                    <div className="grid-3">
                      <div className="kpi-card">
                        <div className="kpi-label">Angles</div>
                        <div className="kpi-val">{activeProgSnap.n_angles}</div>
                      </div>
                      <div className="kpi-card">
                        <div className="kpi-label">Frame Rate</div>
                        <div className="kpi-val">{activeProgSnap.frame_rate} Hz</div>
                      </div>
                      <div className="kpi-card">
                        <div className="kpi-label">8λ Cyst CR</div>
                        <div className="kpi-val">
                          {activeProgSnap.cr_large != null ? `${activeProgSnap.cr_large.toFixed(1)} dB` : '—'}
                        </div>
                      </div>
                    </div>

                    <div className="field">
                      <label>
                        <span>Scrub Angles Instantly</span>
                        <span style={{ color: '#1d4ed8' }}>{activeProgSnap.n_angles} angles</span>
                      </label>
                      <input
                        type="range"
                        min={0}
                        max={progressive.length - 1}
                        value={progIdx}
                        onChange={(e) => {
                          setProgPlaying(false)
                          setProgIdx(Number(e.target.value))
                        }}
                      />
                    </div>

                    <div style={{ display: 'flex', gap: 10 }}>
                      <button className="btn btn-primary" onClick={() => setProgPlaying((p) => !p)}>
                        {progPlaying ? '⏸ Pause Animation' : '▶ Play Live Loop'}
                      </button>
                    </div>
                  </div>
                </div>
              </div>
            )}

            {/* B-Mode Gallery */}
            {phantom !== 'speckle' && visiblePhKeys.length > 0 && (
              <div className="card">
                <h4>Reconstructed B-Mode Comparison — {phantom} (Paper Fig. 3)</h4>
                <div className="grid-4">
                  {visiblePhKeys.map((s) => {
                    const o = currentPhResults[String(s)]
                    return (
                      <BModeCanvas
                        key={s}
                        encoded={o.bmode}
                        dynRange={dynRange}
                        cmap={cmap}
                        aspect={phantom === 'points' ? 0.67 : 0.45}
                        title={`${o.name} (${o.frame_rate} Hz)`}
                        subtitle={
                          phantom === 'inclusions' && o.metrics?.mean_cr_large != null
                            ? `8λ CR: ${o.metrics.mean_cr_large.toFixed(1)} dB`
                            : phantom === 'points' && o.metrics?.mean_lat_mm != null
                              ? `Lat: ${o.metrics.mean_lat_mm.toFixed(2)} mm`
                              : `Runtime: ${o.runtime_s}s`
                        }
                      />
                    )
                  })}
                </div>
              </div>
            )}

            {phantom === 'speckle' && Object.keys(results.speckle).length > 0 && (
              <div className="card">
                <h4>Homogeneous Speckle SNR Loaded</h4>
                <p style={{ fontSize: '0.86rem', color: '#475569', margin: 0 }}>
                  Switch to <b>Tab 2 (Metrics &amp; Table I)</b> to inspect the interactive SNR vs. Depth curve (Paper Fig. 9).
                </p>
              </div>
            )}
          </>
        )}

        {/* ==================== TAB 2 ==================== */}
        {activeTab === 'tab2' && (
          <>
            {/* Inclusion metrics + Fig 10 */}
            {Object.keys(results.inclusions).length > 0 && (
              <div className="card">
                <h4>Inclusion Contrast (CR) &amp; Contrast vs. Plane Waves (Paper Fig. 10)</h4>
                <div className="grid-3">
                  <LineChart
                    title="Small Cysts (5λ = 1.7 mm)"
                    xLabel="Depth (mm)"
                    yLabel="CR (dB)"
                    series={Object.keys(results.inclusions)
                      .map(Number)
                      .sort((a, b) => a - b)
                      .map((s) => {
                        const o = results.inclusions[String(s)]
                        return { label: o.name, x: o.metrics.depths_mm, y: o.metrics.cr_small }
                      })}
                  />
                  <LineChart
                    title="Large Cysts (8λ = 2.7 mm)"
                    xLabel="Depth (mm)"
                    yLabel="CR (dB)"
                    series={Object.keys(results.inclusions)
                      .map(Number)
                      .sort((a, b) => a - b)
                      .map((s) => {
                        const o = results.inclusions[String(s)]
                        return { label: o.name, x: o.metrics.depths_mm, y: o.metrics.cr_large }
                      })}
                  />
                  {progressive && (
                    <LineChart
                      title="Contrast vs. Plane Waves (Fig. 10)"
                      xLabel="Number of Plane Waves"
                      yLabel="8λ CR (dB)"
                      series={[
                        {
                          label: 'Compound CR',
                          x: progressive.map((p) => p.n_angles),
                          y: progressive.map((p) => p.cr_large),
                          color: '#1d4ed8',
                        },
                      ]}
                      vLines={[
                        { x: 12, label: '12 ang (1 kHz)', color: '#e11d48' },
                        { x: 45, label: '45 ang (4-foc)', color: '#7c3aed' },
                      ]}
                    />
                  )}
                </div>
              </div>
            )}

            {/* Point target metrics (Figs 6 & 8) */}
            {Object.keys(results.points).length > 0 && (
              <div className="card">
                <h4>Lateral Resolution (Fig. 6) &amp; PSF Contrast Eq. 24 (Fig. 8)</h4>
                <div className="grid-3">
                  <LineChart
                    title="Lateral Resolution (−10 dB Width)"
                    xLabel="Depth (mm)"
                    yLabel="Width (mm)"
                    series={Object.keys(results.points)
                      .map(Number)
                      .sort((a, b) => a - b)
                      .map((s) => {
                        const o = results.points[String(s)]
                        return { label: o.name, x: o.metrics.depths_mm, y: o.metrics.lat_mm }
                      })}
                  />
                  <LineChart
                    title="PSF Contrast (Eq. 24, 5λ Circle)"
                    xLabel="Depth (mm)"
                    yLabel="Contrast (dB)"
                    series={Object.keys(results.points)
                      .map(Number)
                      .sort((a, b) => a - b)
                      .map((s) => {
                        const o = results.points[String(s)]
                        return { label: o.name, x: o.metrics.depths_mm, y: o.metrics.psf_contrast_db }
                      })}
                  />
                  <LineChart
                    title="Lateral PSF Profile (~37 mm)"
                    xLabel="Lateral Offset (mm)"
                    yLabel="Amplitude (dB)"
                    yMinFixed={-50}
                    yMaxFixed={0}
                    hLines={[{ y: -10, color: '#e11d48' }]}
                    series={Object.keys(results.points)
                      .map(Number)
                      .sort((a, b) => a - b)
                      .map((s) => {
                        const o = results.points[String(s)]
                        return { label: o.name, x: o.metrics.profile_x_mm, y: o.metrics.profile_db }
                      })}
                  />
                </div>
              </div>
            )}

            {/* SNR vs Depth (Fig 9) */}
            {Object.keys(results.speckle).length > 0 && (
              <div className="card">
                <h4>Signal-to-Noise Ratio vs. Depth (Paper Fig. 9)</h4>
                <LineChart
                  title="SNR vs. Depth (Relative to S1)"
                  xLabel="Depth (mm)"
                  yLabel="SNR (dB)"
                  series={Object.keys(results.speckle)
                    .map(Number)
                    .sort((a, b) => a - b)
                    .map((s) => {
                      const o = results.speckle[String(s)]
                      const ref = results.speckle['1']?.metrics?.snr_z
                      const yVals = ref ? o.metrics.snr_z.map((v, i) => v - ref[i]) : o.metrics.snr_z
                      return { label: o.name, x: o.metrics.depths_mm, y: yVals }
                    })}
                />
              </div>
            )}

            <div className="card">
              <h4>Reference Benchmark: Montaldo et al. (2009) — Table I</h4>
              <table className="data-table">
                <thead>
                  <tr>
                    <th>Method</th>
                    <th>Resolution (mm)</th>
                    <th>Frame Rate (Hz)</th>
                    <th>Contrast (dB)</th>
                    <th>SNR rel. PW (dB)</th>
                    <th>Elastography</th>
                  </tr>
                </thead>
                <tbody>
                  {(info?.paper_table_i || []).map((r) => (
                    <tr key={r.Method}>
                      <td style={{ fontWeight: 600 }}>{r.Method}</td>
                      <td>{r['Resolution (mm)']}</td>
                      <td style={{ color: '#1d4ed8', fontWeight: 700 }}>{r['Frame Rate (Hz)']}</td>
                      <td>{r['Contrast (dB)']}</td>
                      <td>{r['SNR rel. PW (dB)']}</td>
                      <td>{r.Elastography}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </>
        )}

        {/* ==================== TAB 3: 60 FPS SHEAR WAVE ==================== */}
        {activeTab === 'tab3' && (
          <>
            <div className="card">
              <h4>🌊 Real-Time Shear Wave Elastography (Paper Sec. IV — Figs. 13, 14, 15)</h4>

              {isStatic ? (
                <div className="grid-2" style={{ gap: 16 }}>
                  <div>
                    <div style={{ fontSize: '0.78rem', fontWeight: 600, color: '#475569', marginBottom: 6 }}>
                      True Shear Speed (m/s)
                    </div>
                    <div className="chip-row" style={{ margin: 0 }}>
                      {staticElastoSpeeds.map((sp) => (
                        <button
                          key={sp}
                          className={`chip ${Number(cShear) === Number(sp) ? 'selected' : ''}`}
                          onClick={() => setCShear(sp)}
                        >
                          {sp.toFixed(1)} m/s
                        </button>
                      ))}
                    </div>
                  </div>
                  <div>
                    <div style={{ fontSize: '0.78rem', fontWeight: 600, color: '#475569', marginBottom: 6 }}>
                      Shear Wave Frequency (Hz)
                    </div>
                    <div className="chip-row" style={{ margin: 0 }}>
                      {staticElastoFreqs.map((fr) => (
                        <button
                          key={fr}
                          className={`chip ${Number(fShear) === Number(fr) ? 'selected' : ''}`}
                          onClick={() => setFShear(fr)}
                        >
                          {fr} Hz
                        </button>
                      ))}
                    </div>
                  </div>
                </div>
              ) : (
                <>
                  <div className="grid-4" style={{ marginBottom: 12 }}>
                    <div className="field">
                      <label>Compounding Angles</label>
                      <select value={elAngles} onChange={(e) => setElAngles(Number(e.target.value))}>
                        <option value={1}>1 Angle (10,000 Hz)</option>
                        <option value={3}>3 Angles (3,333 Hz)</option>
                        <option value={5}>5 Angles (2,000 Hz)</option>
                        <option value={10}>10 Angles (1,000 Hz)</option>
                      </select>
                    </div>
                    <div className="field">
                      <label>
                        <span>True Shear Speed</span>
                        <span style={{ color: '#1d4ed8' }}>{cShear} m/s</span>
                      </label>
                      <input type="range" min="1.5" max="4.0" step="0.25" value={cShear} onChange={(e) => setCShear(Number(e.target.value))} />
                    </div>
                    <div className="field">
                      <label>
                        <span>Wave Frequency</span>
                        <span style={{ color: '#1d4ed8' }}>{fShear} Hz</span>
                      </label>
                      <input type="range" min="150" max="350" step="50" value={fShear} onChange={(e) => setFShear(Number(e.target.value))} />
                    </div>
                    <div className="field">
                      <label>
                        <span>Observation Window</span>
                        <span style={{ color: '#1d4ed8' }}>{tTotalMs.toFixed(1)} ms</span>
                      </label>
                      <input type="range" min="6.0" max="12.0" step="1.0" value={tTotalMs} onChange={(e) => setTTotalMs(Number(e.target.value))} />
                    </div>
                  </div>

                  <div style={{ display: 'flex', gap: 10, flexWrap: 'wrap' }}>
                    <button className="btn btn-primary" disabled={!!loadingMsg} onClick={() => runElastography([elAngles])}>
                      ▶ Simulate {elAngles}-Angle Live Shear Wave
                    </button>
                    <button className="btn btn-indigo" disabled={!!loadingMsg} onClick={() => runElastography([1, 3, 5, 10])}>
                      ⚡ Reproduce Paper Fig. 15 (1 vs 3 vs 5 vs 10 Angles)
                    </button>
                  </div>
                </>
              )}
            </div>

            {activeElRun && (
              <>
                <div className="card">
                  <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', flexWrap: 'wrap', gap: 10, marginBottom: 12 }}>
                    <div className="chip-row" style={{ margin: 0 }}>
                      {Object.keys(elRuns)
                        .map(Number)
                        .sort((a, b) => a - b)
                        .map((k) => (
                          <button
                            key={k}
                            className={`chip ${activeElKey === String(k) ? 'selected' : ''}`}
                            onClick={() => setActiveElKey(String(k))}
                          >
                            {k} Angle{k > 1 ? 's' : ''} ({elRuns[String(k)].frame_rate_hz} Hz)
                          </button>
                        ))}
                    </div>

                    <div style={{ display: 'flex', alignItems: 'center', gap: 10 }}>
                      <button className="btn btn-primary" onClick={() => setElPlaying((p) => !p)}>
                        {elPlaying ? '⏸ Pause' : '▶ Play 60 FPS'}
                      </button>
                      <select
                        value={elSpeed}
                        onChange={(e) => setElSpeed(Number(e.target.value))}
                        style={{ padding: '7px 10px', borderRadius: 8, border: '1px solid #cbd5e1' }}
                      >
                        <option value={0.5}>0.5x Slow-Mo</option>
                        <option value={1.0}>1.0x Normal</option>
                        <option value={2.0}>2.0x Fast</option>
                      </select>
                      <label className="toggle-row" style={{ padding: '5px 10px', gap: 6 }}>
                        <span>Tissue Mesh</span>
                        <input type="checkbox" checked={showMesh} onChange={(e) => setShowMesh(e.target.checked)} />
                      </label>
                    </div>
                  </div>

                  {/* 5 KPI Cards including Young's Modulus */}
                  <div className="grid-4" style={{ gridTemplateColumns: 'repeat(5, minmax(0, 1fr))', marginBottom: 14 }}>
                    <div className="kpi-card">
                      <div className="kpi-label">Frame Rate</div>
                      <div className="kpi-val">{activeElRun.frame_rate_hz} Hz</div>
                    </div>
                    <div className="kpi-card">
                      <div className="kpi-label">Failed Points</div>
                      <div className="kpi-val" style={{ color: activeElRun.failed_pct > 20 ? '#e11d48' : '#1d4ed8' }}>
                        {activeElRun.failed_pct}%
                      </div>
                    </div>
                    <div className="kpi-card">
                      <div className="kpi-label">Mean Speed</div>
                      <div className="kpi-val">
                        {activeElRun.mean_speed != null ? `${activeElRun.mean_speed.toFixed(2)} m/s` : 'N/A'}
                      </div>
                    </div>
                    <div className="kpi-card">
                      <div className="kpi-label">Speed Std Dev</div>
                      <div className="kpi-val">
                        {activeElRun.std_speed != null ? `${activeElRun.std_speed.toFixed(2)} m/s` : 'N/A'}
                      </div>
                    </div>
                    <div className="kpi-card">
                      <div className="kpi-label">Young&apos;s Modulus (E)</div>
                      <div className="kpi-val">
                        {activeElRun.youngs_kpa != null ? `${activeElRun.youngs_kpa.toFixed(1)} kPa` : 'N/A'}
                      </div>
                    </div>
                  </div>

                  {/* 3 Synchronized Real-Time Canvases with Publication Colorbars */}
                  <div className="grid-3">
                    <div className="canvas-box">
                      <canvas ref={tissueCanvasRef} style={{ height: 270, width: 250 }} />
                      <div className="canvas-caption">1. Live Deforming Tissue Mesh</div>
                      <div style={{ fontSize: '0.73rem', color: '#64748b' }}>
                        Red = up · Blue = down · Dashed = +20 dB edge
                      </div>
                    </div>
                    <div className="canvas-box">
                      <div style={{ display: 'flex', alignItems: 'center', gap: 10 }}>
                        <canvas ref={dispCanvasRef} style={{ height: 270, width: 215 }} />
                        <ColorBar
                          height={270}
                          gradient={RDBU_GRADIENT}
                          ticks={[
                            `+${elVmax.toFixed(0)}`,
                            `+${(elVmax / 2).toFixed(0)}`,
                            '0',
                            `-${(elVmax / 2).toFixed(0)}`,
                            `-${elVmax.toFixed(0)}`,
                          ]}
                          unit="Disp (µm)"
                        />
                      </div>
                      <div className="canvas-caption">
                        2. Propagating Shear Wave (Fig. 14) · t = {curTimeMs.toFixed(2)} ms
                      </div>
                      <div style={{ fontSize: '0.73rem', color: '#64748b' }}>
                        Δt_frame = {activeElRun.dt_frame_ms} ms (Tx = {activeElRun.tx_duration_ms} ms @ 10 kHz PRF)
                      </div>
                    </div>
                    <div className="canvas-box">
                      <div style={{ display: 'flex', alignItems: 'center', gap: 10 }}>
                        <canvas ref={speedCanvasRef} style={{ height: 270, width: 215 }} />
                        <ColorBar
                          height={270}
                          gradient={TURBO_GRADIENT}
                          ticks={['4.0', '3.1', '2.3', '1.4', '0.5']}
                          unit="Speed (m/s)"
                        />
                      </div>
                      <div className="canvas-caption">3. Local Shear Speed Map (Fig. 15)</div>
                      <div style={{ fontSize: '0.73rem', color: '#64748b' }}>
                        True speed = {activeElRun.true_speed} m/s · Gray = failed TOF
                      </div>
                    </div>
                  </div>

                  {/* Frame scrubber + Live 1D Shear Waveform */}
                  <div className="field" style={{ marginTop: 14 }}>
                    <label>
                      <span>Time Scrubber (t = {curTimeMs.toFixed(2)} ms)</span>
                      <span>
                        Frame {curIntFrame + 1} / {activeElRun.times_ms.length}
                      </span>
                    </label>
                    <input
                      type="range"
                      min={0}
                      max={activeElRun.times_ms.length - 1}
                      step={0.1}
                      value={elFrameFloat}
                      onChange={(e) => {
                        setElPlaying(false)
                        setElFrameFloat(Number(e.target.value))
                      }}
                    />
                  </div>

                  <div style={{ marginTop: 10 }}>
                    <LineChart
                      title={`Live 1D Shear Wave Profile Across Lateral Position (t = ${curTimeMs.toFixed(2)} ms)`}
                      xLabel="Lateral Position x (mm) — Wave travels Right → Left"
                      yLabel="Displacement (µm)"
                      height={170}
                      yMinFixed={-elVmax * 1.15}
                      yMaxFixed={elVmax * 1.15}
                      hLines={[{ y: 0, color: '#94a3b8' }]}
                      vLines={[{ x: 2.0, label: '+20dB Edge', color: '#4f46e5' }]}
                      series={[
                        {
                          label: `Shear Wave (${activeElRun.n_angles} ang)`,
                          x: activeElRun.xg_mm,
                          y: activeElRun.wave_1d[curIntFrame],
                          color: '#e11d48',
                        },
                      ]}
                    />
                  </div>
                </div>

                {/* Multi-Angle Comparison (Paper Fig. 15: 1, 3, 5, 10 angles) */}
                {Object.keys(elRuns).length >= 2 && (
                  <div className="card">
                    <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', flexWrap: 'wrap', gap: 10, marginBottom: 10 }}>
                      <h4 style={{ margin: 0 }}>📊 Multi-Angle Elastography Comparison (Paper Fig. 15)</h4>
                      <div style={{ display: 'flex', alignItems: 'center', gap: 8, fontSize: '0.75rem', fontWeight: 600, color: '#475569' }}>
                        <span>0.5 m/s</span>
                        <div
                          style={{
                            width: 140,
                            height: 11,
                            borderRadius: 4,
                            border: '1px solid #cbd5e1',
                            background: 'linear-gradient(to right, rgb(0,0,128) 0%, rgb(0,191,255) 22%, rgb(0,255,128) 42%, rgb(255,255,0) 62%, rgb(255,64,0) 82%, rgb(128,0,0) 100%)',
                          }}
                        />
                        <span>4.0 m/s</span>
                      </div>
                    </div>
                    <div className="grid-4">
                      {Object.keys(elRuns)
                        .map(Number)
                        .sort((a, b) => a - b)
                        .map((k) => (
                          <SpeedMapCard key={k} run={elRuns[String(k)]} />
                        ))}
                    </div>
                  </div>
                )}
              </>
            )}
          </>
        )}
      </main>
    </div>
  )
}
