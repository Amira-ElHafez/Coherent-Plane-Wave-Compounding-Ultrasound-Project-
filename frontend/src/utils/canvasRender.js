/**
 * canvasRender.js — 60 FPS Client-Side HTML5 Canvas Rendering
 * Decodes raw Float32Array buffers from Python and renders B-mode,
 * live deforming tissue meshes, shear-wave heatmaps, and Turbo speed maps.
 */

export function decodeF32(enc) {
  if (!enc || !enc.b64) return null
  const bin = atob(enc.b64)
  const len = bin.length
  const bytes = new Uint8Array(len)
  for (let i = 0; i < len; i++) {
    bytes[i] = bin.charCodeAt(i)
  }
  return {
    data: new Float32Array(bytes.buffer),
    shape: enc.shape,
  }
}

function cmapGray(t) {
  const v = Math.round(t * 255)
  return [v, v, v]
}

function cmapBone(t) {
  const r = Math.round(Math.min(255, (t < 0.75 ? (7 / 8) * t : (11 / 8) * t - 3 / 8) * 255))
  const g = Math.round(Math.min(255, (t < 0.375 ? (7 / 8) * t : t < 0.75 ? (29 / 24) * t - 1 / 8 : (7 / 8) * t + 1 / 8) * 255))
  const b = Math.round(Math.min(255, (t < 0.375 ? (29 / 24) * t : (7 / 8) * t + 1 / 8) * 255))
  return [r, g, b]
}

function cmapInferno(t) {
  const r = Math.round(Math.min(255, Math.max(0, 255 * Math.pow(t, 0.65))))
  const g = Math.round(Math.min(255, Math.max(0, 255 * Math.pow(Math.max(0, t - 0.15) / 0.85, 1.5))))
  const b = Math.round(Math.min(255, Math.max(0, 255 * Math.sin(Math.PI * Math.pow(t, 0.85)) * 0.85)))
  return [r, g, b]
}

// Diverging Blue -> White -> Red colormap for axial displacement
function cmapRdBu(norm) {
  // norm in [-1, 1]
  const c = Math.max(-1, Math.min(1, norm))
  if (c >= 0) {
    // White -> Coral Red
    return [255, Math.round(255 * (1 - 0.82 * c)), Math.round(255 * (1 - 0.85 * c))]
  } else {
    // White -> Royal Blue
    const a = -c
    return [Math.round(255 * (1 - 0.86 * a)), Math.round(255 * (1 - 0.58 * a)), 255]
  }
}

// Vivid Turbo-like colormap for shear wave speed (0.5 -> 4.0 m/s)
function cmapTurbo(t) {
  const x = Math.max(0, Math.min(1, t))
  const r = Math.round(255 * Math.max(0, Math.min(1, 1.5 - Math.abs(4 * x - 3))))
  const g = Math.round(255 * Math.max(0, Math.min(1, 1.5 - Math.abs(4 * x - 2))))
  const b = Math.round(255 * Math.max(0, Math.min(1, 1.5 - Math.abs(4 * x - 1))))
  return [r, g, b]
}

export function drawBMode(canvas, decoded, dynRange = 60, cmap = 'gray') {
  if (!canvas || !decoded) return
  const [nz, nx] = decoded.shape
  const data = decoded.data
  if (canvas.width !== nx || canvas.height !== nz) {
    canvas.width = nx
    canvas.height = nz
  }
  const ctx = canvas.getContext('2d')
  const img = ctx.createImageData(nx, nz)
  const buf = img.data
  const fn = cmap === 'bone' ? cmapBone : cmap === 'inferno' ? cmapInferno : cmapGray

  for (let i = 0; i < nz * nx; i++) {
    const val = data[i]
    let t = (val + dynRange) / dynRange
    if (t < 0) t = 0
    if (t > 1) t = 1
    const [r, g, b] = fn(t)
    const p = i * 4
    buf[p] = r
    buf[p + 1] = g
    buf[p + 2] = b
    buf[p + 3] = 255
  }
  ctx.putImageData(img, 0, 0)
}

/**
 * Draws B-mode + LIVE DEFORMING TISSUE MESH (exaggerated visually so the
 * propagating shear wave visibly ripples through the tissue grid at 60 FPS!).
 */
export function drawDeformingTissueCanvas(
  canvas,
  bmodeDec,
  dispDec,
  frameFloat,
  vmax = 10,
  showMesh = true
) {
  if (!canvas || !bmodeDec || !dispDec) return
  const [nzB, nxB] = bmodeDec.shape
  const [nT, nzD, nxD] = dispDec.shape
  const W = 320
  const H = 340
  if (canvas.width !== W || canvas.height !== H) {
    canvas.width = W
    canvas.height = H
  }
  const ctx = canvas.getContext('2d')

  // 1. Draw B-mode onto offscreen canvas and scale crisply
  const off = document.createElement('canvas')
  drawBMode(off, bmodeDec, 42, 'gray')
  ctx.drawImage(off, 0, 0, W, H)

  // Interpolate displacement frame smoothly between integer frames
  const f0 = Math.floor(frameFloat) % nT
  const f1 = (f0 + 1) % nT
  const alpha = frameFloat - Math.floor(frameFloat)
  const stride = nzD * nxD
  const dData = dispDec.data

  const getDisp = (rz, cx) => {
    const idx0 = f0 * stride + rz * nxD + cx
    const idx1 = f1 * stride + rz * nxD + cx
    return dData[idx0] * (1 - alpha) + dData[idx1] * alpha
  }

  // Draw dashed boundary between hypoechogenic (left) & +20dB hyperechogenic (right)
  ctx.save()
  ctx.strokeStyle = 'rgba(59, 130, 246, 0.75)'
  ctx.setLineDash([5, 4])
  ctx.lineWidth = 1.5
  const xBound = W * ((2.0 + 9.0) / 18.0)
  ctx.beginPath()
  ctx.moveTo(xBound, 0)
  ctx.lineTo(xBound, H)
  ctx.stroke()
  ctx.restore()

  if (!showMesh) return

  // 2. Draw deforming tissue horizontal streamlines & vibrating scatterer nodes
  const nRows = 11
  const nCols = 18
  const ampPx = 15.0 // visual exaggeration so 10 um shear wave is unmistakably visible!

  for (let r = 1; r < nRows; r++) {
    const rz = Math.min(nzD - 1, Math.floor((r / nRows) * nzD))
    const baseY = (r / nRows) * H
    ctx.beginPath()
    for (let c = 0; c <= nCols; c++) {
      const cx = Math.min(nxD - 1, Math.floor((c / nCols) * (nxD - 1)))
      const x = (c / nCols) * W
      const u = getDisp(rz, cx)
      const dy = Math.max(-ampPx, Math.min(ampPx, (u / Math.max(vmax, 1)) * ampPx))
      if (c === 0) ctx.moveTo(x, baseY + dy)
      else ctx.lineTo(x, baseY + dy)
    }
    ctx.strokeStyle = 'rgba(96, 165, 250, 0.78)'
    ctx.lineWidth = 1.6
    ctx.stroke()

    // Draw glowing vibrating nodes colored by up/down displacement
    for (let c = 1; c < nCols; c++) {
      const cx = Math.min(nxD - 1, Math.floor((c / nCols) * (nxD - 1)))
      const x = (c / nCols) * W
      const u = getDisp(rz, cx)
      const norm = Math.max(-1, Math.min(1, u / Math.max(vmax, 1)))
      const dy = norm * ampPx
      ctx.beginPath()
      ctx.arc(x, baseY + dy, 2.6 + Math.abs(norm) * 1.8, 0, Math.PI * 2)
      ctx.fillStyle = norm >= 0 ? `rgba(244, 63, 94, ${0.45 + 0.55 * norm})` : `rgba(59, 130, 246, ${0.45 + 0.55 * (-norm)})`
      ctx.fill()
    }
  }
}

/**
 * Draws the smooth 60 FPS interpolating 2D axial displacement heatmap (Paper Fig. 14 c/d).
 */
export function drawDisplacementCanvas(canvas, dispDec, frameFloat, vmax = 10) {
  if (!canvas || !dispDec) return
  const [nT, nz, nx] = dispDec.shape
  if (canvas.width !== nx || canvas.height !== nz) {
    canvas.width = nx
    canvas.height = nz
  }
  const f0 = Math.floor(frameFloat) % nT
  const f1 = (f0 + 1) % nT
  const alpha = frameFloat - Math.floor(frameFloat)
  const stride = nz * nx
  const dData = dispDec.data

  const ctx = canvas.getContext('2d')
  const img = ctx.createImageData(nx, nz)
  const buf = img.data
  const invVmax = 1 / Math.max(vmax, 1e-3)

  for (let i = 0; i < stride; i++) {
    const val = dData[f0 * stride + i] * (1 - alpha) + dData[f1 * stride + i] * alpha
    const [r, g, b] = cmapRdBu(val * invVmax)
    const p = i * 4
    buf[p] = r
    buf[p + 1] = g
    buf[p + 2] = b
    buf[p + 3] = 255
  }
  ctx.putImageData(img, 0, 0)
}

/**
 * Draws the Paper Fig. 15 local shear-wave speed map overlaid on grayscale B-mode.
 */
export function drawSpeedMapCanvas(canvas, bmodeDec, speedDec) {
  if (!canvas || !bmodeDec || !speedDec) return
  const [nzS, nxS] = speedDec.shape
  const W = 280
  const H = 300
  if (canvas.width !== W || canvas.height !== H) {
    canvas.width = W
    canvas.height = H
  }
  const ctx = canvas.getContext('2d')

  // Background B-mode
  const offB = document.createElement('canvas')
  drawBMode(offB, bmodeDec, 42, 'gray')
  ctx.drawImage(offB, 0, 0, W, H)

  // Speed map overlay
  const offS = document.createElement('canvas')
  offS.width = nxS
  offS.height = nzS
  const sCtx = offS.getContext('2d')
  const img = sCtx.createImageData(nxS, nzS)
  const buf = img.data
  const sData = speedDec.data

  for (let i = 0; i < nzS * nxS; i++) {
    const v = sData[i]
    const p = i * 4
    if (v <= 0) {
      buf[p + 3] = 0
    } else {
      const t = (v - 0.5) / 3.5 // 0.5 to 4.0 m/s
      const [r, g, b] = cmapTurbo(t)
      buf[p] = r
      buf[p + 1] = g
      buf[p + 2] = b
      buf[p + 3] = 195
    }
  }
  sCtx.putImageData(img, 0, 0)
  ctx.drawImage(offS, 0, 0, W, H)
}
