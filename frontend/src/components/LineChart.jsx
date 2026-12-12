import React from 'react'

const COLORS = ['#1d4ed8', '#e11d48', '#7c3aed', '#d97706', '#0284c7', '#4f46e5', '#334155']

/**
 * Lightweight, crisp SVG Line Chart for quantitative paper figures (Figs. 6, 8, 9, 10)
 * and the live 1D Shear Wave Waveform.
 */
export default function LineChart({
  title,
  xLabel,
  yLabel,
  series = [],
  vLines = [],
  hLines = [],
  height = 240,
  yMinFixed = null,
  yMaxFixed = null,
}) {
  const W = 460
  const H = height
  const padL = 52
  const padR = 16
  const padT = 26
  const padB = 38
  const plotW = W - padL - padR
  const plotH = H - padT - padB

  const allX = []
  const allY = []
  series.forEach((s) => {
    s.x.forEach((v, i) => {
      const yv = s.y[i]
      if (v != null && yv != null && !Number.isNaN(v) && !Number.isNaN(yv)) {
        allX.push(v)
        allY.push(yv)
      }
    })
  })

  if (allX.length === 0) {
    return (
      <div style={{ padding: 18, textAlign: 'center', color: '#64748b', fontSize: '0.84rem' }}>
        No data yet
      </div>
    )
  }

  let xMin = Math.min(...allX)
  let xMax = Math.max(...allX)
  if (xMax === xMin) xMax += 1

  let yMin = yMinFixed !== null ? yMinFixed : Math.min(...allY)
  let yMax = yMaxFixed !== null ? yMaxFixed : Math.max(...allY)
  if (yMax === yMin) {
    yMin -= 1
    yMax += 1
  } else if (yMinFixed === null && yMaxFixed === null) {
    const m = (yMax - yMin) * 0.1
    yMin -= m
    yMax += m
  }

  const sx = (v) => padL + ((v - xMin) / (xMax - xMin)) * plotW
  const sy = (v) => padT + plotH - ((v - yMin) / (yMax - yMin)) * plotH

  const nTicks = 4
  const xTicks = Array.from({ length: nTicks + 1 }, (_, i) => xMin + (i / nTicks) * (xMax - xMin))
  const yTicks = Array.from({ length: nTicks + 1 }, (_, i) => yMin + (i / nTicks) * (yMax - yMin))

  return (
    <div style={{ background: '#ffffff', border: '1px solid #e2e8f0', borderRadius: 10, padding: '8px 10px' }}>
      {title && (
        <div style={{ fontSize: '0.84rem', fontWeight: 700, color: '#0f172a', marginBottom: 4, textAlign: 'center' }}>
          {title}
        </div>
      )}
      <svg viewBox={`0 0 ${W} ${H}`} style={{ width: '100%', height: 'auto', display: 'block' }}>
        <rect x={padL} y={padT} width={plotW} height={plotH} fill="#f8fafc" stroke="#cbd5e1" strokeWidth="1" />

        {/* Grid lines */}
        {yTicks.map((yt, i) => (
          <g key={`yt-${i}`}>
            <line x1={padL} x2={padL + plotW} y1={sy(yt)} y2={sy(yt)} stroke="#e2e8f0" strokeDasharray="3,3" />
            <text x={padL - 6} y={sy(yt) + 3} fontSize="10" fill="#475569" textAnchor="end">
              {yt.toFixed(1)}
            </text>
          </g>
        ))}
        {xTicks.map((xt, i) => (
          <g key={`xt-${i}`}>
            <line x1={sx(xt)} x2={sx(xt)} y1={padT} y2={padT + plotH} stroke="#e2e8f0" strokeDasharray="3,3" />
            <text x={sx(xt)} y={padT + plotH + 14} fontSize="10" fill="#475569" textAnchor="middle">
              {xt.toFixed(0)}
            </text>
          </g>
        ))}

        {/* Reference horizontal/vertical lines */}
        {hLines.map((hl, i) => (
          <line
            key={`hl-${i}`}
            x1={padL}
            x2={padL + plotW}
            y1={sy(hl.y)}
            y2={sy(hl.y)}
            stroke={hl.color || '#e11d48'}
            strokeDasharray="4,3"
            strokeWidth="1.2"
          />
        ))}
        {vLines.map((vl, i) => (
          <g key={`vl-${i}`}>
            <line
              x1={sx(vl.x)}
              x2={sx(vl.x)}
              y1={padT}
              y2={padT + plotH}
              stroke={vl.color || '#e11d48'}
              strokeDasharray="4,3"
              strokeWidth="1.3"
            />
            {vl.label && (
              <text x={sx(vl.x) + 4} y={padT + 12 + i * 12} fontSize="9.5" fill={vl.color || '#e11d48'} fontWeight="600">
                {vl.label}
              </text>
            )}
          </g>
        ))}

        {/* Series paths */}
        {series.map((s, si) => {
          const color = s.color || COLORS[si % COLORS.length]
          const pts = []
          s.x.forEach((xv, i) => {
            const yv = s.y[i]
            if (xv != null && yv != null && !Number.isNaN(xv) && !Number.isNaN(yv)) {
              pts.push([sx(xv), sy(yv)])
            }
          })
          if (pts.length === 0) return null
          const d = pts.map((p, idx) => `${idx === 0 ? 'M' : 'L'}${p[0].toFixed(1)},${p[1].toFixed(1)}`).join(' ')
          return (
            <g key={`s-${si}`}>
              <path d={d} fill="none" stroke={color} strokeWidth="2.1" />
              {pts.length <= 20 &&
                pts.map((p, pi) => <circle key={pi} cx={p[0]} cy={p[1]} r="3" fill={color} />)}
            </g>
          )
        })}

        {/* Axis labels */}
        <text x={padL + plotW / 2} y={H - 5} fontSize="10.5" fill="#334155" fontWeight="600" textAnchor="middle">
          {xLabel}
        </text>
        <text
          x={13}
          y={padT + plotH / 2}
          fontSize="10.5"
          fill="#334155"
          fontWeight="600"
          textAnchor="middle"
          transform={`rotate(-90 13 ${padT + plotH / 2})`}
        >
          {yLabel}
        </text>
      </svg>

      {/* Compact legend */}
      {series.length > 0 && series.some((s) => s.label) && (
        <div style={{ display: 'flex', flexWrap: 'wrap', gap: 10, justifyContent: 'center', marginTop: 4 }}>
          {series.map((s, si) => (
            <span key={si} style={{ display: 'inline-flex', alignItems: 'center', gap: 4, fontSize: '0.73rem', color: '#334155', fontWeight: 600 }}>
              <span style={{ width: 10, height: 3, background: s.color || COLORS[si % COLORS.length], display: 'inline-block', borderRadius: 2 }} />
              {s.label}
            </span>
          ))}
        </div>
      )}
    </div>
  )
}
