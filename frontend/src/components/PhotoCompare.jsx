import React, { useEffect, useRef, useState } from 'react'
import { NO_DAMAGE, isDamaged, predict } from '../api'
import { EXAMPLES } from '../data/examples'
import {
  AlertIcon,
  CheckCircleIcon,
  ColumnsIcon,
  RefreshIcon,
  SlidersIcon,
  SplitIcon,
  UploadIcon,
} from './Icons'

const PRESETS = [
  { label: 'Original', value: NO_DAMAGE },
  { label: 'Noisy', value: { noise: 25, blur: 0, dark: 1 } },
  { label: 'Blurry', value: { noise: 0, blur: 11, dark: 1 } },
  { label: 'Low Light', value: { noise: 0, blur: 0, dark: 0.25 } },
  { label: 'Severe', value: { noise: 25, blur: 9, dark: 0.35 } },
]

export default function PhotoCompare({ capacityLimit, setCapacityLimit }) {
  const [file, setFile] = useState(null)
  const [sourceMeta, setSourceMeta] = useState(null)
  const [damage, setDamage] = useState(NO_DAMAGE)
  const [result, setResult] = useState(null)
  const [cleanRef, setCleanRef] = useState(null)
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState(null)
  const [drag, setDrag] = useState(false)

  const [viewMode, setViewMode] = useState('side')
  const [splitPos, setSplitPos] = useState(50)
  const [opacity, setOpacity] = useState(0.7)
  const [showHeat, setShowHeat] = useState(true)

  const inputRef = useRef(null)
  const splitRef = useRef(null)
  const abortRef = useRef(null)
  const draggingSplit = useRef(false)

  const runInference = async (targetFile, targetDamage, meta) => {
    if (!targetFile) return
    abortRef.current?.abort()
    const ctrl = new AbortController()
    abortRef.current = ctrl
    setLoading(true)
    setError(null)
    try {
      const res = await predict(targetFile, targetDamage, ctrl.signal)
      setResult(res)
      if (!isDamaged(targetDamage)) {
        setCleanRef({
          baseline: res.baseline.count,
          improved: res.improved.count,
          key: meta?.label || targetFile.name,
        })
      }
    } catch (e) {
      if (e.name !== 'AbortError') setError('Could not analyse this image right now. Please try again.')
    } finally {
      if (!ctrl.signal.aborted) setLoading(false)
    }
  }

  useEffect(() => {
    loadExample(EXAMPLES[0])
    return () => abortRef.current?.abort()
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [])

  const loadExample = async (ex) => {
    setError(null)
    setLoading(true)
    try {
      const resp = await fetch(ex.file)
      if (!resp.ok) throw new Error('Could not load example image')
      const blob = await resp.blob()
      const f = new File([blob], `${ex.id}.jpg`, { type: blob.type || 'image/jpeg' })
      setFile(f)
      setSourceMeta(ex)
      setDamage(NO_DAMAGE)
      setCleanRef(null)
      await runInference(f, NO_DAMAGE, ex)
    } catch (e) {
      setLoading(false)
      setError(e.message)
    }
  }

  const handleFile = (f) => {
    if (!f) return
    const meta = { label: f.name, dataset: 'Uploaded photo', trueCount: null, id: null }
    setFile(f)
    setSourceMeta(meta)
    setDamage(NO_DAMAGE)
    setCleanRef(null)
    runInference(f, NO_DAMAGE, meta)
  }

  const applyDamage = (next) => {
    setDamage(next)
    runInference(file, next, sourceMeta)
  }

  const updateSplit = (clientX) => {
    const el = splitRef.current
    if (!el) return
    const rect = el.getBoundingClientRect()
    const pct = ((clientX - rect.left) / rect.width) * 100
    setSplitPos(Math.max(4, Math.min(96, pct)))
  }

  const trueCount = sourceMeta?.trueCount ?? null
  const baseCount = result?.baseline?.count ?? null
  const impCount = result?.improved?.count ?? null

  const baseErr = trueCount != null && baseCount != null ? Math.abs(baseCount - trueCount) : null
  const impErr = trueCount != null && impCount != null ? Math.abs(impCount - trueCount) : null

  const damaged = isDamaged(damage)
  const hasClean = damaged && cleanRef && cleanRef.key === (sourceMeta?.label || file?.name)
  const baseDrop = hasClean && cleanRef.baseline > 0 ? ((baseCount - cleanRef.baseline) / cleanRef.baseline) * 100 : null
  const impDrop = hasClean && cleanRef.improved > 0 ? ((impCount - cleanRef.improved) / cleanRef.improved) * 100 : null

  const overCapacity = capacityLimit > 0 && impCount != null && impCount >= capacityLimit

  return (
    <div className="workspace">
      {/* MAIN COLUMN: Counts -> Heatmaps -> Safety Alert */}
      <div className="section-stack">
        {error && <div className="error-banner">{error}</div>}

        {/* 1. Hero Count Cards */}
        <div className={`count-grid ${trueCount != null ? '' : 'cols-2'}`}>
          <div className="count-card baseline">
            <div className="count-label">
              <span>Original Model</span>
              {baseDrop != null && (
                <span className="pill danger">{baseDrop >= 0 ? '+' : ''}{baseDrop.toFixed(0)}%</span>
              )}
            </div>
            <div className="count-value">
              {baseCount != null ? Math.round(baseCount).toLocaleString() : '—'}
            </div>
            <div className="count-sub">
              {baseErr != null
                ? `Off by ${Math.round(baseErr)} people`
                : 'Estimated people'}
            </div>
          </div>

          <div className="count-card featured">
            <div className="count-label">
              <span>Improved Model</span>
              {impDrop != null && (
                <span className="pill on-dark">{impDrop >= 0 ? '+' : ''}{impDrop.toFixed(0)}%</span>
              )}
            </div>
            <div className="count-value">
              {impCount != null ? Math.round(impCount).toLocaleString() : '—'}
            </div>
            <div className="count-sub">
              {impErr != null
                ? `Off by ${Math.round(impErr)} people`
                : 'Estimated people'}
            </div>
          </div>

          {trueCount != null && (
            <div className="count-card truth">
              <div className="count-label">
                <span>Actual Count</span>
                {baseErr != null && impErr != null && impErr < baseErr && (
                  <span className="pill good">−{(((baseErr - impErr) / baseErr) * 100).toFixed(0)}% error</span>
                )}
              </div>
              <div className="count-value">{trueCount.toLocaleString()}</div>
              <div className="count-sub">{sourceMeta?.label}</div>
            </div>
          )}
        </div>

        {/* 2. Density Heatmaps */}
        <div className="card-flush">
          <div className="stage-toolbar">
            <div style={{ display: 'flex', alignItems: 'center', gap: 14, flexWrap: 'wrap' }}>
              <h2 className="card-title">Crowd Density Heatmaps</h2>
              <div className="segmented" role="group" aria-label="Comparison view">
                <button
                  type="button"
                  className={viewMode === 'side' ? 'active' : ''}
                  onClick={() => setViewMode('side')}
                >
                  <ColumnsIcon width={15} height={15} /> Side by Side
                </button>
                <button
                  type="button"
                  className={viewMode === 'split' ? 'active' : ''}
                  onClick={() => setViewMode('split')}
                >
                  <SplitIcon width={15} height={15} /> Split View
                </button>
              </div>
            </div>

            <div style={{ display: 'flex', alignItems: 'center', gap: 18, flexWrap: 'wrap' }}>
              <div className="legend-bar">
                <span>Low</span>
                <div className="legend-grad" />
                <span>High</span>
              </div>
              <label style={{ display: 'inline-flex', alignItems: 'center', gap: 7, cursor: 'pointer', fontSize: '0.9rem', fontWeight: 500 }}>
                <input type="checkbox" checked={showHeat} onChange={(e) => setShowHeat(e.target.checked)} />
                Show Heatmap
              </label>
              <div style={{ display: 'inline-flex', alignItems: 'center', gap: 9, width: 135 }}>
                <span style={{ fontSize: '0.86rem', color: 'var(--ink-muted)' }}>Opacity</span>
                <input
                  type="range"
                  min={0.15}
                  max={1}
                  step={0.05}
                  value={opacity}
                  onChange={(e) => setOpacity(Number(e.target.value))}
                  disabled={!showHeat}
                />
              </div>
            </div>
          </div>

          <div className="stage-content">
            {viewMode === 'side' ? (
              <div className="heatmap-grid">
                <div className="heatmap-box baseline">
                  <div className="heatmap-box-bar">
                    <span style={{ color: 'var(--split-warm)' }}>Original Model</span>
                    <span className="pill warm num-font">{baseCount != null ? `${Math.round(baseCount)} people` : '—'}</span>
                  </div>
                  <div className="heatmap-canvas">
                    {result?.image && <img src={result.image} alt="Uploaded crowd scene" />}
                    {showHeat && result?.baseline?.heatmap && (
                      <img src={result.baseline.heatmap} alt="Original model density map" style={{ opacity }} />
                    )}
                    {loading && <div className="loading-veil"><span className="spinner" /> Analysing…</div>}
                  </div>
                </div>

                <div className="heatmap-box featured">
                  <div className="heatmap-box-bar">
                    <span style={{ color: 'var(--accent)' }}>Improved Model</span>
                    <span className="pill accent num-font">{impCount != null ? `${Math.round(impCount)} people` : '—'}</span>
                  </div>
                  <div className="heatmap-canvas">
                    {result?.image && <img src={result.image} alt="Uploaded crowd scene" />}
                    {showHeat && result?.improved?.heatmap && (
                      <img src={result.improved.heatmap} alt="Improved model density map" style={{ opacity }} />
                    )}
                    {loading && <div className="loading-veil"><span className="spinner" /> Analysing…</div>}
                  </div>
                </div>
              </div>
            ) : (
              <div
                ref={splitRef}
                className="split-canvas"
                onPointerDown={(e) => {
                  draggingSplit.current = true
                  e.currentTarget.setPointerCapture(e.pointerId)
                  updateSplit(e.clientX)
                }}
                onPointerMove={(e) => { if (draggingSplit.current) updateSplit(e.clientX) }}
                onPointerUp={() => { draggingSplit.current = false }}
              >
                <div className="split-layer">
                  {result?.image && <img src={result.image} alt="Crowd scene" />}
                  {showHeat && result?.improved?.heatmap && (
                    <img src={result.improved.heatmap} alt="Improved model heatmap" style={{ opacity }} />
                  )}
                </div>

                <div className="split-layer" style={{ clipPath: `inset(0 ${100 - splitPos}% 0 0)` }}>
                  {result?.image && <img src={result.image} alt="Crowd scene" />}
                  {showHeat && result?.baseline?.heatmap && (
                    <img src={result.baseline.heatmap} alt="Original model heatmap" style={{ opacity }} />
                  )}
                </div>

                <div className="split-tag left">
                  Original · {baseCount != null ? Math.round(baseCount) : '—'}
                </div>
                <div className="split-tag right">
                  Improved · {impCount != null ? Math.round(impCount) : '—'}
                </div>

                <div className="split-line" style={{ left: `${splitPos}%` }}>
                  <div className="split-handle">↔</div>
                </div>

                {loading && <div className="loading-veil"><span className="spinner" /> Analysing…</div>}
              </div>
            )}
          </div>
        </div>

        {/* 3. Crowd Safety Alert */}
        <div className={`alert-card ${impCount != null ? (overCapacity ? 'danger' : 'safe') : ''}`}>
          <div className="alert-msg">
            {overCapacity ? <AlertIcon width={20} height={20} /> : <CheckCircleIcon width={20} height={20} />}
            {impCount == null
              ? 'Set a safety threshold to monitor overcrowding.'
              : overCapacity
                ? `Capacity Alert — Crowd size exceeds ${capacityLimit} people`
                : `Within Safe Capacity — Below ${capacityLimit} people`}
          </div>
          <div style={{ display: 'inline-flex', alignItems: 'center', gap: 10, color: 'var(--ink-2)' }}>
            <label htmlFor="cap-limit" style={{ fontSize: '0.9rem', fontWeight: 500 }}>Max capacity</label>
            <input
              id="cap-limit"
              type="number"
              min={0}
              step={10}
              value={capacityLimit}
              onChange={(e) => setCapacityLimit(Math.max(0, Number(e.target.value) || 0))}
            />
          </div>
        </div>
      </div>

      {/* RIGHT SIDEBAR: Photo Source & Image Quality Sliders */}
      <aside className="sidebar-stack">
        <div className="card">
          <div className="group-heading">
            <h2><UploadIcon width={18} height={18} /> Choose a Photo</h2>
          </div>

          <div
            className={`dropzone ${drag ? 'drag' : ''}`}
            onClick={() => inputRef.current?.click()}
            onDragOver={(e) => { e.preventDefault(); setDrag(true) }}
            onDragLeave={() => setDrag(false)}
            onDrop={(e) => { e.preventDefault(); setDrag(false); handleFile(e.dataTransfer.files?.[0]) }}
          >
            <input ref={inputRef} type="file" accept="image/*" hidden onChange={(e) => handleFile(e.target.files?.[0])} />
            <strong>Upload your own photo</strong>
            <span>Drag &amp; drop or click to browse</span>
          </div>

          <div style={{ marginTop: 20 }}>
            <p style={{ margin: '0 0 10px', fontSize: '0.9rem', fontWeight: 600, color: 'var(--ink-2)' }}>
              Sample Crowd Scenes
            </p>
            <div className="example-grid">
              {EXAMPLES.map((ex) => (
                <button
                  key={ex.id}
                  type="button"
                  className={`example-card ${sourceMeta?.id === ex.id ? 'active' : ''}`}
                  onClick={() => loadExample(ex)}
                  disabled={loading}
                >
                  <img src={ex.file} alt={ex.label} />
                  <div className="example-caption">
                    <span className="example-name">{ex.label.replace(/\s*\(.+\)/, '')}</span>
                    <span className="example-gt">{ex.trueCount} people</span>
                  </div>
                </button>
              ))}
            </div>
          </div>
        </div>

        <div className="card">
          <div className="group-heading">
            <h2><SlidersIcon width={18} height={18} /> Image Conditions</h2>
            <button
              type="button"
              className="btn ghost"
              onClick={() => applyDamage(NO_DAMAGE)}
              disabled={!damaged || loading}
            >
              <RefreshIcon width={14} height={14} /> Reset
            </button>
          </div>

          <div style={{ display: 'flex', flexDirection: 'column', gap: 18 }}>
            <div className="control-field">
              <div className="control-row">
                <label htmlFor="s-noise">Camera Noise</label>
                <output>{damage.noise === 0 ? 'Off' : `σ ${damage.noise}`}</output>
              </div>
              <input
                id="s-noise"
                type="range"
                min={0}
                max={50}
                step={5}
                value={damage.noise}
                onChange={(e) => setDamage((d) => ({ ...d, noise: Number(e.target.value) }))}
              />
            </div>

            <div className="control-field">
              <div className="control-row">
                <label htmlFor="s-blur">Motion / Focus Blur</label>
                <output>{damage.blur < 3 ? 'Off' : `${damage.blur} px`}</output>
              </div>
              <input
                id="s-blur"
                type="range"
                min={0}
                max={21}
                step={2}
                value={damage.blur}
                onChange={(e) => {
                  const v = Number(e.target.value)
                  setDamage((d) => ({ ...d, blur: v === 1 ? 3 : v }))
                }}
              />
            </div>

            <div className="control-field">
              <div className="control-row">
                <label htmlFor="s-dark">Brightness</label>
                <output>{Math.round(damage.dark * 100)}%</output>
              </div>
              <input
                id="s-dark"
                type="range"
                min={0.15}
                max={1.0}
                step={0.05}
                value={damage.dark}
                onChange={(e) => setDamage((d) => ({ ...d, dark: Number(e.target.value) }))}
              />
            </div>

            <button
              type="button"
              className="btn primary"
              style={{ width: '100%', padding: '12px 16px' }}
              onClick={() => runInference(file, damage, sourceMeta)}
              disabled={!file || loading}
            >
              {loading ? <><span className="spinner" /> Updating…</> : 'Apply & Compare'}
            </button>

            <div className="chip-row">
              {PRESETS.map((p) => {
                const active =
                  damage.noise === p.value.noise &&
                  damage.blur === p.value.blur &&
                  Math.abs(damage.dark - p.value.dark) < 0.01
                return (
                  <button
                    key={p.label}
                    type="button"
                    className={`chip ${active ? 'active' : ''}`}
                    onClick={() => applyDamage(p.value)}
                    disabled={!file || loading}
                  >
                    {p.label}
                  </button>
                )
              })}
            </div>
          </div>
        </div>
      </aside>
    </div>
  )
}
