import React, { useRef, useState } from 'react'
import {
  CartesianGrid,
  Legend,
  Line,
  LineChart,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts'
import { MOCK, videoStream } from '../api'
import { AlertIcon, CheckCircleIcon, SlidersIcon, UploadIcon } from './Icons'

export default function VideoTab({ capacityLimit, setCapacityLimit }) {
  const [file, setFile] = useState(null)
  const [every, setEvery] = useState(1.0)
  const [maxSamples, setMaxSamples] = useState(20)
  const [samples, setSamples] = useState([])
  const [info, setInfo] = useState(null)
  const [running, setRunning] = useState(false)
  const [error, setError] = useState(null)

  const inputRef = useRef(null)
  const abortRef = useRef(null)

  const start = async () => {
    if (!file && !MOCK) return
    abortRef.current?.abort()
    const ctrl = new AbortController()
    abortRef.current = ctrl
    setRunning(true)
    setError(null)
    setSamples([])
    setInfo(null)
    try {
      await videoStream(
        file,
        every,
        maxSamples,
        (ev) => {
          if (ev.type === 'info') setInfo(ev)
          else if (ev.type === 'sample') setSamples((prev) => [...prev, ev])
        },
        ctrl.signal
      )
    } catch (e) {
      if (e.name !== 'AbortError') setError('Could not process this video clip. Please try a shorter MP4.')
    } finally {
      if (!ctrl.signal.aborted) setRunning(false)
    }
  }

  const stop = () => {
    abortRef.current?.abort()
    setRunning(false)
  }

  const latest = samples[samples.length - 1]
  const peakImproved = samples.length ? Math.max(...samples.map((s) => s.improved)) : null
  const alertFrames = samples.filter((s) => capacityLimit > 0 && s.improved >= capacityLimit).length
  const overCapacity = alertFrames > 0

  return (
    <div className="workspace">
      {/* MAIN COLUMN */}
      <div className="section-stack">
        {error && <div className="error-banner">{error}</div>}

        <div className="count-grid">
          <div className="count-card baseline">
            <div className="count-label"><span>Original Model</span></div>
            <div className="count-value">{latest ? Math.round(latest.baseline) : '—'}</div>
            <div className="count-sub">{latest ? `At ${latest.t.toFixed(1)}s` : 'Latest frame'}</div>
          </div>

          <div className="count-card featured">
            <div className="count-label"><span>Improved Model</span></div>
            <div className="count-value">{latest ? Math.round(latest.improved) : '—'}</div>
            <div className="count-sub">{peakImproved != null ? `Peak: ${Math.round(peakImproved)} people` : 'Latest frame'}</div>
          </div>

          <div className="count-card">
            <div className="count-label"><span>Capacity Alerts</span></div>
            <div className="count-value" style={{ color: overCapacity ? 'var(--crimson)' : 'var(--good)' }}>
              {samples.length ? `${alertFrames} / ${samples.length}` : '—'}
            </div>
            <div className="count-sub">
              {info?.duration ? `Clip length: ${info.duration.toFixed(1)}s` : `Limit: ${capacityLimit} people`}
            </div>
          </div>
        </div>

        <div className="card-flush">
          <div className="card-header">
            <div>
              <h2 className="card-title">Crowd Count Over Time</h2>
              <p className="card-desc">Live people count across sampled video frames compared against your capacity limit.</p>
            </div>
          </div>
          <div style={{ padding: '24px 24px 20px' }}>
            <div style={{ width: '100%', height: 390 }}>
              {samples.length > 0 ? (
                <ResponsiveContainer>
                  <LineChart data={samples} margin={{ top: 18, right: 24, left: 0, bottom: 8 }}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" vertical={false} />
                    <XAxis dataKey="t" stroke="#64748b" tick={{ fontSize: 13 }} unit="s" />
                    <YAxis stroke="#64748b" tick={{ fontSize: 13 }} />
                    <Tooltip
                      contentStyle={{
                        background: '#ffffff',
                        border: '1px solid #d8dfe9',
                        borderRadius: 10,
                        boxShadow: '0 6px 18px rgba(15,23,42,0.1)',
                        fontSize: 14,
                      }}
                      formatter={(v) => `${Math.round(v)} people`}
                      labelFormatter={(l) => `Time: ${l}s`}
                    />
                    <Legend wrapperStyle={{ fontSize: 14, paddingTop: 8 }} />
                    {capacityLimit > 0 && (
                      <ReferenceLine
                        y={capacityLimit}
                        stroke="#dc2626"
                        strokeWidth={2}
                        strokeDasharray="6 4"
                        label={{ value: `Max capacity (${capacityLimit})`, fill: '#b91c1c', fontSize: 13, fontWeight: 600, position: 'insideTopRight' }}
                      />
                    )}
                    <Line type="monotone" dataKey="baseline" name="Original Model" stroke="#c85a32" strokeWidth={2.5} dot={{ r: 3.5 }} />
                    <Line type="monotone" dataKey="improved" name="Improved Model" stroke="#162447" strokeWidth={3} dot={{ r: 4 }} />
                  </LineChart>
                </ResponsiveContainer>
              ) : (
                <div style={{ height: '100%', display: 'grid', placeItems: 'center', color: 'var(--ink-muted)', fontSize: '1rem' }}>
                  {running ? 'Analysing first frame…' : 'Select a short video clip and start analysis to plot crowd flow.'}
                </div>
              )}
            </div>
          </div>
        </div>

        <div className={`alert-card ${samples.length ? (overCapacity ? 'danger' : 'safe') : ''}`}>
          <div className="alert-msg">
            {overCapacity ? <AlertIcon width={20} height={20} /> : <CheckCircleIcon width={20} height={20} />}
            {!samples.length
              ? 'Frames exceeding your capacity limit will be flagged here.'
              : overCapacity
                ? `Capacity Alert — Exceeded ${capacityLimit} people in ${alertFrames} of ${samples.length} frames (peak ${Math.round(peakImproved)})`
                : `Within Safe Capacity — Peak of ${Math.round(peakImproved)} stayed below ${capacityLimit} people`}
          </div>
        </div>
      </div>

      {/* RIGHT SIDEBAR */}
      <aside className="sidebar-stack">
        <div className="card">
          <div className="group-heading">
            <h2><UploadIcon width={18} height={18} /> Video Clip</h2>
          </div>
          <div className="dropzone" onClick={() => inputRef.current?.click()}>
            <input
              ref={inputRef}
              type="file"
              accept="video/*"
              hidden
              onChange={(e) => { const f = e.target.files?.[0]; if (f) setFile(f) }}
            />
            <strong>{file ? file.name : 'Upload a short video'}</strong>
            <span>{file ? `${(file.size / 1e6).toFixed(1)} MB ready` : 'MP4, MOV or WebM (up to 30 MB)'}</span>
          </div>
        </div>

        <div className="card">
          <div className="group-heading">
            <h2><SlidersIcon width={18} height={18} /> Settings</h2>
          </div>

          <div style={{ display: 'flex', flexDirection: 'column', gap: 18 }}>
            <div className="control-field">
              <div className="control-row">
                <label htmlFor="v-every">Check every</label>
                <output>{every.toFixed(1)} s</output>
              </div>
              <input id="v-every" type="range" min={0.5} max={5} step={0.5} value={every} onChange={(e) => setEvery(Number(e.target.value))} />
            </div>

            <div className="control-field">
              <div className="control-row">
                <label htmlFor="v-max">Frames to sample</label>
                <output>{maxSamples}</output>
              </div>
              <input id="v-max" type="range" min={5} max={40} step={5} value={maxSamples} onChange={(e) => setMaxSamples(Number(e.target.value))} />
            </div>

            <div className="control-row">
              <label htmlFor="v-limit">Max capacity</label>
              <input
                id="v-limit"
                type="number"
                min={0}
                step={10}
                value={capacityLimit}
                onChange={(e) => setCapacityLimit(Math.max(0, Number(e.target.value) || 0))}
              />
            </div>

            <button
              type="button"
              className="btn primary"
              style={{ width: '100%', padding: '12px 16px' }}
              onClick={start}
              disabled={running || (!file && !MOCK)}
            >
              {running
                ? <><span className="spinner" /> Analysing ({samples.length}/{maxSamples})…</>
                : MOCK && !file ? 'Run Sample Video' : 'Start Analysis'}
            </button>

            {running && (
              <button type="button" className="btn" style={{ width: '100%' }} onClick={stop}>
                Stop
              </button>
            )}
          </div>
        </div>
      </aside>
    </div>
  )
}
