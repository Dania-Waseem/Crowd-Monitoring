import React, { useState } from 'react'
import { ChartIcon, ImageIcon, VideoIcon } from './components/Icons'
import PhotoCompare from './components/PhotoCompare'
import ResultsTab from './components/ResultsTab'
import VideoTab from './components/VideoTab'

export default function App() {
  const [tab, setTab] = useState('photo')
  const [capacityLimit, setCapacityLimit] = useState(100)

  return (
    <>
      <header className="topbar">
        <div className="topbar-inner">
          <h1 className="brand-title">Crowd Monitoring</h1>

          <nav className="nav-tabs" aria-label="Main navigation">
            <button
              type="button"
              className={`nav-tab ${tab === 'photo' ? 'active' : ''}`}
              onClick={() => setTab('photo')}
            >
              <ImageIcon width={19} height={19} /> Photo Analysis
            </button>
            <button
              type="button"
              className={`nav-tab ${tab === 'video' ? 'active' : ''}`}
              onClick={() => setTab('video')}
            >
              <VideoIcon width={19} height={19} /> Video Analysis
            </button>
            <button
              type="button"
              className={`nav-tab ${tab === 'results' ? 'active' : ''}`}
              onClick={() => setTab('results')}
            >
              <ChartIcon width={19} height={19} /> Benchmark Results
            </button>
          </nav>
        </div>
      </header>

      <main className="page">
        {tab === 'photo' && (
          <PhotoCompare capacityLimit={capacityLimit} setCapacityLimit={setCapacityLimit} />
        )}
        {tab === 'video' && (
          <VideoTab capacityLimit={capacityLimit} setCapacityLimit={setCapacityLimit} />
        )}
        {tab === 'results' && <ResultsTab />}
      </main>
    </>
  )
}
