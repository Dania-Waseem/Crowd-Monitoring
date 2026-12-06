import React from 'react'
import {
  Area,
  AreaChart,
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  Legend,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts'
import { PCT_OF_MEAN, PRESERVATION, TEST_MAE } from '../data/results'

const IMAGES_IMPROVED = [
  { dataset: 'UCF_CC_50 (Unseen)', pct: 94.0, color: '#162447' },
  { dataset: 'ShanghaiTech A', pct: 89.0, color: '#3b5284' },
  { dataset: 'ShanghaiTech B', pct: 84.2, color: '#b57c1a' },
  { dataset: 'Beijing-BRT', pct: 45.7, color: '#c85a32' },
]

// Density scaling story: sparse -> medium -> dense -> extreme
const DENSITY_CURVE = [
  { stage: 'Sparse (BRT · 13)', baseline: 17.9, improved: 16.1 },
  { stage: 'Street (SHB · 124)', baseline: 24.4, improved: 13.5 },
  { stage: 'Dense (SHA · 434)', baseline: 56.2, improved: 15.6 },
  { stage: 'Extreme (UCF · 1279)', baseline: 85.4, improved: 31.4 },
]

// Hardest subsets: % error reduction achieved on each dense/worst subset
const SUBSET_GAINS = [
  { subset: 'SHA Dense Third', drop: 76.2, color: '#162447' },
  { subset: 'SHA Worst 10%', drop: 76.1, color: '#2b4070' },
  { subset: 'UCF Dense Third', drop: 67.0, color: '#b57c1a' },
  { subset: 'SHB Worst 10%', drop: 58.0, color: '#d49a35' },
  { subset: 'SHB Dense Third', drop: 48.3, color: '#c85a32' },
  { subset: 'BRT Dense Third', drop: 35.2, color: '#e07a4f' },
]

const PRESERVE_CHART = PRESERVATION.map((p) => ({
  dataset: p.dataset,
  original: p.start,
  improved: p.improved,
}))

const TOOLTIP_STYLE = {
  background: '#ffffff',
  border: '1px solid #dce1ea',
  borderRadius: 10,
  boxShadow: '0 8px 20px rgba(16,27,51,0.1)',
  fontSize: 14,
}

export default function ResultsTab() {
  return (
    <div className="section-stack">
      {/* 1. Big At-a-Glance Hero Cards */}
      <div className="grid-4">
        <div className="count-card featured">
          <div className="count-label">
            <span>ShanghaiTech A</span>
            <span className="pill on-dark">Dense</span>
          </div>
          <div className="count-value">−72.2%</div>
          <div className="count-sub">MAE 243.8 → 67.7</div>
        </div>

        <div className="count-card truth">
          <div className="count-label">
            <span>UCF_CC_50</span>
            <span className="pill berry">Unseen</span>
          </div>
          <div className="count-value">−63.2%</div>
          <div className="count-sub">MAE 1,092.8 → 402.0</div>
        </div>

        <div className="count-card">
          <div className="count-label">
            <span>ShanghaiTech B</span>
            <span className="pill accent">Street</span>
          </div>
          <div className="count-value" style={{ color: 'var(--accent)' }}>−44.8%</div>
          <div className="count-sub">MAE 30.3 → 16.8</div>
        </div>

        <div className="count-card baseline">
          <div className="count-label">
            <span>Beijing-BRT</span>
            <span className="pill warm">Sparse</span>
          </div>
          <div className="count-value">−10.0%</div>
          <div className="count-sub">MAE 2.33 → 2.10</div>
        </div>
      </div>

      {/* 2. Row 1: Density Scaling Area Chart + Share of Images Improved */}
      <div className="grid-2">
        <div className="card-flush">
          <div className="card-header">
            <div>
              <h2 className="card-title">Error Growth Across Crowd Density</h2>
              <p className="card-desc">Original model error climbs to 85% on extreme crowds; improved model stays controlled.</p>
            </div>
          </div>
          <div style={{ padding: '24px 22px 18px' }}>
            <div style={{ width: '100%', height: 340 }}>
              <ResponsiveContainer>
                <AreaChart data={DENSITY_CURVE} margin={{ top: 12, right: 20, left: -4, bottom: 8 }}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#e5e7eb" vertical={false} />
                  <XAxis dataKey="stage" stroke="#6b7280" tick={{ fontSize: 12 }} />
                  <YAxis stroke="#6b7280" tick={{ fontSize: 13 }} unit="%" />
                  <Tooltip contentStyle={TOOLTIP_STYLE} formatter={(v) => `${v}% error`} />
                  <Legend wrapperStyle={{ fontSize: 14, paddingTop: 10 }} />
                  <Area
                    type="monotone"
                    dataKey="baseline"
                    name="Original Model"
                    stroke="#c85a32"
                    fill="#f8d8cc"
                    fillOpacity={0.55}
                    strokeWidth={3}
                  />
                  <Area
                    type="monotone"
                    dataKey="improved"
                    name="Improved Model"
                    stroke="#162447"
                    fill="#c8d4ea"
                    fillOpacity={0.65}
                    strokeWidth={3}
                  />
                </AreaChart>
              </ResponsiveContainer>
            </div>
          </div>
        </div>

        <div className="card-flush">
          <div className="card-header">
            <div>
              <h2 className="card-title">Share of Test Photos Improved (%)</h2>
              <p className="card-desc">Percentage of individual images where the improved model has lower error.</p>
            </div>
          </div>
          <div style={{ padding: '24px 26px 18px' }}>
            <div style={{ width: '100%', height: 340 }}>
              <ResponsiveContainer>
                <BarChart data={IMAGES_IMPROVED} layout="vertical" margin={{ top: 8, right: 32, left: 16, bottom: 8 }}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#e5e7eb" horizontal={false} />
                  <XAxis type="number" domain={[0, 100]} stroke="#6b7280" tick={{ fontSize: 13 }} unit="%" />
                  <YAxis type="category" dataKey="dataset" width={150} stroke="#374151" tick={{ fontSize: 13, fontWeight: 600 }} />
                  <Tooltip contentStyle={TOOLTIP_STYLE} formatter={(v) => `${v}% of images`} />
                  <Bar dataKey="pct" name="Images Improved" radius={[0, 8, 8, 0]} maxBarSize={36}>
                    {IMAGES_IMPROVED.map((entry) => (
                      <Cell key={entry.dataset} fill={entry.color} />
                    ))}
                  </Bar>
                </BarChart>
              </ResponsiveContainer>
            </div>
          </div>
        </div>
      </div>

      {/* 3. Row 2: Hardest Subsets Error Reduction + Original Video Benchmarks */}
      <div className="grid-2">
        <div className="card-flush">
          <div className="card-header">
            <div>
              <h2 className="card-title">Error Reduction on Hardest Subsets (%)</h2>
              <p className="card-desc">Biggest gains occur on the densest third and worst 10% failure cases.</p>
            </div>
          </div>
          <div style={{ padding: '24px 24px 18px' }}>
            <div style={{ width: '100%', height: 330 }}>
              <ResponsiveContainer>
                <BarChart data={SUBSET_GAINS} layout="vertical" margin={{ top: 6, right: 28, left: 16, bottom: 6 }}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#e5e7eb" horizontal={false} />
                  <XAxis type="number" domain={[0, 100]} stroke="#6b7280" tick={{ fontSize: 13 }} unit="%" />
                  <YAxis type="category" dataKey="subset" width={130} stroke="#374151" tick={{ fontSize: 13, fontWeight: 600 }} />
                  <Tooltip contentStyle={TOOLTIP_STYLE} formatter={(v) => `−${v}% MAE`} />
                  <Bar dataKey="drop" name="MAE Reduction" radius={[0, 7, 7, 0]} maxBarSize={28}>
                    {SUBSET_GAINS.map((entry) => (
                      <Cell key={entry.subset} fill={entry.color} />
                    ))}
                  </Bar>
                </BarChart>
              </ResponsiveContainer>
            </div>
          </div>
        </div>

        <div className="card-flush">
          <div className="card-header">
            <div>
              <h2 className="card-title">Original Video Benchmarks (MAE)</h2>
              <p className="card-desc">Lower error on Mall (−18.9%) and Venice (−21.4%) while preserving general accuracy.</p>
            </div>
          </div>
          <div style={{ padding: '24px 22px 18px' }}>
            <div style={{ width: '100%', height: 330 }}>
              <ResponsiveContainer>
                <BarChart data={PRESERVE_CHART} margin={{ top: 10, right: 16, left: -4, bottom: 8 }}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#e5e7eb" vertical={false} />
                  <XAxis dataKey="dataset" stroke="#6b7280" tick={{ fontSize: 13 }} />
                  <YAxis stroke="#6b7280" tick={{ fontSize: 13 }} />
                  <Tooltip contentStyle={TOOLTIP_STYLE} formatter={(v) => `${v} MAE`} />
                  <Legend wrapperStyle={{ fontSize: 14, paddingTop: 10 }} />
                  <Bar dataKey="original" name="Original Model" fill="#8c9bb8" radius={[6, 6, 0, 0]} maxBarSize={42} />
                  <Bar dataKey="improved" name="Improved Model" fill="#b57c1a" radius={[6, 6, 0, 0]} maxBarSize={42} />
                </BarChart>
              </ResponsiveContainer>
            </div>
          </div>
        </div>
      </div>

      {/* 4. Method Diagram + Visual Gallery */}
      <div className="card-flush">
        <div className="card-header">
          <div>
            <h2 className="card-title">Method Overview</h2>
            <p className="card-desc">End-to-end improvement pipeline targeting dense crowds, image degradation, occlusion, and low light.</p>
          </div>
        </div>
        <div className="figure-pad">
          <img src="/results/method_diagram.png" alt="Method pipeline diagram" className="figure-img" />
        </div>
      </div>

      <div className="card-flush">
        <div className="card-header">
          <div>
            <h2 className="card-title">Visual Comparison — Hardest Dense Crowds</h2>
            <p className="card-desc">Top-4 images where the original model missed the most people, compared with predicted density maps.</p>
          </div>
        </div>
        <div className="figure-pad">
          <img src="/results/gallery_SHA.png" alt="Density map comparison on dense crowds" className="figure-img" />
        </div>
      </div>

      {/* 5. Single Clean Reference Table for Exact Numbers */}
      <div className="card-flush">
        <div className="card-header">
          <div>
            <h2 className="card-title">Exact Benchmark Numbers (MAE)</h2>
            <p className="card-desc">Key summary table across all four test datasets.</p>
          </div>
        </div>
        <div className="table-wrap">
          <table>
            <thead>
              <tr>
                <th>Dataset</th>
                <th className="num">Original Model</th>
                <th className="num">Improved Model</th>
                <th className="num">Change</th>
                <th className="num">Images Improved</th>
                <th>Significance</th>
              </tr>
            </thead>
            <tbody>
              {TEST_MAE.map((r) => (
                <tr key={r.dataset}>
                  <td><strong>{r.dataset}</strong></td>
                  <td className="num">{r.baseline.toFixed(2)}</td>
                  <td className="num" style={{ color: 'var(--accent)', fontWeight: 700 }}>{r.improved.toFixed(2)}</td>
                  <td className="num"><span className="pill good">{r.change.toFixed(1)}%</span></td>
                  <td className="num">{r.better.toFixed(1)}%</td>
                  <td>
                    <span className={`pill ${r.sig === 'yes' ? 'good' : ''}`}>
                      {r.sig === 'yes' ? 'Significant (p < 0.001)' : 'Not significant'}
                    </span>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  )
}
