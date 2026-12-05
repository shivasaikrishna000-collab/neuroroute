import React, { useEffect, useState } from 'react'
import { Activity, Cpu, Database, Layers } from 'lucide-react'
import QueryPlayground from './components/QueryPlayground.jsx'
import DagVisualizer from './components/DagVisualizer.jsx'
import WaterfallTrace from './components/WaterfallTrace.jsx'
import BenchmarkPanel from './components/BenchmarkPanel.jsx'

export default function App() {
  const [tab, setTab] = useState('playground')
  const [health, setHealth] = useState(null)
  const [presets, setPresets] = useState([])
  const [query, setQuery] = useState('What is the capital of France?')
  const [attachment, setAttachment] = useState(null)
  const [maxCost, setMaxCost] = useState(0.05)
  const [maxLatency, setMaxLatency] = useState(5000)
  const [minConfidence, setMinConfidence] = useState('')
  const [loading, setLoading] = useState(false)
  const [result, setResult] = useState(null)
  const [compareResult, setCompareResult] = useState(null)
  const [benchmark, setBenchmark] = useState(null)
  const [loadingBench, setLoadingBench] = useState(false)
  const [optimizer, setOptimizer] = useState(null)
  const [traces, setTraces] = useState([])

  const refreshMetadata = async () => {
    try {
      const [h, p, o, t] = await Promise.all([
        fetch('/api/health').then((r) => r.json()),
        fetch('/api/presets').then((r) => r.json()),
        fetch('/api/optimizer').then((r) => r.json()),
        fetch('/api/traces?limit=15').then((r) => r.json()),
      ])
      setHealth(h)
      setPresets(p.presets || [])
      setOptimizer(o)
      setTraces(t.recent || [])
    } catch {
      // ignore initial connection jitter
    }
  }

  useEffect(() => {
    refreshMetadata()
  }, [])

  const buildPayload = () => ({
    query,
    attachments: attachment ? [attachment] : [],
    budget: {
      max_cost_usd: Number(maxCost) || 0.05,
      max_latency_ms: Number(maxLatency) || 5000,
      max_escalations: 2,
      min_confidence: minConfidence ? Number(minConfidence) : null,
    },
    mode: 'auto',
  })

  const runAdaptive = async () => {
    setLoading(true)
    setCompareResult(null)
    try {
      const res = await fetch('/api/route', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(buildPayload()),
      }).then((r) => r.json())
      setResult(res)
      refreshMetadata()
    } finally {
      setLoading(false)
    }
  }

  const runCompare = async () => {
    setLoading(true)
    try {
      const res = await fetch('/api/compare', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(buildPayload()),
      }).then((r) => r.json())
      setResult(res.neuroroute)
      setCompareResult(res)
      refreshMetadata()
    } finally {
      setLoading(false)
    }
  }

  const runBenchmark = async () => {
    setLoadingBench(true)
    try {
      const res = await fetch('/api/benchmark?mode=local_hybrid', { method: 'POST' }).then((r) => r.json())
      setBenchmark(res)
      refreshMetadata()
    } finally {
      setLoadingBench(false)
    }
  }

  const runOptimizeStep = async () => {
    const res = await fetch('/api/optimizer/step', { method: 'POST' }).then((r) => r.json())
    setOptimizer(res)
  }

  return (
    <div className="app-shell">
      <header className="topbar">
        <div className="brand">
          <div className="brand-icon">NR</div>
          <div>
            <div style={{ fontSize: 18, fontWeight: 800 }}>NeuroRoute</div>
            <div style={{ fontSize: 12, color: 'var(--muted)' }}>
              Self-Optimizing Adaptive AI Inference Architecture
            </div>
          </div>
        </div>

        <div className="tabs">
          <button
            type="button"
            className={`tab-btn ${tab === 'playground' ? 'active' : ''}`}
            onClick={() => setTab('playground')}
          >
            <Cpu size={14} /> Live DAG Router
          </button>
          <button
            type="button"
            className={`tab-btn ${tab === 'benchmark' ? 'active' : ''}`}
            onClick={() => setTab('benchmark')}
          >
            <Activity size={14} /> Benchmarks & Self-Optimizer
          </button>
          <button
            type="button"
            className={`tab-btn ${tab === 'telemetry' ? 'active' : ''}`}
            onClick={() => setTab('telemetry')}
          >
            <Database size={14} /> Telemetry Log
          </button>
        </div>

        {health && (
          <div style={{ display: 'flex', gap: 8, alignItems: 'center' }}>
            <span className="pill green">RAG Docs: {health.rag_docs}</span>
            <span className="pill blue">
              Avg Cost Savings: {health.telemetry?.cumulative_cost_savings_pct ?? 0}%
            </span>
          </div>
        )}
      </header>

      {tab === 'playground' && (
        <div className="grid-2">
          <div style={{ display: 'grid', gap: 16 }}>
            <QueryPlayground
              query={query}
              setQuery={setQuery}
              presets={presets}
              attachment={attachment}
              setAttachment={setAttachment}
              maxCost={maxCost}
              setMaxCost={setMaxCost}
              maxLatency={maxLatency}
              setMaxLatency={setMaxLatency}
              minConfidence={minConfidence}
              setMinConfidence={setMinConfidence}
              loading={loading}
              onRunAdaptive={runAdaptive}
              onRunCompare={runCompare}
            />

            {result && (
              <div className="card">
                <div className="card-title">
                  <span>Complexity Estimate</span>
                  <span
                    className={`pill ${
                      result.estimate.risk_level === 'high'
                        ? 'red'
                        : result.estimate.risk_level === 'medium'
                        ? 'amber'
                        : 'green'
                    }`}
                  >
                    Risk: {result.estimate.risk_level.toUpperCase()}
                  </span>
                </div>
                <div style={{ display: 'flex', flexWrap: 'wrap', gap: 6, marginBottom: 10 }}>
                  <span className="pill">Score: {result.estimate.complexity_score}</span>
                  <span className="pill">Est. Overhead: {result.estimate.estimation_latency_ms} ms</span>
                  {result.estimate.needs_rag && <span className="pill blue">RAG</span>}
                  {result.estimate.needs_tool && <span className="pill amber">Tool Sandbox</span>}
                  {result.estimate.needs_multimodal && <span className="pill blue">Multimodal</span>}
                  {result.estimate.requires_verification && <span className="pill red">Verifier</span>}
                </div>
                <ul style={{ margin: 0, paddingLeft: 18, fontSize: 12.5, color: 'var(--muted)' }}>
                  {result.estimate.rationale.map((r, i) => (
                    <li key={i} style={{ marginBottom: 4 }}>{r}</li>
                  ))}
                </ul>
              </div>
            )}
          </div>

          <div style={{ display: 'grid', gap: 18 }}>
            {result && (
              <div className="kpi-row" style={{ marginBottom: 0 }}>
                <div className="kpi">
                  <div className="kpi-label">Total Latency</div>
                  <div className="kpi-val" style={{ color: '#38bdf8' }}>
                    {result.total_latency_ms} ms
                  </div>
                </div>
                <div className="kpi">
                  <div className="kpi-label">Inference Cost</div>
                  <div className="kpi-val" style={{ color: '#4ade80' }}>
                    ${result.total_cost_usd.toFixed(5)}
                  </div>
                </div>
                <div className="kpi">
                  <div className="kpi-label">Cost Savings vs Large</div>
                  <div className="kpi-val" style={{ color: '#a78bfa' }}>
                    {result.cost_savings_pct}%
                  </div>
                </div>
                <div className="kpi">
                  <div className="kpi-label">Stopping Decision</div>
                  <div className="kpi-val" style={{ fontSize: 15, paddingTop: 4 }}>
                    {result.early_terminated
                      ? 'Early Terminated'
                      : result.escalations.length
                      ? `Escalated (${result.escalations.length}x)`
                      : 'Completed'}
                  </div>
                </div>
              </div>
            )}

            <DagVisualizer dag={result?.dag} traces={result?.traces} confidence={result?.confidence} />

            {result && (
              <div className="card">
                <div className="card-title">
                  <span>Synthesized Output</span>
                  <span className="pill">{result.mode_used}</span>
                </div>
                <div style={{ whiteSpace: 'pre-wrap', lineHeight: 1.55, fontSize: 14 }}>{result.answer}</div>
                {result.citations?.length > 0 && (
                  <div style={{ marginTop: 12, paddingTop: 10, borderTop: '1px solid var(--border)', display: 'flex', flexWrap: 'wrap', gap: 6 }}>
                    {result.citations.map((c) => (
                      <span className="pill blue" key={c.doc_id}>
                        [{c.doc_id}] {c.title} (sim {c.score})
                      </span>
                    ))}
                  </div>
                )}
              </div>
            )}

            {compareResult && (
              <div className="card">
                <div className="card-title">
                  <span style={{ display: 'flex', alignItems: 'center', gap: 6 }}>
                    <Layers size={14} /> Side-by-Side Comparison: NeuroRoute vs Fixed Large Baseline
                  </span>
                </div>
                <table>
                  <thead>
                    <tr>
                      <th>Metric</th>
                      <th>NeuroRoute (Adaptive)</th>
                      <th>Fixed Large Baseline</th>
                    </tr>
                  </thead>
                  <tbody>
                    <tr>
                      <td>Pathway</td>
                      <td>{compareResult.neuroroute.pathway_label}</td>
                      <td>{compareResult.fixed_large.pathway_label}</td>
                    </tr>
                    <tr>
                      <td>Latency</td>
                      <td style={{ color: '#4ade80', fontWeight: 700 }}>{compareResult.neuroroute.total_latency_ms} ms</td>
                      <td>{compareResult.fixed_large.total_latency_ms} ms</td>
                    </tr>
                    <tr>
                      <td>Cost</td>
                      <td style={{ color: '#4ade80', fontWeight: 700 }}>${compareResult.neuroroute.total_cost_usd.toFixed(5)}</td>
                      <td>${compareResult.fixed_large.total_cost_usd.toFixed(5)}</td>
                    </tr>
                    <tr>
                      <td>Confidence</td>
                      <td>{(compareResult.neuroroute.confidence.overall * 100).toFixed(1)}%</td>
                      <td>{(compareResult.fixed_large.confidence.overall * 100).toFixed(1)}%</td>
                    </tr>
                  </tbody>
                </table>
              </div>
            )}

            <WaterfallTrace traces={result?.traces} escalations={result?.escalations} />
          </div>
        </div>
      )}

      {tab === 'benchmark' && (
        <BenchmarkPanel
          benchmark={benchmark}
          optimizer={optimizer}
          loadingBench={loadingBench}
          onRunBenchmark={runBenchmark}
          onOptimizeStep={runOptimizeStep}
        />
      )}

      {tab === 'telemetry' && (
        <div className="card">
          <div className="card-title">
            <span>Recent Inference Traces</span>
            <button type="button" className="btn btn-secondary" onClick={refreshMetadata}>
              Refresh
            </button>
          </div>
          <table>
            <thead>
              <tr>
                <th>Request ID</th>
                <th>Query</th>
                <th>Pathway</th>
                <th>Risk</th>
                <th>Confidence</th>
                <th>Latency</th>
                <th>Cost</th>
              </tr>
            </thead>
            <tbody>
              {traces.map((t) => (
                <tr key={t.request_id}>
                  <td style={{ fontFamily: 'monospace', fontSize: 12 }}>{t.request_id}</td>
                  <td style={{ maxWidth: 320, overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap' }}>
                    {t.query}
                  </td>
                  <td>{t.pathway_label}</td>
                  <td>{t.risk_level}</td>
                  <td>{(t.confidence * 100).toFixed(1)}%</td>
                  <td>{t.latency_ms} ms</td>
                  <td>${Number(t.cost_usd).toFixed(5)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </div>
  )
}
