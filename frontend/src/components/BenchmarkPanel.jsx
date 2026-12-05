import React from 'react'
import { BarChart3, Sparkles, RefreshCw } from 'lucide-react'

const PIPELINE_COLORS = {
  fixed_small: '#64748b',
  fixed_large: '#f43f5e',
  fixed_full: '#f59e0b',
  neuroroute: '#22c55e',
}

export default function BenchmarkPanel({
  benchmark,
  optimizer,
  loadingBench,
  onRunBenchmark,
  onOptimizeStep,
}) {
  return (
    <div style={{ display: 'grid', gap: 20 }}>
      <div className="card">
        <div className="card-title">
          <span style={{ display: 'flex', alignItems: 'center', gap: 6 }}>
            <BarChart3 size={15} /> Fixed Pipelines vs NeuroRoute Benchmark (20 Multi-Domain Cases)
          </span>
          <button type="button" className="btn btn-primary" disabled={loadingBench} onClick={onRunBenchmark}>
            <RefreshCw size={14} /> {loadingBench ? 'Running 80 Evaluations…' : 'Run Full Benchmark'}
          </button>
        </div>

        {!benchmark ? (
          <div style={{ color: 'var(--muted)', padding: '24px 0', textAlign: 'center' }}>
            Click <strong>Run Full Benchmark</strong> to evaluate Fixed Small, Fixed Large, Fixed Full, and NeuroRoute side-by-side across Easy, RAG, Tool, Multimodal, and High-Risk workloads.
          </div>
        ) : (
          <>
            <div className="kpi-row">
              <div className="kpi">
                <div className="kpi-label">Cost Reduction vs Fixed Large</div>
                <div className="kpi-val" style={{ color: '#4ade80' }}>
                  {benchmark.cost_reduction_vs_fixed_large_pct}%
                </div>
              </div>
              <div className="kpi">
                <div className="kpi-label">Latency Reduction vs Fixed Large</div>
                <div className="kpi-val" style={{ color: '#38bdf8' }}>
                  {benchmark.latency_reduction_vs_fixed_large_pct}%
                </div>
              </div>
              <div className="kpi">
                <div className="kpi-label">Accuracy Gain vs Fixed Large</div>
                <div className="kpi-val" style={{ color: '#a78bfa' }}>
                  +{benchmark.accuracy_delta_vs_fixed_large_pct} pts
                </div>
              </div>
              <div className="kpi">
                <div className="kpi-label">Accuracy Gain vs Fixed Small</div>
                <div className="kpi-val" style={{ color: '#fbbf24' }}>
                  +{benchmark.accuracy_delta_vs_fixed_small_pct} pts
                </div>
              </div>
            </div>

            <table>
              <thead>
                <tr>
                  <th>Pipeline</th>
                  <th>Accuracy</th>
                  <th>Avg Latency</th>
                  <th>p50 / p95</th>
                  <th>Total Cost</th>
                  <th>Escalation Rate</th>
                </tr>
              </thead>
              <tbody>
                {benchmark.summaries.map((s) => (
                  <tr key={s.pipeline}>
                    <td>
                      <span
                        className="pill"
                        style={{
                          borderColor: PIPELINE_COLORS[s.pipeline],
                          color: s.pipeline === 'neuroroute' ? '#4ade80' : 'var(--text)',
                        }}
                      >
                        {s.pipeline}
                      </span>
                    </td>
                    <td style={{ fontWeight: 700 }}>{s.accuracy_pct}%</td>
                    <td>{s.avg_latency_ms} ms</td>
                    <td>
                      {s.p50_latency_ms} / {s.p95_latency_ms} ms
                    </td>
                    <td>${s.total_cost_usd.toFixed(5)}</td>
                    <td>{s.escalation_rate_pct}%</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </>
        )}
      </div>

      <div className="card">
        <div className="card-title">
          <span style={{ display: 'flex', alignItems: 'center', gap: 6 }}>
            <Sparkles size={15} /> Self-Optimizing Policy State (Contextual Bandit & Threshold Tuner)
          </span>
          <button type="button" className="btn btn-secondary" onClick={onOptimizeStep}>
            Run Optimization Step
          </button>
        </div>

        {optimizer && (
          <div style={{ display: 'grid', gridTemplateColumns: 'repeat(4, 1fr)', gap: 12 }}>
            <div className="kpi">
              <div className="kpi-label">Observations Logged</div>
              <div className="kpi-val">{optimizer.total_observations}</div>
            </div>
            <div className="kpi">
              <div className="kpi-label">Average Reward</div>
              <div className="kpi-val" style={{ color: '#38bdf8' }}>{optimizer.average_reward}</div>
            </div>
            <div className="kpi">
              <div className="kpi-label">Easy Cutoff Threshold</div>
              <div className="kpi-val">{optimizer.easy_threshold}</div>
            </div>
            <div className="kpi">
              <div className="kpi-label">Moderate Cutoff Threshold</div>
              <div className="kpi-val">{optimizer.moderate_threshold}</div>
            </div>
          </div>
        )}

        {optimizer?.optimization_history?.length > 0 && (
          <div style={{ marginTop: 14 }}>
            <div style={{ fontSize: 12, color: 'var(--muted)', marginBottom: 6 }}>Policy Update History</div>
            <table>
              <thead>
                <tr>
                  <th>Step</th>
                  <th>Obs</th>
                  <th>Avg Reward</th>
                  <th>Escalation Rate</th>
                  <th>Easy Cutoff</th>
                  <th>RAG Bias</th>
                </tr>
              </thead>
              <tbody>
                {optimizer.optimization_history.map((h) => (
                  <tr key={h.step}>
                    <td>#{h.step}</td>
                    <td>{h.observations}</td>
                    <td>{h.avg_reward}</td>
                    <td>{(h.escalation_rate * 100).toFixed(1)}%</td>
                    <td>{h.easy_threshold}</td>
                    <td>{h.rag_bias}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </div>
    </div>
  )
}
