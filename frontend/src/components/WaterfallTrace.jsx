import React from 'react'

export default function WaterfallTrace({ traces = [], escalations = [] }) {
  if (!traces.length) return null

  const maxDuration = Math.max(...traces.map((t) => t.duration_ms), 1)

  return (
    <div className="card">
      <div className="card-title">
        <span>Execution Waterfall & Escalation Log</span>
        <span className="pill">{traces.length} nodes executed</span>
      </div>

      {escalations.length > 0 && (
        <div
          style={{
            marginBottom: 14,
            padding: 12,
            borderRadius: 10,
            background: 'rgba(245, 158, 11, 0.1)',
            border: '1px solid rgba(245, 158, 11, 0.35)',
          }}
        >
          <div style={{ fontWeight: 700, fontSize: 13, color: '#fbbf24', marginBottom: 4 }}>
            Automatic Escalation Triggered ({escalations.length}x)
          </div>
          {escalations.map((esc) => (
            <div key={esc.step} style={{ fontSize: 12.5, color: 'var(--text)', marginTop: 4 }}>
              <strong>Step {esc.step}:</strong> Confidence {(esc.previous_confidence * 100).toFixed(1)}% →{' '}
              <span style={{ color: '#fbbf24' }}>{esc.action_taken}</span>
              <div style={{ color: 'var(--muted)', fontSize: 11.5 }}>{esc.trigger_reason}</div>
            </div>
          ))}
        </div>
      )}

      {traces.map((tr) => {
        const widthPct = Math.max(6, Math.min(100, (tr.duration_ms / maxDuration) * 100))
        return (
          <div className="trace-row" key={tr.node_id}>
            <div>
              <div style={{ fontWeight: 700 }}>{tr.label}</div>
              <div style={{ fontSize: 11, color: 'var(--muted)' }}>{tr.provider_used}</div>
            </div>
            <div>
              <div className="bar-track" style={{ marginBottom: 4 }}>
                <div
                  className="bar-fill"
                  style={{
                    width: `${widthPct}%`,
                    background:
                      tr.status === 'escalated'
                        ? 'linear-gradient(90deg, #f59e0b, #ef4444)'
                        : undefined,
                  }}
                />
              </div>
              <div style={{ fontSize: 11.5, color: 'var(--muted)', whiteSpace: 'nowrap', overflow: 'hidden', textOverflow: 'ellipsis' }}>
                {tr.output_summary}
              </div>
            </div>
            <div style={{ textAlign: 'right', fontWeight: 600 }}>{tr.duration_ms.toFixed(1)} ms</div>
            <div style={{ textAlign: 'right', color: '#4ade80', fontWeight: 600 }}>
              ${tr.cost_usd.toFixed(5)}
            </div>
          </div>
        )
      })}
    </div>
  )
}
