import React from 'react'
import { Play, Paperclip, GitCompare } from 'lucide-react'

export default function QueryPlayground({
  query,
  setQuery,
  presets,
  attachment,
  setAttachment,
  maxCost,
  setMaxCost,
  maxLatency,
  setMaxLatency,
  minConfidence,
  setMinConfidence,
  loading,
  onRunAdaptive,
  onRunCompare,
}) {
  const applyPreset = (p) => {
    setQuery(p.query)
    if (p.attachments?.length) {
      setAttachment(p.attachments[0])
    } else {
      setAttachment(null)
    }
  }

  return (
    <div className="card">
      <div className="card-title">
        <span>Query & Budget Controls</span>
        <span className="pill blue">Adaptive Router</span>
      </div>

      <div className="preset-grid">
        {presets.map((p) => (
          <button key={p.label} type="button" className="preset-chip" onClick={() => applyPreset(p)}>
            {p.label}
          </button>
        ))}
      </div>

      <label style={{ fontSize: 12, color: 'var(--muted)', display: 'block', marginBottom: 6 }}>
        Input Prompt
      </label>
      <textarea
        rows={4}
        value={query}
        onChange={(e) => setQuery(e.target.value)}
        placeholder="Ask anything: simple facts, math/code, policy RAG, multimodal or high-risk clinical/security questions..."
      />

      <div style={{ marginTop: 12, display: 'flex', alignItems: 'center', justifyContent: 'space-between', gap: 8 }}>
        <span style={{ fontSize: 12, color: 'var(--muted)', display: 'flex', alignItems: 'center', gap: 5 }}>
          <Paperclip size={13} /> Optional Multimodal Input
        </span>
        {attachment ? (
          <button
            type="button"
            className="preset-chip"
            onClick={() => setAttachment(null)}
            style={{ color: '#f87171' }}
          >
            Remove {attachment.modality}: {attachment.filename}
          </button>
        ) : (
          <div style={{ display: 'flex', gap: 6 }}>
            <button
              type="button"
              className="preset-chip"
              onClick={() =>
                setAttachment({
                  modality: 'image',
                  filename: 'grafana_p99.png',
                  mime_type: 'image/png',
                  text_hint: 'Dashboard shows checkout-api p99 latency spiking to 940ms due to DB lock wait.',
                })
              }
            >
              + Sample Image
            </button>
            <button
              type="button"
              className="preset-chip"
              onClick={() =>
                setAttachment({
                  modality: 'audio',
                  filename: 'oncall_standup.wav',
                  mime_type: 'audio/wav',
                  text_hint: 'On-call engineer confirmed canary rollback completed and DB connection pool increased to 120.',
                })
              }
            >
              + Sample Audio
            </button>
          </div>
        )}
      </div>

      <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr 1fr', gap: 10, marginTop: 14 }}>
        <div>
          <label style={{ fontSize: 11, color: 'var(--muted)' }}>Max Cost ($)</label>
          <input
            type="number"
            step="0.005"
            min="0.001"
            value={maxCost}
            onChange={(e) => setMaxCost(Number(e.target.value))}
          />
        </div>
        <div>
          <label style={{ fontSize: 11, color: 'var(--muted)' }}>Max Latency (ms)</label>
          <input
            type="number"
            step="100"
            min="200"
            value={maxLatency}
            onChange={(e) => setMaxLatency(Number(e.target.value))}
          />
        </div>
        <div>
          <label style={{ fontSize: 11, color: 'var(--muted)' }}>Min Confidence</label>
          <input
            type="number"
            step="0.05"
            min="0.4"
            max="0.98"
            placeholder="Auto"
            value={minConfidence}
            onChange={(e) => setMinConfidence(e.target.value)}
          />
        </div>
      </div>

      <div style={{ display: 'flex', gap: 10, marginTop: 16 }}>
        <button
          type="button"
          className="btn btn-primary"
          style={{ flex: 1 }}
          disabled={loading || !query.trim()}
          onClick={onRunAdaptive}
        >
          <Play size={15} /> {loading ? 'Routing…' : 'Run NeuroRoute'}
        </button>
        <button
          type="button"
          className="btn btn-secondary"
          disabled={loading || !query.trim()}
          onClick={onRunCompare}
        >
          <GitCompare size={15} /> A/B vs Fixed Large
        </button>
      </div>
    </div>
  )
}
