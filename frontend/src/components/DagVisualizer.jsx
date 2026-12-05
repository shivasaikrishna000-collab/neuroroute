import React from 'react'

const NODE_COLORS = {
  estimator: { bg: '#0e293b', border: '#38bdf8', text: '#7dd3fc' },
  multimodal: { bg: '#281a3d', border: '#c084fc', text: '#e9d5ff' },
  rag: { bg: '#132a2e', border: '#2dd4bf', text: '#99f6e4' },
  tool: { bg: '#2c2210', border: '#f59e0b', text: '#fde68a' },
  model_small: { bg: '#12291c', border: '#22c55e', text: '#bbf7d0' },
  model_medium: { bg: '#172542', border: '#60a5fa', text: '#bfdbfe' },
  model_large: { bg: '#2d1626', border: '#f43f5e', text: '#fecdd3' },
  verifier: { bg: '#231e3d', border: '#818cf8', text: '#c7d2fe' },
}

export default function DagVisualizer({ dag, traces = [], confidence }) {
  if (!dag || !dag.nodes?.length) {
    return (
      <div className="card" style={{ minHeight: 240, display: 'grid', placeItems: 'center', color: 'var(--muted)' }}>
        Run a query to inspect the dynamically generated execution DAG.
      </div>
    )
  }

  const traceMap = Object.fromEntries(traces.map((t) => [t.node_id, t]))

  // Assign layered columns for clean left-to-right DAG layout
  const depthMap = {}
  const computeDepth = (nodeId, visited = new Set()) => {
    if (depthMap[nodeId] !== undefined) return depthMap[nodeId]
    if (visited.has(nodeId)) return 0
    visited.add(nodeId)
    const node = dag.nodes.find((n) => n.id === nodeId)
    if (!node || !node.depends_on?.length) {
      depthMap[nodeId] = 0
      return 0
    }
    const d = 1 + Math.max(...node.depends_on.map((dep) => computeDepth(dep, visited)))
    depthMap[nodeId] = d
    return d
  }

  dag.nodes.forEach((n) => computeDepth(n.id))
  const columns = {}
  dag.nodes.forEach((n) => {
    const col = depthMap[n.id] || 0
    columns[col] = columns[col] || []
    columns[col].push(n)
  })

  const colKeys = Object.keys(columns).map(Number).sort((a, b) => a - b)
  const colWidth = 215
  const rowHeight = 96
  const maxRows = Math.max(...colKeys.map((k) => columns[k].length), 1)
  const svgWidth = Math.max(660, (colKeys.length + 0.4) * colWidth + 60)
  const svgHeight = Math.max(230, maxRows * rowHeight + 48)

  const posMap = {}
  colKeys.forEach((colIdx, ci) => {
    const colNodes = columns[colIdx]
    const totalH = colNodes.length * rowHeight
    const startY = (svgHeight - totalH) / 2 + rowHeight / 2
    colNodes.forEach((node, ri) => {
      posMap[node.id] = {
        x: 34 + ci * colWidth,
        y: startY + ri * rowHeight,
      }
    })
  })

  const nodeW = 166
  const nodeH = 62

  return (
    <div className="card">
      <div className="card-title">
        <span>Dynamic Model / Tool Execution DAG</span>
        <span className="pill blue">{dag.pathway_name}</span>
      </div>

      <div style={{ overflowX: 'auto' }}>
        <svg width={svgWidth} height={svgHeight} style={{ display: 'block', margin: '0 auto' }}>
          <defs>
            <marker id="arrow" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto">
              <path d="M0,0 L8,4 L0,8 z" fill="#64748b" />
            </marker>
            <marker id="arrow-esc" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto">
              <path d="M0,0 L8,4 L0,8 z" fill="#f59e0b" />
            </marker>
          </defs>

          {dag.edges.map((edge, idx) => {
            const s = posMap[edge.source]
            const t = posMap[edge.target]
            if (!s || !t) return null
            const isEsc = edge.label === 'escalate'
            const x1 = s.x + nodeW
            const y1 = s.y
            const x2 = t.x - 4
            const y2 = t.y
            const midX = (x1 + x2) / 2
            return (
              <g key={`${edge.source}-${edge.target}-${idx}`}>
                <path
                  d={`M ${x1} ${y1} C ${midX} ${y1}, ${midX} ${y2}, ${x2} ${y2}`}
                  fill="none"
                  stroke={isEsc ? '#f59e0b' : '#475569'}
                  strokeWidth={isEsc ? 2.4 : 1.8}
                  strokeDasharray={isEsc ? '5 4' : undefined}
                  markerEnd={isEsc ? 'url(#arrow-esc)' : 'url(#arrow)'}
                />
                {edge.label && (
                  <text
                    x={midX}
                    y={(y1 + y2) / 2 - 6}
                    textAnchor="middle"
                    fontSize="10"
                    fill={isEsc ? '#fbbf24' : '#94a3b8'}
                  >
                    {edge.label}
                  </text>
                )}
              </g>
            )
          })}

          {dag.nodes.map((node) => {
            const p = posMap[node.id]
            const tr = traceMap[node.id]
            const palette = NODE_COLORS[node.node_type] || NODE_COLORS.estimator
            const isEsc = tr?.status === 'escalated'
            return (
              <g key={node.id} transform={`translate(${p.x}, ${p.y - nodeH / 2})`}>
                <rect
                  width={nodeW}
                  height={nodeH}
                  rx="10"
                  fill={palette.bg}
                  stroke={isEsc ? '#f59e0b' : palette.border}
                  strokeWidth={isEsc ? 2.4 : 1.6}
                />
                <text x="10" y="21" fontSize="11.5" fontWeight="700" fill={palette.text}>
                  {node.label.length > 22 ? node.label.slice(0, 21) + '…' : node.label}
                </text>
                <text x="10" y="38" fontSize="10.5" fill="#cbd5e1">
                  {tr ? `${tr.duration_ms.toFixed(1)} ms · $${tr.cost_usd.toFixed(5)}` : 'planned'}
                </text>
                <text x="10" y="53" fontSize="9.5" fill={isEsc ? '#fbbf24' : '#94a3b8'}>
                  {tr ? (isEsc ? 'ESCALATED' : tr.provider_used) : node.node_type}
                </text>
              </g>
            )
          })}
        </svg>
      </div>

      {confidence && (
        <div style={{ display: 'flex', flexWrap: 'wrap', gap: 8, marginTop: 10, paddingTop: 10, borderTop: '1px solid var(--border)' }}>
          <span className={`pill ${confidence.passed ? 'green' : 'amber'}`}>
            Confidence: {(confidence.overall * 100).toFixed(1)}% (target {(confidence.threshold * 100).toFixed(0)}%)
          </span>
          <span className="pill">Logprob: {confidence.logprob_score}</span>
          <span className="pill">Grounding: {confidence.grounding_score}</span>
          <span className="pill">Tool Check: {confidence.tool_verification_score}</span>
          {confidence.verifier_agreement != null && (
            <span className="pill blue">Verifier: {confidence.verifier_agreement}</span>
          )}
        </div>
      )}
    </div>
  )
}
