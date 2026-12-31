import { useState } from 'react'
import type { Reports, TripScore } from '../api'
import { pct, place } from '../story'

type Eval = NonNullable<Reports['evaluation']>

const GROUPS: [string, string, RegExp][] = [
  ['Fit of the points before and after', 'Do the GPS points 20 and 60 metres away also lie on roads you can reach from this one?', /^(near|far|support)/],
  ['Heading', 'Is the vehicle moving in the direction of the road?', /^(cos|turn)/],
  ['Distance to the road', 'How far away is the point, and is another road closer?', /^(dist|rank|noise)/],
  ['Shape of the road', 'Length, one-way status, junctions at each end and position along the road.', /^(length|one_way|out_deg|in_deg|frac|clamped|n_cand)/],
  ['Movement', 'Speed, time between points and how much the track wiggles.', /^(speed|dt|move|wiggle)/],
]

export function Signals({ gain }: { gain: Record<string, number> }) {
  const total = Object.values(gain).reduce((a, b) => a + b, 0)
  const rows = GROUPS.map(([name, note, re]) => ({
    name,
    note,
    share: Object.entries(gain).reduce((s, [k, v]) => s + (re.test(k) ? v : 0), 0) / total,
  })).sort((a, b) => b.share - a.share)
  const max = rows[0].share
  return (
    <section className="signals wrap">
      <h2>What the model looks at</h2>
      <p className="lead">Share of the improvement each kind of clue brought during training.</p>
      <dl>
        {rows.map((r) => (
          <div key={r.name}>
            <dt>{r.name}</dt>
            <dd>
              <span className="bar" style={{ width: `${(r.share / max) * 78}%` }} />
              <b>{pct(r.share, r.share < 0.1 ? 1 : 0)}</b>
              <p>{r.note}</p>
            </dd>
          </div>
        ))}
      </dl>
    </section>
  )
}

const SERIES = [
  ['top1_nearest', 'Nearest road', 'n'],
  ['top1_model', 'Model alone', 'm'],
  ['top1', 'Model and route', 'r'],
] as const

export function Trips({ ev }: { ev: Eval }) {
  const [tip, setTip] = useState<TripScore | null>(null)
  const rows = [...ev.trips].sort((a, b) => b.top1 - a.top1)
  const lo = Math.floor(Math.min(...rows.map((r) => r.top1_nearest)) * 10) / 10
  const x = (v: number) => ((v - lo) / (1 - lo)) * 100
  const ticks = Array.from({ length: Math.round((1 - lo) * 10) + 1 }, (_, i) => lo + i / 10)
  return (
    <section className="trips wrap">
      <div className="trips-head">
        <h2>Ten trips in places it had never seen</h2>
        <p className="lead">
          Training used 80 other trips, none from the same area. Overall, {pct(ev.pooled.top1)} of {ev.points.toLocaleString('en')}{' '}
          points land on the right road in the right direction.
        </p>
        <ul className="legend">
          {SERIES.map(([k, label, c]) => (
            <li key={k}>
              <i className={`mark ${c}`} />
              {label}
            </li>
          ))}
        </ul>
      </div>
      <div className="dumbbells" onMouseLeave={() => setTip(null)}>
        {rows.map((r) => (
          <div
            key={r.trip}
            className="row"
            tabIndex={0}
            onMouseEnter={() => setTip(r)}
            onFocus={() => setTip(r)}
            onBlur={() => setTip(null)}
            aria-label={`${place(r.trip)}: nearest road ${pct(r.top1_nearest)}, model alone ${pct(r.top1_model)}, model and route ${pct(r.top1)}`}
          >
            <span className="name">{place(r.trip)}</span>
            <span className="track">
              {ticks.map((t) => (
                <i key={t} className="grid" style={{ left: `${x(t)}%` }} />
              ))}
              <i className="stem" style={{ left: `${x(r.top1_nearest)}%`, width: `${x(r.top1) - x(r.top1_nearest)}%` }} />
              {SERIES.map(([k, , c]) => (
                <i key={k} className={`mark ${c}`} style={{ left: `${x(r[k])}%` }} />
              ))}
              {tip === r && (
                <span className="tip" role="status">
                  {SERIES.map(([k, label]) => (
                    <span key={k}>
                      {label} <b>{pct(r[k])}</b>
                    </span>
                  ))}
                  <span>
                    {r.points.toLocaleString('en')} points in <b>{Math.round(r.ms_total)} ms</b>
                  </span>
                </span>
              )}
            </span>
            <b className="value">{pct(r.top1)}</b>
          </div>
        ))}
        <div className="row axis" aria-hidden="true">
          <span className="name" />
          <span className="track">
            {ticks.map((t) => (
              <span key={t} style={{ left: `${x(t)}%` }}>
                {pct(t, 0)}
              </span>
            ))}
          </span>
          <b className="value" />
        </div>
      </div>
      <details>
        <summary>Show as a table</summary>
        <div className="scroll">
          <table>
            <thead>
              <tr>
                <th>Trip</th>
                <th>Points</th>
                <th>Nearest road</th>
                <th>Model alone</th>
                <th>Model and route</th>
                <th>Route F1</th>
              </tr>
            </thead>
            <tbody>
              {rows.map((r) => (
                <tr key={r.trip}>
                  <td>{place(r.trip)}</td>
                  <td>{r.points.toLocaleString('en')}</td>
                  <td>{pct(r.top1_nearest)}</td>
                  <td>{pct(r.top1_model)}</td>
                  <td>{pct(r.top1)}</td>
                  <td>{pct(r.route_f1)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </details>
    </section>
  )
}

export function Confidence({ ev }: { ev: Eval }) {
  const [at, setAt] = useState(ev.reliability.length - 1)
  const r = ev.reliability
  const S = 400
  const px = (v: number) => v * S
  const cur = r[at]
  return (
    <section className="confidence">
      <div className="wrap">
        <svg viewBox="-46 -36 470 492" role="img" aria-label="Stated confidence against actual accuracy on the test trips">
          {[0, 0.25, 0.5, 0.75, 1].map((t) => (
            <g key={t}>
              <line x1={px(t)} x2={px(t)} y1={0} y2={S} className="g" />
              <line y1={px(t)} y2={px(t)} x1={0} x2={S} className="g" />
              <text x={px(t)} y={S + 20} textAnchor="middle">{pct(t, 0)}</text>
              <text x={-8} y={S - px(t) + 5} textAnchor="end">{pct(t, 0)}</text>
            </g>
          ))}
          <line x1={0} y1={S} x2={S} y2={0} className="ideal" />
          <polyline points={r.map((b) => `${px(b.confidence)},${S - px(b.accuracy)}`).join(' ')} className="line" />
          {r.map((b, i) => (
            <g
              key={i}
              tabIndex={0}
              role="button"
              aria-label={`Confidence ${pct(b.confidence, 0)}, right ${pct(b.accuracy, 0)}, ${b.points} points`}
              onMouseEnter={() => setAt(i)}
              onFocus={() => setAt(i)}
              onClick={() => setAt(i)}
            >
              <circle cx={px(b.confidence)} cy={S - px(b.accuracy)} r={18} fill="transparent" />
              <circle cx={px(b.confidence)} cy={S - px(b.accuracy)} r={i === at ? 8 : 5} className={i === at ? 'pt on' : 'pt'} />
            </g>
          ))}
          <text x={S / 2} y={S + 44} textAnchor="middle">Stated confidence</text>
          <text x={-40} y={-18}>Actually right</text>
        </svg>
        <div>
          <h2>It tells you when it is unsure</h2>
          <p>
            Every matched point carries a confidence. On the dashed line, stated confidence and real accuracy would be equal. Above
            it, PathSnap is right more often than it claims. Pick a point on the chart to compare.
          </p>
          <p className="verdict">
            <strong>{pct(cur.accuracy, 0)}</strong>
            right when it says {pct(cur.confidence, 0)}, over {cur.points.toLocaleString('en')} test points
          </p>
        </div>
      </div>
    </section>
  )
}
