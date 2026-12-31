import { useCallback, useState } from 'react'
import type { Match, Reports } from '../api'
import { dot, drawRoads, ease, mix, path, prepare, projector, visible } from '../scene'
import { pct, STORY } from '../story'
import { useCanvas, useTween } from './useCanvas'

export default function Nearest({ match, reports }: { match: Match | null; reports: Reports | null }) {
  const [ours, setOurs] = useState(false)
  const k = ease(useTween(ours ? 1 : 0, 900))
  const score = reports?.evaluation?.pooled

  const draw = useCallback(
    (c: HTMLCanvasElement) => {
      const { ctx, w, h } = prepare(c)
      if (!match) return
      const { to, scale } = projector({ center: STORY.center, span: STORY.span * 0.72, at: [0.5, 0.5] }, w, h)
      drawRoads(ctx, match, to, { w, h }, '#c9d3de', Math.max(7, 9 * scale))
      drawRoads(ctx, match, to, { w, h }, '#ffffff', Math.max(4, 9 * scale - 4))
      const ids = visible(match, to, w, h)
      const at = (i: number) => mix(to(match.points.nearest[i]), to(match.points.snapped[i]), k)
      path(ctx, ids.map(at), '#1259b5', 4)
      for (const i of ids) {
        const p = at(i)
        const off = match.points.nearest_road[i] !== match.points.road[i]
        path(ctx, [to(match.points.gps[i]), p], off ? '#e4552b' : '#8fa1b5', 1.5)
        dot(ctx, to(match.points.gps[i]), 3.5, off ? '#e4552b' : '#8fa1b5')
        dot(ctx, p, 4.5, '#1259b5', '#fff')
      }
    },
    [match, k],
  )
  const ref = useCanvas(draw)

  return (
    <section className="nearest wrap">
      <div className="nearest-text">
        <h2>The nearest street is often the wrong one</h2>
        <p>
          At a junction, on a parallel street or between two lanes of traffic, a few metres of error is enough to pick the
          wrong road. Orange marks the points where snapping to the nearest road disagrees with PathSnap.
        </p>
        <div className="switch" role="group" aria-label="Snap points to">
          <button type="button" aria-pressed={!ours} onClick={() => setOurs(false)}>
            Nearest road
          </button>
          <button type="button" aria-pressed={ours} onClick={() => setOurs(true)}>
            PathSnap
          </button>
        </div>
        {score && (
          <p className="verdict" aria-live="polite">
            <strong>{pct(ours ? score.top1 : score.top1_nearest)}</strong>
            of points on the right road and in the right direction, across all ten test trips
          </p>
        )}
      </div>
      <canvas
        ref={ref}
        role="img"
        aria-label="Close-up of a real trip. The line through the nearest roads jumps between streets; the PathSnap line follows one street."
      />
    </section>
  )
}
