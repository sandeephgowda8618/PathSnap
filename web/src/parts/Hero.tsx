import { useCallback, useEffect, useState } from 'react'
import type { Match } from '../api'
import { dot, drawRoads, ease, mix, path, prepare, projector, reducedMotion, visible } from '../scene'
import { STORY } from '../story'
import { useCanvas, useTween } from './useCanvas'

export default function Hero({ match }: { match: Match | null }) {
  const [snapped, setSnapped] = useState(false)
  const k = useTween(snapped ? 1 : 0, 2600)

  useEffect(() => {
    if (!match) return
    const id = setTimeout(() => setSnapped(true), reducedMotion() ? 0 : 1100)
    return () => clearTimeout(id)
  }, [match])

  const draw = useCallback(
    (c: HTMLCanvasElement) => {
      const { ctx, w, h } = prepare(c)
      if (!match) return
      const phone = w < 760
      const { to, scale } = projector(
        { center: STORY.center, span: STORY.span, at: phone ? [0.5, 0.3] : [0.66, 0.5] },
        w,
        phone ? h * 0.9 : h,
      )
      const size = { w, h }
      drawRoads(ctx, match, to, size, '#2a66b6', Math.max(7, 9 * scale))
      drawRoads(ctx, match, to, size, '#0b4796', Math.max(3, 9 * scale - 5))
      const ids = visible(match, to, w, h, 200)
      if (!ids.length) return

      // The matched street is painted in from the first point to the last, following the moving points.
      const wave = (n: number) => ease((k * 1.6 - (n / ids.length) * 0.9) / 0.7)
      const lit = ids.filter((_, n) => wave(n) > 0.98)
      path(ctx, lit.map((i) => to(match.points.snapped[i])), '#ffffff', Math.max(6, 7 * scale))
      ids.forEach((i, n) => {
        const a = to(match.points.gps[i])
        const b = to(match.points.snapped[i])
        const e = wave(n)
        if (e < 0.98) path(ctx, [mix(a, b, e), b], 'rgba(255,255,255,.35)', 1.5)
        dot(ctx, mix(a, b, e), phone ? 4 : 5.5, '#ff8b5e', '#0b4796')
      })
    },
    [match, k],
  )
  const ref = useCanvas(draw)

  return (
    <section className="hero" aria-label="Introduction">
      <canvas
        ref={ref}
        role="img"
        aria-label="A street map. Orange GPS points scattered beside a street move onto it, and the street that was driven lights up white."
      />
      <div className="hero-copy">
        <h1>Find the street behind noisy GPS</h1>
        <p>
          GPS puts a car in a river, on a roof or one street over. PathSnap works out which street each point belongs to
          and joins them into one route you could drive.
        </p>
        <a className="button" href="#try">
          Match a trip
        </a>
      </div>
      <div className="switch hero-switch" role="group" aria-label="Show">
        <button type="button" aria-pressed={!snapped} onClick={() => setSnapped(false)}>
          Raw GPS
        </button>
        <button type="button" aria-pressed={snapped} onClick={() => setSnapped(true)}>
          Matched
        </button>
      </div>
    </section>
  )
}
