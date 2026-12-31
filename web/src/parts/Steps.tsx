import { useCallback, useEffect, useRef, useState } from 'react'
import type { Match } from '../api'
import { dot, drawRoads, path, prepare, projector, visible } from '../scene'
import { pct, STORY } from '../story'
import { useCanvas } from './useCanvas'

const STEPS = [
  {
    title: 'Look around the point',
    text: 'Every road within 60 metres is a candidate, up to 16 of them. Each direction of a two-way street counts as its own road.',
  },
  {
    title: 'Score each road',
    text: 'A LightGBM model compares distance, heading and speed, and checks whether the points before and after also fit that road. It gives every candidate a probability.',
  },
  {
    title: 'Check it could be driven',
    text: 'A hidden Markov model compares how far the GPS moved with how far a car would have to drive between two candidates. Jumps that need a long detour lose.',
  },
  {
    title: 'Join the route',
    text: 'The Viterbi algorithm picks the best sequence for the whole trip. Shortest paths fill in the roads between points, and each match keeps a confidence.',
  },
]

export default function Steps({ match }: { match: Match | null }) {
  const [step, setStep] = useState(0)
  const items = useRef<(HTMLLIElement | null)[]>([])

  useEffect(() => {
    const io = new IntersectionObserver(
      (es) => es.forEach((e) => e.isIntersecting && setStep(Number((e.target as HTMLElement).dataset.step))),
      // On phones the drawing covers the top half, so a step starts once its title shows below it.
      { rootMargin: window.innerWidth <= 760 ? '-68% 0px -30% 0px' : '-45% 0px -45% 0px' },
    )
    items.current.forEach((el) => el && io.observe(el))
    return () => io.disconnect()
  }, [])

  const inspected = match?.candidates.find((c) => c.point >= STORY.point) ?? null

  const draw = useCallback(
    (c: HTMLCanvasElement) => {
      const { ctx, w, h } = prepare(c)
      if (!match || !inspected) return
      const here = inspected.point
      const wide = step === 3
      const { to, scale } = projector(
        { center: match.points.gps[here], span: wide ? STORY.span * 0.9 : 190, at: [0.5, 0.5] },
        w,
        h,
      )
      drawRoads(ctx, match, to, { w, h }, '#2a66b6', Math.max(6, 8 * scale))
      drawRoads(ctx, match, to, { w, h }, '#0b4796', Math.max(3, 8 * scale - 4))
      const ids = visible(match, to, w, h)
      const p = to(match.points.gps[here])

      if (step === 0) {
        ctx.beginPath()
        ctx.arc(p[0], p[1], 60 * scale, 0, 7)
        ctx.fillStyle = 'rgba(255,255,255,.1)'
        ctx.fill()
        ctx.strokeStyle = 'rgba(255,255,255,.7)'
        ctx.lineWidth = 1.5
        ctx.stroke()
      }
      if (step <= 1) {
        const roads = [...inspected.roads].reverse()
        for (const r of roads) {
          const line = [to(r.line[0]), to(r.line[1])]
          if (step === 0) path(ctx, line, 'rgba(255,255,255,.75)', 3)
          else path(ctx, line, `rgba(255,255,255,${0.2 + 0.8 * r.p})`, 2 + 9 * r.p)
        }
      }
      if (step === 2) {
        const near = ids.filter((i) => Math.abs(i - here) <= 12)
        path(ctx, near.map((i) => to(match.points.nearest[i])), '#ff8b5e', 3, [3, 8])
        path(ctx, near.map((i) => to(match.points.snapped[i])), '#ffffff', 5)
      }
      if (step === 3) path(ctx, ids.map((i) => to(match.points.snapped[i])), '#ffffff', 6)
      for (const i of ids) {
        const far = step < 3 && i !== here
        dot(ctx, to(match.points.gps[i]), i === here && !wide ? 8 : 4, far ? 'rgba(255,139,94,.55)' : '#ff8b5e', '#0b4796')
      }
    },
    [match, inspected, step],
  )
  const ref = useCanvas(draw)

  return (
    <section className="steps">
      <div className="steps-in">
        <div className="steps-scene">
          <canvas ref={ref} role="img" aria-label={`Close-up of one GPS point. Step ${step + 1}: ${STEPS[step].title}`} />
          {step === 1 && inspected && (
            <table className="odds">
              <caption>Roads for this point</caption>
              <thead>
                <tr>
                  <th>Distance</th>
                  <th>Probability</th>
                </tr>
              </thead>
              <tbody>
                {inspected.roads.map((r) => (
                  <tr key={r.id}>
                    <td>{r.distance_m.toFixed(1)} m</td>
                    <td>{pct(r.p)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          )}
        </div>
        <div>
          <h2>How one point gets its road</h2>
          <ol>
            {STEPS.map((s, i) => (
              <li
                key={s.title}
                data-step={i}
                ref={(el) => {
                  items.current[i] = el
                }}
                className={i === step ? 'on' : ''}
              >
                <h3>{s.title}</h3>
                <p>{s.text}</p>
              </li>
            ))}
          </ol>
        </div>
      </div>
    </section>
  )
}
