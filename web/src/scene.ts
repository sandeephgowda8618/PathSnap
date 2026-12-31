import type { LngLat, Match } from './api'

/** A close-up of one stretch of a real trip, drawn on a canvas. */
export interface View {
  center: LngLat
  /** Metres across the shorter side of the drawing area. */
  span: number
  /** Where the centre sits in the canvas, 0 to 1. */
  at: [number, number]
}

export type XY = [number, number]

export function projector(view: View, w: number, h: number) {
  const ky = 111_229
  const kx = ky * Math.cos((view.center[1] * Math.PI) / 180)
  const s = Math.min(w, h) / view.span
  return {
    scale: s,
    to: (p: LngLat): XY => [
      w * view.at[0] + (p[0] - view.center[0]) * kx * s,
      h * view.at[1] - (p[1] - view.center[1]) * ky * s,
    ],
  }
}

export const mix = (a: XY, b: XY, k: number): XY => [a[0] + (b[0] - a[0]) * k, a[1] + (b[1] - a[1]) * k]
export const ease = (k: number) => {
  const c = Math.min(1, Math.max(0, k))
  return c < 0.5 ? 4 * c ** 3 : 1 - (-2 * c + 2) ** 3 / 2
}

/** Size the backing store to the element and return a context in CSS pixels. */
export function prepare(canvas: HTMLCanvasElement) {
  const { clientWidth: w, clientHeight: h } = canvas
  const dpr = Math.min(window.devicePixelRatio || 1, 2)
  if (canvas.width !== Math.round(w * dpr) || canvas.height !== Math.round(h * dpr)) {
    canvas.width = Math.round(w * dpr)
    canvas.height = Math.round(h * dpr)
  }
  const ctx = canvas.getContext('2d')!
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0)
  ctx.clearRect(0, 0, w, h)
  ctx.lineCap = 'round'
  ctx.lineJoin = 'round'
  return { ctx, w, h }
}

export function drawRoads(
  ctx: CanvasRenderingContext2D,
  match: Match,
  to: (p: LngLat) => XY,
  size: { w: number; h: number },
  color: string,
  width: number,
) {
  ctx.beginPath()
  for (const [a, b] of match.roads) {
    const p = to(a)
    const q = to(b)
    if (Math.max(p[0], q[0]) < -20 || Math.min(p[0], q[0]) > size.w + 20) continue
    if (Math.max(p[1], q[1]) < -20 || Math.min(p[1], q[1]) > size.h + 20) continue
    ctx.moveTo(...p)
    ctx.lineTo(...q)
  }
  ctx.strokeStyle = color
  ctx.lineWidth = width
  ctx.stroke()
}

/** Points of the trip that fall inside the canvas, in time order. */
export function visible(match: Match, to: (p: LngLat) => XY, w: number, h: number, pad = 60): number[] {
  const out: number[] = []
  match.points.gps.forEach((p, i) => {
    const [x, y] = to(p)
    if (x > -pad && x < w + pad && y > -pad && y < h + pad) out.push(i)
  })
  return out
}

export function dot(ctx: CanvasRenderingContext2D, p: XY, r: number, fill: string, ring?: string) {
  ctx.beginPath()
  ctx.arc(p[0], p[1], r, 0, 7)
  ctx.fillStyle = fill
  ctx.fill()
  if (ring) {
    ctx.strokeStyle = ring
    ctx.lineWidth = 2
    ctx.stroke()
  }
}

export function path(ctx: CanvasRenderingContext2D, pts: XY[], color: string, width: number, dash: number[] = []) {
  if (pts.length < 2) return
  ctx.beginPath()
  pts.forEach((p, i) => (i ? ctx.lineTo(...p) : ctx.moveTo(...p)))
  ctx.setLineDash(dash)
  ctx.strokeStyle = color
  ctx.lineWidth = width
  ctx.stroke()
  ctx.setLineDash([])
}

export const reducedMotion = () => window.matchMedia('(prefers-reduced-motion: reduce)').matches
