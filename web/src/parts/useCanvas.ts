import { useEffect, useRef, useState } from 'react'

/** Redraw on resize and whenever `draw` changes. */
export function useCanvas(draw: (c: HTMLCanvasElement) => void) {
  const ref = useRef<HTMLCanvasElement>(null)
  useEffect(() => {
    const c = ref.current
    if (!c) return
    const paint = () => draw(c)
    const ro = new ResizeObserver(paint)
    ro.observe(c)
    paint()
    return () => ro.disconnect()
  }, [draw])
  return ref
}

/** Moves smoothly towards `target`; jumps there when the visitor prefers reduced motion. */
export function useTween(target: number, ms: number) {
  const [value, setValue] = useState(target)
  const now = useRef(target)
  useEffect(() => {
    if (now.current === target) return
    const from = now.current
    const still = window.matchMedia('(prefers-reduced-motion: reduce)').matches
    const span = still ? 1 : ms * Math.max(0.35, Math.min(1, Math.abs(target - from)))
    const t0 = performance.now()
    let id = requestAnimationFrame(function step(t) {
      const k = Math.min(1, Math.max(0, (t - t0) / span))
      now.current = from + (target - from) * k
      setValue(now.current)
      if (k < 1) id = requestAnimationFrame(step)
    })
    return () => cancelAnimationFrame(id)
  }, [target, ms])
  return value
}
