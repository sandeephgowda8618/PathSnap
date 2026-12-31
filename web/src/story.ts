import type { LngLat } from './api'

/** The real stretch of road used by the opening and the explanation. Chosen from the test trips. */
export const STORY = { trip: '00000076', center: [43.9652, 56.2448] as LngLat, span: 420, point: 1425 }

const PLACES: Record<string, string> = {
  '00000000': 'Ufa region, Russia',
  '00000007': 'Near Talgar, Kazakhstan',
  '00000009': 'Teramo, Italy',
  '00000040': 'Chelyabinsk region, Russia',
  '00000052': 'Tver, Russia',
  '00000056': 'Near Minneapolis, USA',
  '00000065': 'Near Tolyatti, Russia',
  '00000076': 'Nizhny Novgorod, Russia',
  '00000077': 'Syktyvkar, Russia',
  '00000091': 'Bourges, France',
}

export const place = (id: string) => PLACES[id] ?? `Trip ${id}`
export const pct = (x: number, digits = 1) => `${(x * 100).toFixed(digits)}%`
export const minutes = (s: number) =>
  s < 5400 ? `${Math.round(s / 60)} min` : `${Math.floor(s / 3600)} h ${Math.round((s % 3600) / 60)} min`
export const clock = (s: number) =>
  `${Math.floor(s / 60)}:${String(Math.floor(s % 60)).padStart(2, '0')}`
