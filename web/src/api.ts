export type LngLat = [number, number]

export interface TripInfo {
  id: string
  points: number
  duration_s: number
  roads: number
  center: LngLat
}

export interface CandidateRoad {
  id: number
  p: number
  distance_m: number
  line: [LngLat, LngLat]
}

export interface Match {
  trip_id: string
  summary: {
    points: number
    dropped_points: number
    unmatched_points: number
    duration_s: number
    segments: number
    route_pieces: number
    route_km: number
    mean_confidence: number | null
    corrected_points: number
    roads_searched: number
  }
  points: {
    t: number[]
    gps: LngLat[]
    snapped: LngLat[]
    nearest: LngLat[]
    road: number[]
    nearest_road: number[]
    confidence: (number | null)[]
  }
  route: LngLat[][]
  roads: [LngLat, LngLat][]
  candidates: { point: number; roads: CandidateRoad[] }[]
  timing_ms: Record<string, number>
  evaluation: null | {
    top1_nearest: number
    top1_model: number
    top1: number
    continuity: number
    route_f1: number
    route_precision: number
    route_recall: number
    breaks: number
  }
}

export interface TripScore {
  trip: string
  points: number
  top1_nearest: number
  top1_model: number
  top1: number
  route_f1: number
  ms_total: number
}

export interface Reports {
  evaluation: null | {
    points: number
    pooled: { top1_nearest: number; top1_model: number; top1: number; miss_rate: number; continuity: number }
    trip_mean: { route_f1: number }
    ms_per_1000_points: number
    reliability: { confidence: number; accuracy: number; points: number }[]
    trips: TripScore[]
  }
  training: null | { importance_gain: Record<string, number> }
}

async function call<T>(path: string, init?: RequestInit): Promise<T> {
  let r: Response
  try {
    r = await fetch(path, init)
  } catch {
    throw new Error('The PathSnap server is not answering. Check that it is running, then try again.')
  }
  if (!r.ok) {
    const body = await r.json().catch(() => null)
    throw new Error(typeof body?.detail === 'string' ? body.detail : `The server returned an error (${r.status}).`)
  }
  return r.json()
}

const cache = new Map<string, Promise<Match>>()

export const getTrips = () => call<TripInfo[]>('/api/trips')
export const getReports = () => call<Reports>('/api/metrics')

export function matchTrip(id: string, fresh = false): Promise<Match> {
  if (fresh || !cache.has(id)) {
    const p = call<Match>('/api/match', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ trip_id: id }),
    })
    p.catch(() => cache.delete(id))
    cache.set(id, p)
  }
  return cache.get(id)!
}

export function matchUpload(files: Record<'track' | 'nodes' | 'arcs', File>): Promise<Match> {
  const body = new FormData()
  for (const [k, f] of Object.entries(files)) body.append(k, f)
  return call<Match>('/api/match/upload', { method: 'POST', body })
}
