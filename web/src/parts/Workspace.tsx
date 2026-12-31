import type * as GeoJSON from 'geojson'
import type { GeoJSONSource, Map as MapLibre, StyleSpecification } from 'maplibre-gl'
import * as maplibregl from 'maplibre-gl'
import 'maplibre-gl/dist/maplibre-gl.css'
import workerUrl from 'maplibre-gl/dist/maplibre-gl-worker.mjs?worker&url'
import { useCallback, useEffect, useRef, useState } from 'react'
import { getTrips, matchTrip, matchUpload, type LngLat, type Match, type TripInfo } from '../api'
import { reducedMotion } from '../scene'
import { clock, minutes, pct, place, STORY } from '../story'
import Upload from './Upload'

maplibregl.setWorkerUrl(workerUrl)

const STYLE: StyleSpecification = {
  version: 8,
  sources: {
    osm: {
      type: 'raster',
      tiles: ['https://tile.openstreetmap.org/{z}/{x}/{y}.png'],
      tileSize: 256,
      maxzoom: 19,
      attribution: '© OpenStreetMap contributors',
    },
  },
  layers: [
    { id: 'ground', type: 'background', paint: { 'background-color': '#e6ebf0' } },
    { id: 'streets', type: 'raster', source: 'osm', layout: { visibility: 'none' }, paint: { 'raster-saturation': -0.7 } },
  ],
}

const line = (coords: LngLat[][]) => ({
  type: 'Feature' as const,
  properties: {},
  geometry: { type: 'MultiLineString' as const, coordinates: coords },
})
const fc = (features: GeoJSON.Feature[]): GeoJSON.FeatureCollection => ({ type: 'FeatureCollection', features })
const EMPTY = fc([])

const LAYERS = [
  ['gps', 'GPS points', ['gps']],
  ['route', 'Matched route', ['route-case', 'route', 'sure']],
  ['roads', 'Road network', ['roads-case', 'roads']],
  ['streets', 'Street map', ['streets']],
] as const

const RAMP: maplibregl.ExpressionSpecification = [
  'interpolate', ['linear'], ['get', 'c'], 0.4, '#e4552b', 0.7, '#e0a030', 0.95, '#1259b5',
]

function setup(map: MapLibre) {
  const w = (a: number, b: number): maplibregl.ExpressionSpecification => ['interpolate', ['exponential', 1.6], ['zoom'], 11, a, 18, b]
  for (const id of ['roads', 'route', 'sure', 'gps', 'pick']) map.addSource(id, { type: 'geojson', data: EMPTY })
  const round = { 'line-cap': 'round', 'line-join': 'round' } as const
  map.addLayer({ id: 'roads-case', type: 'line', source: 'roads', layout: round, paint: { 'line-color': '#c3cedb', 'line-width': w(1, 14) } })
  map.addLayer({ id: 'roads', type: 'line', source: 'roads', layout: round, minzoom: 13, paint: { 'line-color': '#fff', 'line-width': w(0.4, 11) } })
  map.addLayer({ id: 'route-case', type: 'line', source: 'route', layout: round, paint: { 'line-color': '#fff', 'line-width': w(6, 13) } })
  map.addLayer({ id: 'route', type: 'line', source: 'route', layout: round, paint: { 'line-color': '#1259b5', 'line-width': w(3.5, 8) } })
  map.addLayer({ id: 'sure', type: 'line', source: 'sure', layout: { ...round, visibility: 'none' }, paint: { 'line-color': RAMP, 'line-width': w(3.5, 8) } })
  map.addLayer({ id: 'pick', type: 'line', source: 'pick', layout: round, paint: { 'line-color': '#0d1b2a', 'line-width': ['+', 2, ['*', 9, ['get', 'p']]], 'line-opacity': ['+', 0.25, ['*', 0.7, ['get', 'p']]] } })
  map.addLayer({
    id: 'gps', type: 'circle', source: 'gps',
    paint: { 'circle-color': '#e4552b', 'circle-opacity': ['interpolate', ['linear'], ['zoom'], 12, 0.25, 15, 1], 'circle-radius': w(1.6, 6), 'circle-stroke-color': '#fff', 'circle-stroke-width': w(0, 1.5) },
  })
}

function bounds(m: Match) {
  const b = new maplibregl.LngLatBounds()
  m.points.gps.forEach((p) => b.extend(p))
  return b
}

export default function Workspace() {
  const [trips, setTrips] = useState<TripInfo[]>([])
  const [id, setId] = useState<string | null>(STORY.trip)
  const [match, setMatch] = useState<Match | null>(null)
  const [busy, setBusy] = useState(true)
  const [error, setError] = useState<string | null>(null)
  const [at, setAt] = useState(0)
  const [playing, setPlaying] = useState(false)
  const [picked, setPicked] = useState<number | null>(null)
  const [sure, setSure] = useState(false)
  const [on, setOn] = useState<Record<string, boolean>>({ gps: true, route: true, roads: true, streets: false })
  const [ready, setReady] = useState(false)
  const box = useRef<HTMLDivElement>(null)
  const map = useRef<MapLibre | null>(null)
  const car = useRef<maplibregl.Marker | null>(null)
  const current = useRef<Match | null>(null)
  const turn = useRef(0)

  const run = useCallback(async (job: Promise<Match>, next: string | null) => {
    const mine = ++turn.current
    setBusy(true)
    setError(null)
    setPlaying(false)
    try {
      const m = await job
      if (mine !== turn.current) return true
      setId(next)
      setMatch(m)
      setAt(0)
      setPicked(null)
      return true
    } catch (e) {
      if (mine === turn.current) setError((e as Error).message)
      return false
    } finally {
      if (mine === turn.current) setBusy(false)
    }
  }, [])

  useEffect(() => {
    getTrips().then(setTrips, (e: Error) => setError(e.message))
    // The first trip loads once, on arrival.
    // oxlint-disable-next-line react/set-state-in-effect
    void run(matchTrip(STORY.trip), STORY.trip)
  }, [run])

  useEffect(() => {
    const m = new maplibregl.Map({
      container: box.current!,
      style: STYLE,
      center: STORY.center,
      zoom: 12,
      cooperativeGestures: true,
      attributionControl: { compact: true },
      maxPitch: 0,
      dragRotate: false,
    })
    m.addControl(new maplibregl.NavigationControl({ showCompass: false }), 'top-right')
    const el = document.createElement('div')
    el.className = 'car'
    car.current = new maplibregl.Marker({ element: el })
    m.on('load', () => {
      setup(m)
      setReady(true)
    })
    m.on('click', (e) => {
      const data = current.current
      if (!data) return
      const near = m.queryRenderedFeatures([[e.point.x - 9, e.point.y - 9], [e.point.x + 9, e.point.y + 9]], { layers: ['gps'] })
      const i = near[0]?.properties?.i as number | undefined
      setPicked(i ?? null)
      if (i !== undefined) setAt(i)
    })
    map.current = m
    return () => {
      map.current = null
      m.remove()
    }
  }, [])

  // New trip: replace the data and frame it.
  useEffect(() => {
    const m = map.current
    current.current = match
    if (!m || !ready || !match) return
    const set = (s: string, d: GeoJSON.GeoJSON) => (m.getSource(s) as GeoJSONSource).setData(d)
    const { gps, snapped, confidence } = match.points
    set('roads', line(match.roads))
    set('route', line(match.route))
    set('gps', fc(gps.map((p, i) => ({ type: 'Feature', properties: { i }, geometry: { type: 'Point', coordinates: p } }))))
    set(
      'sure',
      fc(
        snapped.slice(1).flatMap((p, i) =>
          confidence[i] === null || confidence[i + 1] === null || match.points.t[i + 1] - match.points.t[i] > 180
            ? []
            : [{ type: 'Feature' as const, properties: { c: Math.min(confidence[i]!, confidence[i + 1]!) }, geometry: { type: 'LineString' as const, coordinates: [snapped[i], p] } }],
        ),
      ),
    )
    car.current!.setLngLat(snapped[0]).addTo(m)
    m.fitBounds(bounds(match), { padding: 50, duration: reducedMotion() ? 0 : 900 })
  }, [match, ready])

  useEffect(() => {
    const m = map.current
    if (!m || !ready) return
    for (const [key, , ids] of LAYERS)
      for (const l of ids) {
        const show = on[key] && !(l === 'sure' && !sure) && !(l === 'route' && sure)
        m.setLayoutProperty(l, 'visibility', show ? 'visible' : 'none')
      }
  }, [on, sure, ready])

  const inspected = match && picked !== null ? match.candidates.find((c) => c.point === picked) : undefined
  useEffect(() => {
    const m = map.current
    if (!m || !ready) return
    ;(m.getSource('pick') as GeoJSONSource).setData(
      fc((inspected?.roads ?? []).map((r) => ({ type: 'Feature', properties: { p: r.p }, geometry: { type: 'LineString', coordinates: r.line } }))),
    )
  }, [inspected, ready])

  useEffect(() => {
    if (match && ready) car.current?.setLngLat(match.points.snapped[at])
  }, [at, match, ready])

  // Any trip plays in about 30 seconds.
  useEffect(() => {
    if (!playing || !match) return
    const n = match.points.gps.length
    let pos = at >= n - 1 ? 0 : at
    let last = performance.now()
    let raf = requestAnimationFrame(function step(now) {
      // A frame can carry a time from just before playback started.
      pos += (Math.max(0, now - last) / 30_000) * n
      last = now
      const i = Math.min(n - 1, Math.floor(pos))
      setAt(i)
      const m = map.current
      if (m && !m.getBounds().contains(match.points.snapped[i])) m.panTo(match.points.snapped[i])
      if (i >= n - 1) return setPlaying(false)
      raf = requestAnimationFrame(step)
    })
    return () => cancelAnimationFrame(raf)
    // `at` is only the starting position.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [playing, match])

  const zoomIn = () =>
    match && map.current?.easeTo({ center: match.points.snapped[at], zoom: 17, duration: reducedMotion() ? 0 : 700 })

  const download = () => {
    if (!match) return
    const { gps, snapped, road, confidence, t } = match.points
    const out = fc([
      { ...line(match.route), properties: { kind: 'route', trip: match.trip_id } },
      ...snapped.map((p, i) => ({
        type: 'Feature' as const,
        properties: { kind: 'point', t: t[i], road: road[i], confidence: confidence[i], gps: gps[i] },
        geometry: { type: 'Point' as const, coordinates: p },
      })),
    ])
    const a = document.createElement('a')
    a.href = URL.createObjectURL(new Blob([JSON.stringify(out)], { type: 'application/geo+json' }))
    a.download = `pathsnap-${match.trip_id}.geojson`
    a.click()
    setTimeout(() => URL.revokeObjectURL(a.href), 1000)
  }

  const s = match?.summary
  const ev = match?.evaluation
  const conf = match?.points.confidence[at]

  return (
    <section className="work" id="try">
      <div className="work-head">
        <h2>Match a trip</h2>
        <p>Pick one of the ten test trips, or upload your own. The server matches it when you click.</p>
      </div>
      <div className="desk">
        <div className="side">
          <ul className="triplist" aria-label="Test trips">
            {trips.map((t) => (
              <li key={t.id}>
                <button type="button" aria-pressed={t.id === id} onClick={() => void run(matchTrip(t.id, true), t.id)}>
                  <b>{place(t.id)}</b>
                  <span>
                    {t.points.toLocaleString('en')} points, {minutes(t.duration_s)}
                  </span>
                </button>
              </li>
            ))}
          </ul>
          <Upload busy={busy} onFiles={(f) => run(matchUpload(f), null)} />
        </div>

        <div className="stage">
          <div className="map" ref={box} data-ready={ready && !busy && !!match} />
          <div className="layers" role="group" aria-label="Map layers">
            {LAYERS.map(([key, label]) => (
              <label key={key}>
                <input type="checkbox" checked={on[key]} onChange={(e) => setOn({ ...on, [key]: e.target.checked })} />
                <i className={`key ${key}`} />
                {label}
              </label>
            ))}
            <label>
              <input type="checkbox" checked={sure} onChange={(e) => setSure(e.target.checked)} />
              <i className="key sure" />
              Color by confidence
            </label>
          </div>
          {busy && (
            <p className="busy" role="status">
              Matching…
            </p>
          )}
          {error && (
            <p className="error" role="alert">
              {error}
            </p>
          )}
          {inspected && picked !== null && match && (
            <div className="inspect">
              <button type="button" className="close" onClick={() => setPicked(null)} aria-label="Close point details">
                <svg viewBox="0 0 16 16" width="14" height="14" aria-hidden="true">
                  <path d="M2 2l12 12M14 2L2 14" stroke="currentColor" strokeWidth="2" />
                </svg>
              </button>
              <h3>Point {picked + 1}</h3>
              <table>
                <thead>
                  <tr>
                    <th>Road</th>
                    <th>Distance</th>
                    <th>Model</th>
                  </tr>
                </thead>
                <tbody>
                  {inspected.roads.map((r) => (
                    <tr key={r.id} className={r.id === match.points.road[picked] ? 'chosen' : ''}>
                      <td>
                        {r.id}
                        {r.id === match.points.road[picked] && ' (chosen)'}
                      </td>
                      <td>{r.distance_m.toFixed(1)} m</td>
                      <td>{pct(r.p)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
          <div className="player">
            <button type="button" className="play" disabled={!match} onClick={() => setPlaying(!playing)}>
              {playing ? 'Pause' : 'Play trip'}
            </button>
            <input
              type="range"
              min={0}
              max={(s?.points ?? 1) - 1}
              value={at}
              disabled={!match}
              aria-label="Position in the trip"
              aria-valuetext={match ? `Point ${at + 1} of ${s!.points}` : undefined}
              onChange={(e) => {
                setPlaying(false)
                setAt(Number(e.target.value))
              }}
            />
            <output>{match ? clock(match.points.t[at]) : '0:00'}</output>
            <span className="now">{conf == null ? 'No road matched' : `${pct(conf, 0)} sure`}</span>
            <button type="button" className="quiet" disabled={!match} onClick={zoomIn}>
              Show vehicle
            </button>
          </div>
        </div>
      </div>

      {s && (
        <dl className="facts" aria-live="polite">
          {ev && (
            <div className="main">
              <dt>Points on the right road</dt>
              <dd>{pct(ev.top1)}</dd>
              <p>Checked on the server against the recorded route. Nearest road alone gets {pct(ev.top1_nearest)}.</p>
            </div>
          )}
          <div>
            <dt>Route length</dt>
            <dd>{s.route_km.toFixed(1)} km</dd>
            <p>{s.route_pieces === 1 ? 'In one unbroken piece.' : `In ${s.route_pieces} pieces, split where the GPS stops or no road connects.`}</p>
          </div>
          <div>
            <dt>Changed from the nearest road</dt>
            <dd>{s.corrected_points.toLocaleString('en')}</dd>
            <p>of {s.points.toLocaleString('en')} points{s.unmatched_points ? `; ${s.unmatched_points} had no road nearby` : ''}.</p>
          </div>
          <div>
            <dt>Time to match</dt>
            <dd>{Math.round(match!.timing_ms.total)} ms</dd>
            <p>Searching {s.roads_searched.toLocaleString('en')} roads.</p>
          </div>
          <div className="get">
            <button type="button" className="button dark" onClick={download}>
              Download GeoJSON
            </button>
          </div>
        </dl>
      )}
    </section>
  )
}
