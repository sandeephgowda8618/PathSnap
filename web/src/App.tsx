import { lazy, Suspense, useEffect, useState } from 'react'
import { getReports, matchTrip, type Match, type Reports } from './api'
import { Confidence, Signals, Trips } from './parts/Evidence'
import Hero from './parts/Hero'
import Nearest from './parts/Nearest'
import Steps from './parts/Steps'
import { STORY } from './story'

const Workspace = lazy(() => import('./parts/Workspace'))
const REPO = 'https://github.com/sandeephgowda8618/PathSnap'

const CURL = `curl -F track=@trip.track \\
     -F nodes=@trip.nodes \\
     -F arcs=@trip.arcs \\
     http://localhost:8000/api/match/upload`

export default function App() {
  const [match, setMatch] = useState<Match | null>(null)
  const [reports, setReports] = useState<Reports | null>(null)
  useEffect(() => {
    // The map section reports connection problems; the drawings simply stay empty.
    matchTrip(STORY.trip).then(setMatch, () => {})
    getReports().then(setReports, () => {})
  }, [])
  const ev = reports?.evaluation

  return (
    <>
      <header className="top">
        <a className="name" href="#top">
          PathSnap
        </a>
        <nav aria-label="Main">
          <a href="#try">Match a trip</a>
          <a href="#how">How it works</a>
          <a href="#results">Results</a>
          <a href={REPO}>Code</a>
        </nav>
      </header>
      <main id="top">
        <Hero match={match} />
        <Suspense fallback={<section className="work" id="try" />}>
          <Workspace />
        </Suspense>
        <Nearest match={match} reports={reports} />
        <div id="how">
          <Steps match={match} />
        </div>
        {reports?.training && <Signals gain={reports.training.importance_gain} />}
        <div id="results">{ev && <Trips ev={ev} />}</div>
        {ev && <Confidence ev={ev} />}
        <section className="limits wrap">
          <h2>Where it still goes wrong</h2>
          <div>
            <h3>Shifted maps</h3>
            <p>Two training trips have a road map about 120 to 140 metres away from the GPS. No matcher can recover the right street from that, so those points were left out of training.</p>
          </div>
          <div>
            <h3>Junctions</h3>
            <p>Where many short roads meet, several of them pass within a metre or two of the same point. The route is usually still right, but a point may land on the next road along.</p>
          </div>
          <div>
            <h3>The reference itself</h3>
            <p>The recorded routes give an order of roads, not one road per point. Points are aligned to the route automatically, so a few of the answers we score against are uncertain too.</p>
          </div>
        </section>
        <section className="own">
          <div className="wrap">
            <div>
              <h2>Run it on your own trips</h2>
              <p>Send three plain text files and get back JSON with a road, a position and a confidence for every point.</p>
              <a className="button light" href={REPO}>
                Get the code
              </a>
            </div>
            <pre tabIndex={0} aria-label="Example request">{CURL}</pre>
          </div>
        </section>
      </main>
      <footer className="wrap">
        <p>PathSnap began as a machine learning course hackathon and was rebuilt around a single model. Type: DINish, SIL Open Font License.</p>
      </footer>
    </>
  )
}
