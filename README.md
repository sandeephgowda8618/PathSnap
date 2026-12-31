# PathSnap

PathSnap matches noisy GPS trips to the roads they were driven on. One LightGBM model scores the roads near each GPS point, and a hidden Markov model with Viterbi decoding joins them into a route a vehicle could have driven.

![The PathSnap website](docs/site.png)

Pick a test trip or upload your own, play it back, and compare the raw GPS points (orange) with the matched route (blue).

![Matching a trip in Nizhny Novgorod: 98.4% of points on the right road](docs/match-a-trip.png)

## Results

Ten test trips, 19,160 GPS points, in areas that do not overlap the 80 training trips. A point counts as correct only if it is on the right road **and** in the right direction. Points without a match count as wrong.

| | Points correct | Neighbouring points connect | Route F1 (mean per trip) |
|---|---|---|---|
| Nearest road, direction from heading | 83.4% | | |
| LightGBM alone | 94.0% | 99.0% | 97.6% |
| **LightGBM + Viterbi** | **96.1%** | **99.9%** | **99.2%** |

| Model (test trips) | Points correct | Macro F1 | Candidate log loss | Point log loss |
|---|---|---|---|---|
| Untuned | 93.4% | 0.964 | 0.0367 | 0.205 |
| Tuned | 94.0% | 0.967 | 0.0318 | 0.174 |

- 5-fold cross-validation by trip: 93.3% ± 1.9% for the tuned model alone, 92.9% untuned.
- The right road is missing from the candidates for 0.17% of test points.
- Matching takes about 50 ms per 1,000 points on an Apple M4 Pro.
- Viterbi fixed 544 points and broke 146.

Everything above comes from [`reports/evaluation.json`](reports/evaluation.json) and [`reports/training.json`](reports/training.json). Per-trip scores are in [`reports/evaluation_trips.csv`](reports/evaluation_trips.csv).

## Run it

Needs Python 3.11+ and Node 22+.

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -e '.[train,dev]'
cd web && npm ci && npm run build && cd ..
pathsnap serve            # http://127.0.0.1:8000, add --port if 8000 is taken
```

Or with Docker:

```bash
docker build -t pathsnap . && docker run -p 8000:8000 pathsnap
```

The trained model and the ten test trips are in the repository, so this works without the training data. To reach it from another laptop, run `pathsnap serve --host 0.0.0.0`.

## Retrain it

Put the 80 training trips somewhere and set `paths.train` in [`configs/default.yaml`](configs/default.yaml). Each trip is a folder with `.track`, `.nodes`, `.arcs` and `.route` files named after it.

```bash
pathsnap audit       # data-quality report
pathsnap train       # cross-validate, tune, calibrate, save to models/ (about 13 minutes)
pathsnap evaluate    # score the test trips, write reports/ and figures
pathsnap maps        # one interactive Folium map per test trip
```

## How it works

1. **Clean** (`network.py`). Drop invalid and repeated points, project to metres around the trip, split at gaps over 3 minutes, crop the road network.
2. **Candidates** (`candidates.py`). All roads within 60 m, at most 16. Each direction is its own road. Points with none search up to 250 m.
3. **Features** (`features.py`). 36 per candidate: distance, heading against the road at several time scales, speed, road shape, and how well the points 20 m and 60 m before and after fit roads reachable from this one.
4. **Model** (`model.py`, `training.py`). LightGBM scores each candidate. A softmax over a point's candidates gives probabilities, with one temperature fitted on out-of-fold scores.
5. **Decoder** (`decoder.py`). States are candidate roads. Emissions are the model's log probabilities. Transitions compare the shortest driving distance with the distance the GPS moved. Forward-backward gives each match a confidence.
6. **Route** (`decoder.py`). Shortest paths fill in the roads between matched points.

**Why LightGBM.** The features are tabular and mixed in scale, some are missing at the ends of a trip, and the relationships are full of thresholds. Boosted trees handle all of that without scaling or imputation, run quickly on a CPU, and give scores that calibrate well enough for the decoder.

**Labels.** `.route` lists roads in order, not one per GPS point. `labels.py` aligns points to positions along the route with a separate Viterbi pass, so loops and out-and-back drives get the right label where "nearest road on the route" would not.

**Tuning.** Optuna's TPE sampler ran 30 trials over eight LightGBM parameters, minimising the point log loss on held-out trips, then 60 trials over four decoder parameters on out-of-fold predictions. Test trips were not used for either.

## Guards against leakage

These are tests, not just intentions (`tests/test_integrity.py`):

- Folds are made of whole trips.
- The prediction modules cannot import the route loader, and `RawTrip` has no route field.
- Deleting the `.route` file does not change a prediction.
- Training and the API build identical features.
- The API returns scores for test trips but never the reference route.

## API

| Method | Path | |
|---|---|---|
| GET | `/api/health` | Status and model |
| GET | `/api/trips` | The bundled trips |
| POST | `/api/match` | `{"trip_id": "00000052"}` |
| POST | `/api/match/upload` | Files `track`, `nodes`, `arcs` |
| GET | `/api/metrics` | Evaluation and training reports |

Interactive docs are at `/docs`.

## Known limits

- **Shifted maps.** In training trips 33 and 54 the roads are about 120 to 140 m from the GPS. Points over 40 m from their reference are left out of training (11% of all points), and no matcher could place them reliably.
- **Junctions.** Where several short roads meet, a point can land on the next road along. That is why points correct (96.1%) trails route F1 (99.2%).
- **Uncertain references.** Labels come from an automatic alignment, so some of the remaining errors are label errors.
- **Whole trips only.** Features look ahead in time, so this is for recorded trips, not live tracking.
- **Decoder tuning helped little.** It moved out-of-fold accuracy from 95.69% to 95.73%.

## Checks

```bash
pytest -q                                             # unit, integrity and API tests
ruff check src tests && ruff format --check src tests
cd web && npx playwright install chromium && node scripts/shoot.mjs http://127.0.0.1:8000 shots
```

The last one drives the site in a browser on desktop and phone sizes. CI runs all three.

## Credits

The trips are from the PathSnap course hackathon dataset. The optional street map layer uses OpenStreetMap tiles. The typeface is [DINish](https://github.com/playbeing/dinish) (SIL Open Font License).
