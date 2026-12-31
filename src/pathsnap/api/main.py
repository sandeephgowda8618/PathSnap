"""FastAPI app: matching endpoints, plus the built website when web/dist exists."""

from __future__ import annotations

import logging
import os
import time
from contextlib import asynccontextmanager
from typing import Annotated

import anyio
from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from .. import __version__
from ..config import ROOT, load_config
from ..io import TripFormatError, parse_trip
from .service import Service

log = logging.getLogger("uvicorn.error")
MAX_FILE_BYTES = 40 * 1024 * 1024
MAX_POINTS = 50_000


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.service = await anyio.to_thread.run_sync(Service, load_config(os.getenv("PATHSNAP_CONFIG")))
    app.state.slots = anyio.CapacityLimiter(int(os.getenv("PATHSNAP_WORKERS", "2")))
    yield


app = FastAPI(title="PathSnap", version=__version__, lifespan=lifespan)
app.add_middleware(GZipMiddleware, minimum_size=2048)


class MatchRequest(BaseModel):
    trip_id: str = Field(pattern=r"^\d{8}$", examples=["00000052"])


@app.middleware("http")
async def request_log(request: Request, call_next):
    t0 = time.perf_counter()
    response = await call_next(request)
    if request.url.path.startswith("/api"):
        ms = (time.perf_counter() - t0) * 1000
        log.info("%s %s -> %s in %.0f ms", request.method, request.url.path, response.status_code, ms)
    return response


@app.exception_handler(TripFormatError)
async def bad_trip(_: Request, exc: TripFormatError):
    return JSONResponse({"detail": str(exc)}, status_code=422)


@app.get("/api/health")
def health(request: Request) -> dict:
    s: Service = request.app.state.service
    return {"status": "ok", "version": __version__, "trips": len(s.folders), "model": s.bundle.meta["algorithm"]}


@app.get("/api/trips")
def trips(request: Request) -> list[dict]:
    return request.app.state.service.trips


@app.get("/api/metrics")
def metrics(request: Request) -> dict:
    return request.app.state.service.reports


@app.post("/api/match")
async def match(body: MatchRequest, request: Request) -> JSONResponse:
    s: Service = request.app.state.service
    if body.trip_id not in s.folders:
        raise HTTPException(404, f"There is no trip {body.trip_id}.")
    out = await anyio.to_thread.run_sync(s.match_known, body.trip_id, limiter=request.app.state.slots)
    return JSONResponse(out)


async def _read(f: UploadFile, name: str) -> bytes:
    data = await f.read(MAX_FILE_BYTES + 1)
    if len(data) > MAX_FILE_BYTES:
        raise HTTPException(413, f"The {name} file is over {MAX_FILE_BYTES // 2**20} MB.")
    return data


@app.post("/api/match/upload")
async def match_upload(
    request: Request,
    track: Annotated[UploadFile, File(description="longitude latitude seconds, one point per line")],
    nodes: Annotated[UploadFile, File(description="longitude latitude, one node per line")],
    arcs: Annotated[UploadFile, File(description="from_node to_node, one road per line")],
) -> JSONResponse:
    files = [await _read(track, ".track"), await _read(nodes, ".nodes"), await _read(arcs, ".arcs")]
    s: Service = request.app.state.service

    def run():
        raw = parse_trip("upload", *files)
        if len(raw.t) > MAX_POINTS:
            raise TripFormatError(f".track has {len(raw.t):,} points; the limit is {MAX_POINTS:,}")
        return s.match_raw(raw)

    return JSONResponse(await anyio.to_thread.run_sync(run, limiter=request.app.state.slots))


_dist = ROOT / "web" / "dist"
if _dist.exists():
    app.mount("/", StaticFiles(directory=_dist, html=True), name="web")
