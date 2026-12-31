"""Command line: `pathsnap audit | train | evaluate | maps | match | serve`."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .config import load_config


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="pathsnap", description=__doc__)
    ap.add_argument("--config", type=Path, help="settings file (default: configs/default.yaml)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("audit", help="check the raw data and write reports/data_audit.csv")
    sub.add_parser("train", help="cross-validate, tune, calibrate and save the model")
    sub.add_parser("evaluate", help="score the saved model on the test trips")
    sub.add_parser("maps", help="write an interactive Folium map per test trip")
    m = sub.add_parser("match", help="match one trip folder and print the result as JSON")
    m.add_argument("folder", type=Path)
    s = sub.add_parser("serve", help="run the API and website")
    s.add_argument("--host", default="127.0.0.1")
    s.add_argument("--port", type=int, default=8000)
    args = ap.parse_args(argv)
    cfg = load_config(args.config)

    if args.cmd == "audit":
        from .audit import audit

        audit(cfg)
    elif args.cmd == "train":
        from .training import train

        train(cfg)
    elif args.cmd == "evaluate":
        from .evaluation import evaluate

        evaluate(cfg)
    elif args.cmd == "maps":
        from .evaluation import write_maps

        write_maps(cfg)
    elif args.cmd == "match":
        from .api.service import to_payload
        from .io import load_trip
        from .model import Bundle
        from .pipeline import match_trip

        match = match_trip(load_trip(args.folder), Bundle.load(cfg.path("models")))
        print(json.dumps(to_payload(match)))
    elif args.cmd == "serve":
        import uvicorn

        uvicorn.run("pathsnap.api.main:app", host=args.host, port=args.port)


if __name__ == "__main__":
    main()
