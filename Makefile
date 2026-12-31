PY := .venv/bin/python
.PHONY: setup audit train evaluate maps web serve test lint check-web

setup:
	python3.12 -m venv .venv && .venv/bin/pip install -e '.[train,dev]' && cd web && npm ci
audit:
	.venv/bin/pathsnap audit
train:
	.venv/bin/pathsnap train
evaluate:
	.venv/bin/pathsnap evaluate
maps:
	.venv/bin/pathsnap maps
web:
	cd web && npm run build
serve:
	.venv/bin/pathsnap serve
test:
	.venv/bin/pytest -q
lint:
	.venv/bin/ruff check src tests && .venv/bin/ruff format --check src tests && cd web && npm run lint
check-web:
	cd web && node scripts/shoot.mjs http://127.0.0.1:8000 shots
