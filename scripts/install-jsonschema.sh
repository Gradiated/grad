#!/usr/bin/env sh
# Installs the reference worker's dependencies, hash-pinned: jsonschema (record
# validation), and pyarrow and duckdb (dataset parts and the folds that make
# dataset versions readable). Their entries (and their dependencies') are taken
# from the trainer's CPU lock, so the two never drift.
# Usage: scripts/install-jsonschema.sh [python]
set -eu
python=${1:-python3}
lock="$(dirname "$0")/../server/trainer/requirements-cpu.lock"
reqs=$(mktemp)
trap 'rm -f "$reqs"' EXIT
awk '/^[a-z]/ { keep = ($1 ~ /^(attrs|jsonschema|jsonschema-specifications|referencing|rpds-py|typing-extensions|pyarrow|duckdb)==/) } keep' "$lock" > "$reqs"
"$python" -m pip install --require-hashes --no-deps -r "$reqs"
