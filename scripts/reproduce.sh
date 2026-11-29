#!/usr/bin/env bash
# Reproduce every number and figure of the repository from scratch.
# Timings measured on an Apple M2 laptop (8 GB); the CNN runs use the MPS backend.
set -euo pipefail
cd "$(dirname "$0")/.."
run() { uv run python -m "knee_rehab_alerts.$1" "${@:2}"; }

# 1. Data (~2 min, 290 MB + 140 MB downloaded)
run data.download
run data.phytmo                      # partial download of PHYTMO via HTTP range requests
run data.build                       # three sensor views -> data/processed/

# 2. References and leakage demo (~15 min, CPU)
run run --model prior --cv loso
run run --model rules --cv loso
run run --model features_gb --cv loso
run run --model features_gb --cv random
run run --model minirocket --cv loso
run run --model minirocket --cv random

# 3. Ablations (~40 min, CPU)
run run --model minirocket --cv loso --no-emg
run run --model minirocket --cv loso --view brace_bilateral
run run --model minirocket --cv loso --view full

# 4. CNN (~45 min per LOSO run on MPS)
run run --model cnn --cv loso
run run --model cnn --cv loso --no-emg
run run --model cnn --cv group5
run run --model cnn_noaug --cv group5
run run --model minirocket --cv group5

# 5. Deployable models, external validation, explanations, export (~10 min)
run train_final
run train_final --no-emg
run external
run explain
run export
uv run python app/make_examples.py
uv run python app/make_extras.py      # reference corridors + attention maps for the demo

# 6. Tables, figures and the README GIF
run report
run figures
uv run --with playwright python scripts/record_demo_gif.py
