#!/usr/bin/env bash
# Semaine 1 de bout en bout. Usage : bash run_week1.sh            (vraies données)
#                                    bash run_week1.sh --synthetic (test du pipeline)
set -euo pipefail
cd "$(dirname "$0")"
if [[ "${1:-}" == "--synthetic" ]]; then
  python scripts/make_synthetic_data.py
else
  python scripts/00_download_data.py
fi
python -m pytest -q tests
python scripts/01_inventory.py "$@"
python scripts/02_compatibility.py "$@"
python scripts/03_baselines.py "$@"
echo "Résultats : results/$([[ "${1:-}" == "--synthetic" ]] && echo synthetic || echo real)/"
