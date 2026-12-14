#!/usr/bin/env bash
# Frozen real experiment by default. --mock exercises the pipeline without inference.
set -euo pipefail
cd "$(dirname "$0")/.."
if [[ -x venv/bin/python ]]; then
    AIR_SDI_PYTHON="${AIR_SDI_PYTHON:-venv/bin/python}"
else
    AIR_SDI_PYTHON="${AIR_SDI_PYTHON:-python3}"
fi
AIR_SDI_ARGS=()
AIR_SDI_RAW="${AIR_SDI_RESULTS_DIR:-results/air_sdi_four_run_v4/raw}"
AIR_SDI_TABLES="${AIR_SDI_TABLES_DIR:-results/air_sdi_four_run_v4/tables}"
AIR_SDI_FIGURES="${AIR_SDI_FIGURES_DIR:-results/air_sdi_four_run_v4/figures}"
if [[ "${1:-}" == "--mock" ]]; then
    AIR_SDI_ARGS+=(--mock)
    AIR_SDI_RAW="${AIR_SDI_RESULTS_DIR:-results/demo/raw}"
    AIR_SDI_TABLES="${AIR_SDI_TABLES_DIR:-results/demo/tables}"
    AIR_SDI_FIGURES="${AIR_SDI_FIGURES_DIR:-results/demo/figures}"
    shift
fi
if [[ $# -ne 0 ]]; then
    echo "Usage: bash scripts/reproduce.sh [--mock]" >&2
    exit 2
fi
AIR_SDI_BENCHMARK="${AIR_SDI_BENCHMARK:-data/reviewed/air_sdi_v4_four_judges/air_sdi_v1.parquet}"
AIR_SDI_CONFIG="${AIR_SDI_CONFIG:-data/reviewed/air_sdi_v4_four_judges/experiment.yaml}"
AIR_SDI_MODELS="${AIR_SDI_MODELS:-data/reviewed/air_sdi_v4_four_judges/models.yaml}"
AIR_SDI_MANIFEST="${AIR_SDI_MANIFEST:-data/reviewed/air_sdi_v4_four_judges/frozen_manifest.json}"
"$AIR_SDI_PYTHON" scripts/run_judges.py --config "$AIR_SDI_CONFIG" --models-config "$AIR_SDI_MODELS" --benchmark "$AIR_SDI_BENCHMARK" --manifest "$AIR_SDI_MANIFEST" --results-dir "$AIR_SDI_RAW" "${AIR_SDI_ARGS[@]}"
"$AIR_SDI_PYTHON" scripts/compute_metrics.py --config "$AIR_SDI_CONFIG" --benchmark "$AIR_SDI_BENCHMARK" --results-dir "$AIR_SDI_RAW" --output-dir "$AIR_SDI_TABLES" "${AIR_SDI_ARGS[@]}"
"$AIR_SDI_PYTHON" scripts/run_routing.py --config "$AIR_SDI_CONFIG" --benchmark "$AIR_SDI_BENCHMARK" --results-dir "$AIR_SDI_RAW" --output-dir "$AIR_SDI_TABLES" "${AIR_SDI_ARGS[@]}"
"$AIR_SDI_PYTHON" scripts/generate_tables.py --results-dir "$AIR_SDI_TABLES" --figures-dir "$AIR_SDI_FIGURES"
echo "Pipeline complete: $AIR_SDI_TABLES"
