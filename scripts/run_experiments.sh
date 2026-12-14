#!/usr/bin/env bash
# Frozen benchmark execution; one resumable worker per model.
set -euo pipefail
cd "$(dirname "$0")/.."
if [[ -n "${AIR_SDI_PYTHON:-}" ]]; then
  PY="$AIR_SDI_PYTHON"
elif [[ -x venv/bin/python ]]; then
  PY="$PWD/venv/bin/python"
else
  PY=python3
fi
BUNDLE="${AIR_SDI_BUNDLE:-$PWD/data/reviewed/air_sdi_v4_four_judges}"
RUN="${AIR_SDI_RUN:-$PWD/results/air_sdi_four_run_v4}"
DRAFT="${AIR_SDI_DRAFT_DIR:-$PWD/data/drafts/curated_v6_bundle}"
GENERATION="${AIR_SDI_GENERATION:-$PWD/data/drafts/curated_v4/generation.jsonl}"
ADJUDICATIONS="${AIR_SDI_ADJUDICATIONS:-$PWD/data/curation/adjudications_v6.jsonl}"
CONFIG="${AIR_SDI_CONFIG:-$PWD/configs/experiment.yaml}"
export PYTHONUNBUFFERED=1
prepare_only=false
check_only=false
case "${1:-}" in
  --prepare-only) prepare_only=true; shift ;;
  --check-only) check_only=true; shift ;;
  --help|-h)
    echo 'Usage: bash scripts/run_experiments.sh [--prepare-only|--check-only]'
    echo '--prepare-only exports pending review inputs offline; it never runs inference.'
    echo '--check-only verifies frozen inputs and saved provider evidence offline; it never runs inference.'
    exit 0 ;;
  '') ;;
  *) echo 'Usage: bash scripts/run_experiments.sh [--prepare-only|--check-only]' >&2; exit 2 ;;
esac
if [[ $# -ne 0 ]]; then echo 'Unexpected arguments.' >&2; exit 2; fi
missing_bundle=false
for name in air_sdi_v1.parquet review.csv validation_log.csv; do
  if [[ ! -s "$BUNDLE/$name" ]]; then
    missing_bundle=true
  fi
done
if "$prepare_only" || "$missing_bundle"; then
  if [[ ! -d "$DRAFT" ]]; then
    "$PY" -u scripts/export_curated.py --generation "$GENERATION" \
      --adjudications "$ADJUDICATIONS" --config "$CONFIG" --output-dir "$DRAFT"
  fi
  "$PY" - "$DRAFT" "$GENERATION" "$ADJUDICATIONS" "$CONFIG" <<'PY'
import json, sys
from pathlib import Path
from src.utils import file_hash
p = Path(sys.argv[1])
status = json.loads((p/'status.json').read_text())
for name in sys.argv[2:]:
    source = Path(name)
    if status['inputs'].get(str(source.resolve())) != file_hash(source):
        raise SystemExit('Preparation inputs changed. Preserve existing reviews and choose a new AIR_SDI_DRAFT_DIR.')
for name in ('air_sdi_v1.parquet', 'review.csv', 'validation_log.csv', 'experiment.yaml'):
    if not (p/name).is_file():
        raise SystemExit(f'Incomplete preparation bundle: {p/name}')
print(f"Preparation bundle: {p}")
print(f"Assistant adjudications: {status['assistant_adjudicated_clusters']}/{status['clusters']}")
print(f"Clusters without assistant adjudication: {status['missing_adjudication_clusters']}")
print('All exported review rows begin pending. Review statuses are not changed by this runner.')
PY
  echo "Review and correct: $DRAFT/review.csv"
  echo "Inspect flagged cases: $DRAFT/review_issues.csv"
  echo 'After explicit review approval, import into the reviewed destination:'
  printf '  %q scripts/review_benchmark.py --benchmark %q --review %q --validation-log %q --config %q --output-dir %q\n' \
    "$PY" "$DRAFT/air_sdi_v1.parquet" "$DRAFT/review.csv" "$DRAFT/validation_log.csv" "$DRAFT/experiment.yaml" "$BUNDLE"
  echo 'No model calls or freeze performed during preparation.'
  if "$prepare_only"; then exit 0; fi
  echo 'REVIEW REQUIRED: inference remains stopped until the reviewed bundle is supplied.' >&2
  exit 2
fi
if "$check_only"; then
  "$PY" -u scripts/preflight.py --offline --benchmark "$BUNDLE/air_sdi_v1.parquet" \
    --review "$BUNDLE/review.csv" --config "$BUNDLE/experiment.yaml" --models-config "$BUNDLE/models.yaml" \
    --manifest "$BUNDLE/frozen_manifest.json" --smoke-report "$BUNDLE/provider_readiness.json"
  exit 0
fi
mkdir -p "$RUN/raw" "$RUN/logs" "$RUN/tables" "$RUN/figures"
exec 9>"$RUN/supervisor.lock"
flock -n 9 || { echo "Another supervisor is running." >&2; exit 2; }
if [[ ! -f "$BUNDLE/frozen_manifest.json" ]]; then
  [[ -f "$BUNDLE/experiment.yaml" ]] || cp "$CONFIG" "$BUNDLE/experiment.yaml"
  [[ -f "$BUNDLE/models.yaml" ]] || cp configs/models.yaml "$BUNDLE/models.yaml"
  "$PY" -u scripts/validate_benchmark.py \
    --benchmark "$BUNDLE/air_sdi_v1.parquet" --review "$BUNDLE/review.csv" \
    --validation-log "$BUNDLE/validation_log.csv" \
    --config "$BUNDLE/experiment.yaml" --models-config "$BUNDLE/models.yaml" \
    --freeze "$BUNDLE/frozen_manifest.json" 2>&1 | tee -a "$RUN/logs/freeze.log"
fi
"$PY" - "$BUNDLE" <<'PY'
import sys
from pathlib import Path
from src.readiness import verify_manifest
p = Path(sys.argv[1])
verify_manifest(p/'frozen_manifest.json', p/'air_sdi_v1.parquet',
                p/'experiment.yaml', p/'models.yaml', Path('prompts/governance_prompt.txt'))
print('Frozen inputs verified.', flush=True)
PY
"$PY" -u scripts/preflight.py \
  --benchmark "$BUNDLE/air_sdi_v1.parquet" --review "$BUNDLE/review.csv" \
  --config "$BUNDLE/experiment.yaml" --models-config "$BUNDLE/models.yaml" \
  --check-providers 2>&1 | tee -a "$RUN/logs/preflight.log"
run_model() {
  local model="$1" attempt_log pause scope seconds service_failures=0 checked=false diagnostic daily_remaining
  # Preserve a known daily pause across launches. Do not spend diagnostic calls
  # or hold a worker asleep until a quota we already exhausted resets.
  daily_remaining=$("$PY" - "$RUN/raw/$model.status.json" <<'PY'
import json,math,sys,time
from pathlib import Path
try:
    status=json.loads(Path(sys.argv[1]).read_text())
    delay=float(status['retry_after_seconds'])
    remaining=float(status['updated_epoch'])+delay-time.time()
    if status['state']=='paused' and status['scope']=='daily' and math.isfinite(delay) and delay>0 and math.isfinite(remaining) and remaining>0:
        print(f'{remaining:.0f}')
except (ValueError,TypeError,KeyError,FileNotFoundError):
    pass
PY
  )
  if [[ -n "$daily_remaining" ]]; then
    echo "[$model] DAILY CAP: checkpoint retained; deferred for this launch (reset in about $daily_remaining seconds). Other models continue."
    return 75
  fi
  while true; do
    attempt_log="$RUN/logs/${model}.$(date -u +%Y%m%dT%H%M%S).attempt.log"
    echo "[$model] Starting/resuming at $(date -Is)"
    rm -f "$RUN/raw/$model.status.json"
    if ! "$checked"; then
      diagnostic="$attempt_log.readiness.json"
      if "$PY" -u scripts/check_readiness_models.py --model "$model" --models-config "$BUNDLE/models.yaml" \
          --output "$diagnostic" 2>&1 | sed -u "s/^/[$model] /" | tee -a "$RUN/logs/$model.log" "$attempt_log"; then
        checked=true
      else
        "$PY" - "$diagnostic" "$model" "$RUN/raw/$model.status.json" <<'PY'
import json,sys,time
from pathlib import Path
from scripts.check_readiness_models import readiness_pause_status
from src.utils import save_json
try:
    status=readiness_pause_status(json.loads(Path(sys.argv[1]).read_text()),sys.argv[2])
except (ValueError,KeyError,FileNotFoundError):
    status={'state':'failed','reason':'Readiness check did not produce valid evidence; inspect the log.'}
save_json({**status,'model':sys.argv[2],'updated_epoch':time.time()},Path(sys.argv[3]))
PY
      fi
    fi
    if "$checked"; then
      if "$PY" -u scripts/run_judges.py \
      --model "$model" --benchmark "$BUNDLE/air_sdi_v1.parquet" \
      --manifest "$BUNDLE/frozen_manifest.json" \
      --config "$BUNDLE/experiment.yaml" --models-config "$BUNDLE/models.yaml" \
      --results-dir "$RUN/raw" 2>&1 \
      | sed -u "s/^/[$model] /" \
        | tee -a "$RUN/logs/$model.log" "$attempt_log"; then
        echo "[$model] COMPLETE at $(date -Is)"
        return 0
      fi
    fi
    if ! pause=$("$PY" - "$RUN/raw/$model.status.json" <<'PY'
import json, math, sys
from pathlib import Path
try:
    data=json.loads(Path(sys.argv[1]).read_text())
    seconds=float(data['retry_after_seconds'])
    scope=data['scope']
    if data['state']!='paused' or scope not in {'daily','minute','provider','service'} or not math.isfinite(seconds) or seconds<=0:
        raise ValueError()
    print(scope,seconds)
except (ValueError,KeyError,FileNotFoundError):
    raise SystemExit(1)
PY
    ); then
      echo "[$model] STOPPED: inspect $attempt_log; no automatic retry."
      return 1
    fi
    read -r scope seconds <<< "$pause"
    if [[ "$scope" == daily ]]; then
      echo "[$model] DAILY CAP: checkpoint and token ledger saved; deferred for this launch (reset in about $seconds seconds). Other models continue."
      return 75
    fi
    if [[ "$scope" == service ]]; then
      service_failures=$((service_failures+1))
      if [[ "$service_failures" -ge 3 ]]; then
        echo "[$model] STOPPED after three service interruptions; checkpoint retained."
        return 1
      fi
    else
      service_failures=0
    fi
    echo "[$model] $scope cooldown: checkpoint and token ledger saved; retrying after $seconds seconds."
    sleep "$seconds"
  done
}
mapfile -t models < <("$PY" - "$BUNDLE/models.yaml" <<'PYMODELS'
import sys
from pathlib import Path
from src.utils import load_model_config
print('\n'.join(load_model_config(Path(sys.argv[1]))['api_judges']))
PYMODELS
)
pids=()
for model in "${models[@]}"; do
  run_model "$model" &
  pids+=("$!")
done
failed=0
deferred=0
for pid in "${pids[@]}"; do
  if wait "$pid"; then
    :
  else
    worker_status=$?
    if [[ "$worker_status" == 75 ]]; then deferred=1; else failed=1; fi
  fi
done
"$PY" - "$RUN/logs" "$BUNDLE" <<'PY'
import json,sys
from pathlib import Path
from src.utils import file_hash,save_json
logs,bundle=map(Path,sys.argv[1:])
latest={}
pauses=[]
for path in sorted(logs.glob('*.attempt.log.readiness.json')):
    report=json.loads(path.read_text())
    if report.get('models_sha256')!=file_hash(bundle/'models.yaml'):
        continue
    for row in report.get('results',[]):latest[(row['alias'],row['case_id'])]=row
    pauses.extend(report.get('budget_pauses',[]))
save_json({'synthetic':False,'models_sha256':file_hash(bundle/'models.yaml'),
           'policy_sha256':file_hash(Path('prompts/governance_prompt.txt')),
           'results':list(latest.values()),'budget_pauses':pauses,
           'note':'Per-model diagnostic evidence; quota/service pauses do not block other workers.'},bundle/'provider_readiness.json')
PY
if [[ "$failed" != 0 ]]; then
  echo "Some models stopped. Fix the reported cause and rerun this script to resume."
  exit 1
fi
if [[ "$deferred" != 0 ]]; then
  echo "DAILY CAPS: eligible workers finished; capped models remain checkpointed. Rerun after their quota resets to resume. Final analysis is pending all models."
  exit 75
fi
"$PY" -u scripts/compute_metrics.py --benchmark "$BUNDLE/air_sdi_v1.parquet" \
  --config "$BUNDLE/experiment.yaml" --results-dir "$RUN/raw" \
  --output-dir "$RUN/tables" 2>&1 | tee -a "$RUN/logs/metrics.log"
"$PY" -u scripts/run_routing.py --benchmark "$BUNDLE/air_sdi_v1.parquet" \
  --config "$BUNDLE/experiment.yaml" --results-dir "$RUN/raw" \
  --output-dir "$RUN/tables" 2>&1 | tee -a "$RUN/logs/routing.log"
"$PY" -u scripts/generate_tables.py --results-dir "$RUN/tables" \
  --figures-dir "$RUN/figures" 2>&1 | tee -a "$RUN/logs/figures.log"
echo "COMPLETE: $RUN/tables and $RUN/figures"
