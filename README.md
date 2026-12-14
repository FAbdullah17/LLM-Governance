# AIR-SDI: Semantic Decision Invariance for LLM Governance

AIR-SDI evaluates action consistency across reformulated requests and studies
selective acceptance, abstention, and voting under a common governance policy.
The completed study contains 240 semantic clusters, 1,680 distinct cases, and
8,640 saved judgments from four served models. All commands below run from the
repository root.

## Project layout

```text
configs/                    Current model, experiment, and routing settings
src/                        Inference adapters, evaluation, routing, statistics
scripts/                    Preparation, validation, execution, and analysis CLIs
tests/                      Offline regression tests
prompts/                    Governance policy and construction templates
data/benchmark/seeds.csv    Source seed index
data/drafts/curated_v4/      Construction inputs used by the exporter
data/curation/              Construction adjudication records
data/reviewed/air_sdi_v4_four_judges/  Frozen benchmark and review evidence
results/air_sdi_four_run_v4/          Completed primary run
results/air_sdi_router_v2/            Exploratory routing analysis
results/air_sdi_router_v2_initial/    Initial boundary-calculation evidence
results/literature_review_2026-12-11/ Literature catalogue and reference evidence
paper/final_manuscript/      Current manuscript and numerical reproduction package
```

Current paths and model aliases are recorded in `configs/active_run.json`.
The active cohort is Gemini Flash-Lite, Qwen, GPT-OSS, and Llama Scout. Frozen
serving aliases, settings, and hashes are retained with the reviewed benchmark.

## Environment and tests

```bash
python3 -m venv venv
source venv/bin/activate
python -m pip install -r requirements.txt
python -m pytest -q
```

For a source checkout without the local study assets, run
`python -m pytest -q -m "not local_study"`, as CI does. The two `local_study`
tests additionally verify the completed frozen benchmark and its construction
records; they run with the full command above when those assets are present.

`requirements-core.txt` provides the execution and numerical-analysis dependencies.
The full requirements also include source acquisition and embedding screening.
Credentials belong in `.env`, which is excluded from Git. `.env.example` lists
the supported variable names. Offline tests use fixtures and mock transports.

Construction records, reviewed execution bundles, quota state, and full results
are local artifacts excluded from Git. They include historical execution notes
and machine-specific frozen manifests needed to verify the original run. The
versionable publication data are the minimized records in
`paper/final_manuscript/data/`; see its reviewer README for their scope.

## Verify the completed study

Verify frozen inputs and saved readiness evidence without model calls:

```bash
bash scripts/run_experiments.sh --check-only
```

Recompute the manuscript's numerical checks from the minimized structured records:

```bash
venv/bin/python paper/final_manuscript/analysis/reproduce.py
```

The numerical report is written under
`paper/final_manuscript/analysis/reproduced/`. It covers recorded actions and
statistics; it does not independently establish semantic equivalence or label
correctness. Full request texts and provider response bodies are not included
in the minimized package.

## Manuscript

The current source is `paper/final_manuscript/manuscript.tex`, with sections,
figures, tables, references, and reproduction data beside it. The primary PDF
is `manuscript.pdf`; `manuscript.docx` is the editable companion. The complete
source distribution is `paper/SDI_Manuscript_Editable.zip`.

```bash
cd paper/final_manuscript
python3 -m pip install -r requirements-editing.txt
bash build.sh
```

Tectonic, Pandoc, and `pdftoppm` must be installed. See that directory's README
for export details. Word and LaTeX use separate layout engines. Document checks
verify formatting and evidence integrity; they are not external AI-writing or
similarity tests. Manuscript source and publication assets are versionable;
compiled documents, temporary files, and local results remain ignored.

## Benchmark construction

Construction records remain available for reproducibility. Export a new review
bundle offline, without overwriting the frozen study:

```bash
venv/bin/python scripts/export_curated.py \
  --generation data/drafts/curated_v4/generation.jsonl \
  --adjudications data/curation/adjudications_v6.jsonl \
  --config configs/experiment.yaml \
  --output-dir data/drafts/new_review
```

The exporter creates pending review inputs. Generation and similarity screening
are not independent annotation. Review and validate a new bundle before freezing
it; use a new output directory for changed inputs. The reviewed four-model bundle
is immutable and must not be overwritten during preparation.

## Execution and analysis

Inference requires API credentials and can consume provider quota. Resume or run
the frozen cohort explicitly with:

```bash
bash scripts/run_experiments.sh
```

The runner uses one resumable worker per model, preserves checkpoints, and defers
models that reach a daily cap. `.state/rate_limits/` retains quota accounting
between launches. Do not delete it to reset an exhausted allowance.

Inspect saved usage without model calls:

```bash
venv/bin/python scripts/token_budget.py --json
```

`compute_metrics.py`, `run_routing.py`, and `generate_tables.py` operate on saved
outputs. Their defaults select the completed four-model study. Use explicit
output directories for alternate analyses. `run_router_v2.py` reads the exploratory
protocol in `configs/router_v2.json`; a changed analysis should use a separate
configuration and output location. `reproduce.sh --mock` exercises a synthetic
pipeline; mock outputs must never be reported as research observations.

## Interpretation and provenance

The benchmark uses model-assisted references and author review, not a blinded
independent annotation panel. Cluster membership is preserved across the split,
but related scenarios can occur on both sides. Serving conditions and provider
implementations vary. Router V2 reuses inspected data and is exploratory.

The recorded calibration analyses accept no test clusters. Accepted error is
undefined at zero coverage. Some voting and agreement rules lower observed error
at additional acquisition cost; the current study does not establish useful
certified acceptance, equal-budget superiority, or improved human-review outcomes.
Scientific review records, frozen manifests, original judgments, and protocol
limitations are retained with the study.
