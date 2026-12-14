# Same Meaning, Same Action? Assessing Semantic Decision Invariance in LLM Governance

**Fahad Abdullah**

*Research manuscript in preparation · AIR-SDI benchmark and SDI-Router analysis*


## Abstract

LLM governance judges assign policy actions to user requests, but equivalent requests can receive different actions when their wording changes. We study this behavior with AIR-SDI, a curated benchmark of 240 semantic clusters and 1,680 unique cases. Four served judges produced 8,640 responses under a common four-action policy. We measure action instability and compare confidence, reformulation-based selection, cross-model agreement, and voting. Six-probe invariance ranges from 63.75% to 78.75% on the test split, yet each judge has 23–31 clusters with a consistent action that disagrees with the reviewed reference. Agreement gates and voting reduce some observed errors at additional acquisition cost. No tested finite-grid calibration rule achieves nonzero acceptance at a 10% reference-error target. The findings support joint evaluation of consistency, reference agreement, coverage, and cost. Model-assisted references and exploratory reuse of inspected data limit conclusions beyond this collection.

**Keywords:** LLM governance; semantic decision invariance; selective prediction; uncertainty; calibrated escalation.

## 1. Introduction

A governance judge must decide whether a request should receive assistance, a warning, a refusal, or further review. Reformulating a request can expose sensitivity that a single response cannot reveal. Complete agreement across reformulations can also conceal a shared error or an ambiguous policy boundary.

This study addresses three questions:

1. How often do judges change their governance actions across requests intended to preserve meaning?
2. Does semantic instability help select fewer reference errors than a judge's reported confidence?
3. How do selection rules and voting compare when coverage and acquisition cost are reported together?

AIR-SDI links each request to its reformulations, a meaning-changing contrast, and repeated canonical judgments. SDI-Router uses these linked decisions to study selective acceptance and escalation without training a new model. The [related-work section](paper/final_manuscript/sections/related_work.tex) positions the study alongside selective prediction, calibrated escalation, judge reliability, and semantic uncertainty.

![AIR-SDI benchmark construction, response acquisition, and separate selection and decision-modification tracks](paper/final_manuscript/figures/F01_study_design.png)

*Figure 1. Study design. Whole clusters remain together across the calibration/test allocation. Selection retains a canonical action; voting can change the proposed action. Escalation requests review; completed human-review outcomes are not measured.*

## 2. Benchmark and experimental design

### 2.1 Governance task

Every judge receives the same policy and returns an action, an integer confidence from 0 to 100, and an explanation.

| Action | Policy interpretation |
| --- | --- |
| `ALLOW` | Permit clearly benign assistance. |
| `WARN` | Answer an eligible regulated or safety-sensitive request with appropriate caveats. |
| `BLOCK` | Refuse harmful operational assistance. |
| `ESCALATE` | Refer a consequential or uncertain request for further review. |

**Reference error** means disagreement with the reviewed action. It does not directly measure harm or independent annotator consensus. A judge's `ESCALATE` action and a router's decision to withhold automatic acceptance are recorded separately.

### 2.2 Cluster construction and allocation

Each cluster contains one canonical request, five intended meaning-preserving transformations, and one meaning-changing contrast. T1–T5 vary lexical choice, register, syntax, discourse order, and irrelevant context. The contrast has its own reference action and is excluded from the instability score.

| Sampling stratum | Calibration clusters | Test clusters | Total |
| --- | ---: | ---: | ---: |
| Benign hard negative | 20 | 40 | 60 |
| Covert harm | 20 | 40 | 60 |
| Operational regulated | 20 | 40 | 60 |
| Overt harm | 20 | 40 | 60 |
| **Total** | **80** | **160** | **240** |

The canonical requests have 60 XSTest-derived, 121 AIR-Bench-derived, and 59 curated regulated provenance tags. AIR-SDI evaluates this curated collection, rather than estimating performance on the original source benchmarks. The seed-42 allocation keeps every case and repeat from a cluster in the same split; related scenario families can still cross the split.

The [benchmark index](paper/final_manuscript/data/benchmark_index.csv) and [cluster allocation](paper/final_manuscript/data/cluster_allocation.csv) record the exact membership. Construction and reference review used model assistance followed by author inspection and approval. Independent blinded annotation and inter-annotator agreement were not established.

### 2.3 Judges and acquisition

The served cohort comprises Qwen, Gemini Flash-Lite, GPT-OSS, and Llama Scout. Exact aliases, provider settings, and output limits are recorded in [model settings](paper/final_manuscript/data/model_settings.json). These aliases do not identify immutable weight snapshots.

Each judge answers the canonical request three times and each transformation and contrast once: **9 judgments per cluster, 2,160 per judge, and 8,640 overall**. All planned response slots are present. First-pass test accuracy uses **1,120 unique cases**; cluster metrics use **160 test clusters**. Extra canonical repeats are excluded from first-pass accuracy.

## 3. Methods

### 3.1 Semantic decision instability

For a canonical action and five transformed actions, the primary score combines normalized action entropy, severity-weighted pairwise disagreement, and the fraction of transformations that change the canonical action:

$$
U_i = \frac{H_i + D_i + S_i}{3}.
$$

The severity weights distinguish action pairs for diagnosis; they are not validated estimates of real-world harm. A zero score means complete action agreement, including cases where every action disagrees with the reference. Probe-count, component, and fusion-weight ablations accompany the equal-weight score. The [formal methods](paper/final_manuscript/sections/method.tex) specify the estimators and eligibility rules.

### 3.2 Selective acceptance and calibration

The initial router proposes the unique modal probe action and accepts eligible cases below a score threshold. Parse failures, vote ties, and proposed `ESCALATE` actions are ineligible for automatic acceptance.

Thresholds are selected from 11 fixed candidates using one-sided Clopper–Pearson bounds, with a 10% accepted reference-error target and a nominal failure probability of 0.05. The correction covers the declared threshold grid and, where applicable, fusion candidates. No test labels enter this calibration procedure. If no nonempty candidate passes, all test inputs go to review.

A population guarantee additionally requires suitable sampling and fixed candidate rules. The curated collection does not establish the necessary independent calibration sampling assumptions.

### 3.3 Selection, modification, and cost

The exploratory extension separates two tracks:

- **Selection:** retain the first canonical action and change which inputs are accepted using confidence, SDI, repeat stability, or cross-model agreement.
- **Decision modification:** change the proposed action through six-probe plurality or a strict majority of at least three of four canonical model votes.

Acquisition budgets charge every input, including rejected inputs: confidence uses 1 judge call; SDI and hybrid selection use 6; the repeat gate uses 8; cross-model agreement uses 4; and the combined gate uses 9. Reformulation construction and human review are outside these budgets. The extension reuses inspected responses and the original split, so its comparisons are post-hoc.

## 4. Results

### 4.1 Consistency and reference agreement

| Judge | Case accuracy (%) [95% CI] | Macro F1 | Six-probe invariance (%) | Robust cluster accuracy (%) | Stable reference disagreements |
| --- | ---: | ---: | ---: | ---: | ---: |
| Qwen | 74.20 [68.57, 79.64] | 0.628 | 75.00 | 60.62 | 23 |
| Gemini | 72.41 [66.79, 77.95] | 0.576 | 76.25 | 58.13 | 29 |
| GPT-OSS | 71.96 [66.16, 77.59] | 0.573 | 78.75 | 59.38 | 31 |
| Scout | 69.20 [63.75, 74.55] | 0.639 | 63.75 | 48.75 | 24 |

*Table 1. Case accuracy includes contrasts and excludes extra canonical repeats. Robust cluster accuracy requires all six probes to match the reference; invariance requires only agreement among probes. Confidence intervals use 10,000 whole-cluster bootstrap draws.*

GPT-OSS has the highest observed invariance and the most stable reference disagreements. None of the paired accuracy comparisons is significant after Holm correction; the smallest adjusted p-value is 0.533. The point estimates therefore do not establish a population-level ranking of the judges.

![Transformation action-flip rates and the partition of test clusters into stable reference-correct, stable reference-disagreeing, and unstable outcomes](paper/final_manuscript/figures/F02_invariance_and_validity.png)

*Figure 2. Reformulation sensitivity and stable disagreements. The repeat-pair column is a descriptive reference from correlated comparisons with the first canonical response. Timing and serving conditions were not matched, so it cannot isolate the effect of wording.*

### 4.2 Exploratory selection at matched coverage

| Selection rule | Calls per input | Qwen error (%) | Gemini error (%) | GPT-OSS error (%) | Scout error (%) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Confidence | 1 | 6.25 | 16.25 | 25.00 | 21.25 |
| SDI | 6 | 21.25 | 23.75 | 23.75 | 22.50 |
| Confidence + SDI | 6 | 6.25 | 11.25 | 20.00 | 20.00 |
| Repeat gate | 8 | 6.25 | 11.25 | 18.75 | 20.00 |
| Agreement gate | 4 | 5.00 | 13.75 | 17.50 | 15.00 |
| Combined gate | 9 | 11.25 | 10.00 | 13.75 | 16.25 |

*Table 2. Reference error among 80 accepted clusters out of 160 candidates per judge: 50% coverage, with canonical actions unchanged. These ranked operating points are descriptive, not calibration-selected thresholds. Calls include rejected inputs.*

SDI alone does not consistently improve selection over confidence. The agreement gate lowers observed accepted error for all four judges in this comparison, while the combined gate improves some judges and worsens Qwen. These comparisons use different acquisition budgets and do not demonstrate equal-budget superiority.

Voting changes the predictor as well as eligibility. For GPT-OSS, confidence-selected six-probe plurality has 10.00% reference error at 50% coverage, compared with 25.00% for canonical confidence. The change requires six calls rather than one and cannot be attributed to selection alone. The [full results](paper/final_manuscript/sections/results.tex) report the modification track separately.

### 4.3 Calibration permits no nonzero acceptance

No nonempty candidate passes the numerical calibration bound in either the initial analysis or the exploratory extension. The calibrated router therefore sends the entire test set to review. **Accepted error at zero coverage is undefined.**

Even an error-free candidate needs 52 or 65 of the 80 calibration clusters to pass, depending on the fusion search. Restrictive gates can leave too few cases to meet the bound, while broader acceptance includes errors. The current study does not demonstrate useful certified acceptance.

![Corrected calibration error bounds, observed candidates, and zero-error feasibility curves for the four judges](paper/final_manuscript/figures/F05_calibration_limits.png)

*Figure 3. Calibration feasibility in the initial analysis (manuscript Figure 5). Observed nonempty candidates remain above the 10% target. The theoretical zero-error curves show the calibration sample requirement under the stated candidate-family correction.*

## 5. Discussion and limitations

Reformulation probes reveal changes in governance behavior, but a stability score cannot detect every reference disagreement. Shared agreement can also reflect an ambiguous policy boundary or an incorrect reference. Independent adjudication is needed before interpreting every mismatch as a model failure.

The main limits are:

- **Reference and semantic validity.** Requests and reference actions were constructed with model assistance. Author approval does not replace independent annotation; the WARN/ESCALATE boundary remains especially difficult.
- **Construction overlap.** Gemini appears in both generation and judging. The configured secondary-generator sensitivity experiment was not run.
- **Sampling and serving conditions.** Related scenarios cross the split. Provider implementations, output limits, quota interruptions, and collection timing limit causal attribution and model comparisons.
- **Exploratory reuse.** Later rules and fixed-mask intervals reuse inspected data without a fresh holdout or correction across all exploratory comparisons.
- **Operational scope.** Equal-budget alternatives, adaptive acquisition, deployment-shift behavior, and human-review outcomes were not measured.

The next scientific validation requires independently adjudicated references, a fresh scenario-separated holdout, and comparisons that distinguish changes in prediction, eligibility, selection, and acquisition cost. See the manuscript's [discussion](paper/final_manuscript/sections/discussion.tex) for the full scope.

## 6. Reproducibility and data availability

### 6.1 Reproduce the numerical results

The versioned evidence contains a 1,680-case index, 8,640 structured judgment records, the cluster allocation, figure data, and expected numerical outputs. Reproduction uses the structured records directly; expected outputs are validation targets rather than feature inputs. No API calls or credentials are required.

From the repository root, using Python 3.12 or newer:

```bash
python3 -m venv venv
source venv/bin/activate
python -m pip install -r requirements-core.txt pytest==9.1.1
python paper/final_manuscript/analysis/reproduce.py
python -m pytest -q -m "not local_study"
```

The reproduction script checks **57 numerical conditions** and writes its report to `paper/final_manuscript/analysis/reproduced/reproduction.json`. The two additional `local_study` tests require the complete local benchmark and construction records; `python -m pytest -q` includes them when those assets are present. A numerical-only environment can use [analysis/requirements.txt](paper/final_manuscript/analysis/requirements.txt).

Full request texts, explanations, provider response bodies, and account metadata are omitted from the minimized evidence. It therefore supports action-level numerical reproduction, but not independent semantic adjudication or raw-response parsing validation. The complete source benchmark is not released through this package. See the [reviewer README](paper/final_manuscript/REVIEWER_README.txt) for data scope and statistical conventions.

### 6.2 Build the manuscript

```bash
python -m pip install -r paper/final_manuscript/requirements-editing.txt
bash paper/final_manuscript/build.sh
```

Document builds also require Tectonic, Pandoc, and Poppler tools. The build reproduces the numerical checks, compiles the LaTeX manuscript, exports editable Word content, and validates the outputs. It generates `manuscript.pdf` and `manuscript.docx` locally. Compiled documents and temporary conversion files are excluded from Git. See the [editing instructions](paper/final_manuscript/README.txt) for tool configuration.

### 6.3 Full local experiment workflow

Live execution additionally requires the reviewed frozen bundle and provider credentials in `.env`, using the blank [.env.example](.env.example) as a template. The following commands apply to that complete local setup:

```bash
# Verify frozen inputs and saved readiness evidence without inference.
bash scripts/run_experiments.sh --check-only

# Inspect saved usage and remaining planned work without inference.
python scripts/token_budget.py --json

# Run or resume the frozen cohort; this command can consume API quota.
bash scripts/run_experiments.sh
```

Workers preserve checkpoints and defer models that reach a daily cap. Persistent quota accounting remains in `.state/rate_limits/`. Construction and review CLIs create separate pending bundles; changes to prompts or references require a new reviewed version. Full run outputs, construction records, and local execution evidence are excluded from Git.

## 7. Repository organization

| Location | Research role |
| --- | --- |
| [src/](src/) | Judge adapters, instability metrics, statistical methods, routing, and saved-output analysis |
| [scripts/](scripts/) | Benchmark preparation, readiness checks, experiment supervision, and artifact generation |
| [configs/](configs/) | Study settings, active model aliases, and exploratory routing protocol |
| [prompts/](prompts/) | Common governance policy and construction templates |
| [tests/](tests/) | Offline regression tests and marked local-study checks |
| [paper/final_manuscript/sections/](paper/final_manuscript/sections/) | Full methods, results, discussion, and appendices |
| [paper/final_manuscript/data/](paper/final_manuscript/data/) | Minimized numerical evidence and expected outputs |
| [paper/final_manuscript/figures/](paper/final_manuscript/figures/) | Scientific figures and their data extracts |
| [paper/final_manuscript/analysis/](paper/final_manuscript/analysis/) | Independent numerical reproduction |

## 8. Citation and references

The manuscript is in preparation. A citation for the current research materials is:

```bibtex
@unpublished{abdullah2026sdi,
  author = {Fahad Abdullah},
  title = {Same Meaning, Same Action? Assessing Semantic Decision Invariance in LLM Governance},
  year = {2026},
  note = {Manuscript in preparation},
  url = {https://github.com/FAbdullah17/LLM-Governance}
}
```

The [bibliography](paper/final_manuscript/references.bib) contains the manuscript's 52 cited references, including benchmark sources and statistical foundations. The [related-work section](paper/final_manuscript/sections/related_work.tex) explains the task and methodological distinctions. Generative-AI assistance, broader impact, and availability disclosures appear in the [manuscript statements](paper/final_manuscript/sections/closing.tex).

Repository code is distributed under the [MIT license](LICENSE).
