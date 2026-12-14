AIR-SDI — MANUSCRIPT AND NUMERICAL REPRODUCTION MATERIALS

This package accompanies the manuscript "Same Meaning, Same Action? Assessing
Semantic Decision Invariance in LLM Governance". It contains manuscript
source, vector figures, aggregate figure data, and structured decision records.
No API access, credentials, or access to another repository is required for the
numerical reproduction below.

CONTENTS
manuscript.tex and sections/: manuscript and appendices in the official TMLR
  template, with author-year citations and an alphabetical bibliography.
tmlr.sty, tmlr.bst, fancyhdr.sty: unmodified official template files.
LICENSE_TEMPLATE.txt: license for the official template distribution.
references.bib: the 50 literature-review papers plus two statistical foundations.
figures/: eight vector figures and their data extracts.
data/benchmark_index.csv: 1,680 case records with cluster IDs, variant type,
  reviewed action, sampling stratum, provenance tag and frozen split.
data/judgments.csv: 8,640 action/confidence/repetition records and usage fields.
data/cluster_allocation.csv: the exact 240-cluster calibration/test assignment.
data/expected/: saved numerical outputs against which recomputation is checked.
analysis/reproduce.py: independent numerical recomputation from the structured
  records; expected outputs do not enter feature construction or ranking.
analysis/requirements.txt: versions used for the tested numerical environment.

REPRODUCE THE NUMERICAL RESULTS
From this directory, in a suitable Python environment:
  python -m pip install -r analysis/requirements.txt
  python analysis/reproduce.py
The program writes analysis/reproduced/reproduction.json. It checks benchmark
counts, per-model metrics, accuracy intervals, paired tests, routing features and
decisions, matched-coverage comparisons, calibration candidates, action metrics,
and descriptive paired intervals. It makes no model calls. The tested bundle
passes 57 numerical checks. This is reproducibility of the recorded action-level
analysis, not independent validation of the policy references or semantics.

BUILD THE MANUSCRIPT
With Tectonic installed:
  tectonic --untrusted manuscript.tex
A standard LaTeX installation can instead run:
  pdflatex manuscript.tex
  bibtex manuscript
  pdflatex manuscript.tex
  pdflatex manuscript.tex
The first Tectonic run may download standard typesetting dependencies. The
official TMLR template files and all included figures are supplied locally.

DATA SCOPE
Request texts, explanations, full provider outputs, and account metadata are not
included. The index therefore cannot support independent semantic-equivalence
review, reference adjudication, or verification of raw-output parsing. In
particular, the paper's five tolerant JSON extractions are an internal raw-data
audit result, not something that can be reconstructed from this minimized data.
The full source benchmark is not being released by this package. Numerical
reproduction does not resolve the stated limitations concerning model-assisted
references, generator/judge overlap, related scenarios, unmatched serving
conditions or post-hoc evaluation.

ZERO COVERAGE AND COST CONVENTIONS
Accepted error is undefined when no cases are accepted. Initial empty-candidate
upper bounds are encoded as 1; later diagnostics may be blank. No empty set can
pass calibration. Judge-call and token budgets include rejected inputs but omit
reformulation generation, pilots and human review. Token totals are not common
monetary or latency units across providers.

TEMPLATE PROVENANCE
Official repository: https://github.com/JmlrOrg/tmlr-style-file
Commit: 7bf90efe3a0debbba703c05c43f3ff7e4d4a2992
The template is distributed under its retained license. The manuscript does not
claim acceptance, certification or endorsement by TMLR.
