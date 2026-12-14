SDI MANUSCRIPT AND REPRODUCTION PACKAGE

manuscript.tex is the source master. sections/, tables/, figures/, and
references.bib contain its content and publication assets. manuscript.pdf is
the primary LaTeX PDF; manuscript.docx is the editable Word companion.
exports/manuscript_from_word.pdf is a direct rendering of that Word document.

Build from this directory:
  python3 -m pip install -r requirements-editing.txt
  bash build.sh
Tectonic, Pandoc, and pdftoppm are required. Explicit binaries can be selected:
  TECTONIC=/path/to/tectonic PANDOC=/path/to/pandoc bash build.sh

The build regenerates PDF and Word together, verifies shared text and retained
evidence, then removes disposable conversion files. The .aux, .bbl, and .log
files are generated metadata required for cross-reference and typesetting
checks; they are ignored by Git. Word equations and tables remain editable.
Word and LaTeX have different wrapping, fonts, and pagination.

Edit the author declaration in manuscript.tex to update author details. The
current author is Fahad Abdullah with a placeholder email. The named editing
copy uses the official TMLR preprint option. Prepare the journal's required
anonymous submission separately when submitting.

Checks:
  python3 tools/compare_formats.py
  python3 tools/validate_manuscript.py
These verify structure, native equations, references, synchronization, and
preservation of numerical evidence. They do not measure external AI-writing
scores, plagiarism similarity, scientific acceptance, or independent annotation.

Numerical reproduction without API access:
  python3 -m pip install -r analysis/requirements.txt
  python3 analysis/reproduce.py
See REVIEWER_README.txt for data scope and statistical conventions.

The official TMLR style files and their license are retained. Scientific
limitations and the AI-assistance disclosure remain in the manuscript. Generated
files can be rebuilt from this source; direct Word edits do not update TeX.
