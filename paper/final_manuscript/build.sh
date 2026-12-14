#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
python3 analysis/reproduce.py
tex_engine="${TECTONIC:-tectonic}"
"$tex_engine" --untrusted --keep-logs --keep-intermediates manuscript.tex
python3 tools/export_word.py
python3 tools/compare_formats.py
python3 tools/validate_manuscript.py
rm -f checks/word_export.json checks/word_export.tex checks/word_reader.log checks/word_writer.log
rm -f manuscript.blg manuscript.out
