#!/bin/bash
# Build a PDF from a Markdown report: pandoc -> self-contained HTML -> Chromium (Playwright) print.
#   bash report/build_pdf.sh                                   # REPORT.md -> Phase2_Report.pdf
#   bash report/build_pdf.sh FINAL_REPORT.md Final_Report.pdf  # the final report
# Run from Phase_2_Investigator/. Needs pandoc and Node's playwright with Chromium (preinstalled in the build environment).
set -e
cd "$(dirname "$0")/.."
TMP=$(mktemp -d)
IN=${1:-REPORT.md}
OUT=${2:-Phase2_Report.pdf}
pandoc "$IN" -f markdown+gfm_auto_identifiers+lists_without_preceding_blankline-yaml_metadata_block-implicit_figures \
  --mathml --standalone --embed-resources --css report/report.css --metadata pagetitle="Go2 Crime Scene Investigator Report" -o "$TMP/r.html"
# figure captions: paragraphs that consist only of an italic "Figure ..." line
python3 - "$TMP/r.html" <<'PY'
import re, sys
p = sys.argv[1]; s = open(p, encoding="utf-8").read()
s = re.sub(r'<p><em>(Figure [^<]*(?:<[^/][^>]*>[^<]*</[^>]+>[^<]*)*)</em></p>', r'<p class="caption">\1</p>', s)
open(p, "w", encoding="utf-8").write(s)
PY
node report/to_pdf.js "$TMP/r.html" "$PWD/$OUT"
rm -rf "$TMP"
echo "-> $OUT"
