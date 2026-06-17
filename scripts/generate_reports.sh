#!/usr/bin/env bash
#
# Generate the CosmicGPT HTML reports and publish them into docs/ (for GitHub Pages).
#
# Reports are first written to runs/ (gitignored scratch), then copied into docs/
# alongside the committed index.html / .nojekyll. Override any setting via env vars:
#
#   ORBIT=SAA FLUX_MULT=1e3 ./scripts/generate_reports.sh
#
# Settings:
#   ORBIT           orbit for the single-run report        (default: SOLAR_STORM)
#   FLUX_MULT       flux multiplier applied to every run   (default: 1e4)
#   TOKENS          characters to generate per run         (default: 160)
#   SEED            fault RNG seed                          (default: 2)
#   COMPARE_ORBITS  comma-separated orbits for comparison  (default: LEO,POLAR,SAA,SOLAR_STORM)

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

ORBIT="${ORBIT:-SOLAR_STORM}"
FLUX_MULT="${FLUX_MULT:-1e4}"
TOKENS="${TOKENS:-160}"
SEED="${SEED:-2}"
COMPARE_ORBITS="${COMPARE_ORBITS:-LEO,POLAR,SAA,SOLAR_STORM}"

# Prefer the project venv, fall back to cosmicgpt on PATH, then the module.
if [ -x "$REPO_ROOT/.venv/bin/cosmicgpt" ]; then
  CG="$REPO_ROOT/.venv/bin/cosmicgpt"
elif command -v cosmicgpt >/dev/null 2>&1; then
  CG="cosmicgpt"
else
  CG="python -m cosmicgpt.cli"
fi

mkdir -p runs docs

echo "==> single-run report   (orbit=$ORBIT flux_mult=$FLUX_MULT tokens=$TOKENS seed=$SEED)"
$CG run --orbit "$ORBIT" --flux-mult "$FLUX_MULT" --tokens "$TOKENS" \
        --fault-seed "$SEED" --report runs/report.html

echo "==> comparison report   (orbits=$COMPARE_ORBITS)"
$CG compare --orbits "$COMPARE_ORBITS" --flux-mult "$FLUX_MULT" \
            --tokens "$TOKENS" --fault-seed 1 -o runs/comparison.html

echo "==> copying into docs/"
cp runs/report.html runs/comparison.html docs/

echo "done. published:"
echo "  docs/index.html       (landing page, unchanged)"
echo "  docs/report.html"
echo "  docs/comparison.html"
echo
echo "commit & push to update the GitHub Pages site:"
echo "  git add docs && git commit -m 'Update reports' && git push"
