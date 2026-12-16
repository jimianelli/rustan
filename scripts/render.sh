#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p docs
export R_PROFILE_USER=/dev/null R_ENVIRON_USER=/dev/null
quarto render report/index.qmd --to html
cp report/index.html docs/index.html
touch docs/.nojekyll
