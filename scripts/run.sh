#!/usr/bin/env bash
# Run from any directory. Set CMDSTAN to an installed CmdStan distribution.
set -euo pipefail
cd "$(dirname "$0")/.."
: "${CMDSTAN:?Set CMDSTAN to your CmdStan directory}"
export CMDSTAN
test -x "$CMDSTAN/bin/stanc"
mkdir -p build results
flags=(--locked --release)
if [[ -n "${FISHERIES_NUTS:-}" ]]; then
  flags+=(--features external-kernel)
fi
cargo test "${flags[@]}"
cargo build "${flags[@]}"
for model in car neighbor; do
  Rscript --vanilla "scripts/$model.R"
  cp "stan/$model.stan" "build/$model.stan"
  make -C "$CMDSTAN" "$PWD/build/$model" 2>&1 | tee "build/$model-compile.log"
  test -x "build/$model"
done
Rscript --vanilla scripts/check.R
python3 scripts/sample.py
Rscript --vanilla scripts/summarize.R
bash scripts/render.sh
