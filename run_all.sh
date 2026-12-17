#!/usr/bin/env bash
# Run the experiments of the paper in the order they depend on each other.
#
#   bash run_all.sh --smoke     synthetic tests of all scripts (no data, no GPU)
#   bash run_all.sh             every experiment, about 10 hours on our GPU
#   bash run_all.sh 24          start at experiment 24 (6 14 22 23 ... 30)
#
# Every experiment keeps what it has finished, so an interrupted run can be
# started again with the same command. Console output also goes to logs/.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
PYTHON=${PYTHON:-python}
mkdir -p logs

run() {   # run LOG_NAME COMMAND...
    local name=$1; shift
    echo; echo "### $(date '+%Y-%m-%d %H:%M:%S')  $*"
    "$@" 2>&1 | tee "logs/$name.log"
}

if [[ ${1:-} == --smoke ]]; then
    run smoke_experiment22 "$PYTHON" experiments/experiment22.py --smoke-test
    run smoke_experiment23 "$PYTHON" experiments/experiment23.py --smoke-test
    fixture=$(sed -n 's/^Smoke test passed. Fixture kept at //p' logs/smoke_experiment23.log)
    for n in 24 25 26 27 28 29; do
        if [[ $n == 29 && ! -d external/GenBloom/dinov2 ]]; then
            echo; echo "### experiment29 skipped: it needs the GenBloom code"
            echo "    (python tools/download_data.py genbloom-code)"
            continue
        fi
        run "smoke_experiment$n" "$PYTHON" "experiments/experiment$n.py" \
            --smoke-test --smoke-fixture "$fixture"
    done
    run smoke_experiment30 "$PYTHON" experiments/experiment30.py --smoke-test
    echo; echo "All smoke tests passed. Synthetic files: $fixture"
    exit 0
fi

# Use the model revisions that tools/download_data.py put into the cache.
export HF_HUB_OFFLINE=1
first=${1:-6}
[[ $first =~ ^[0-9]+$ ]] || { echo "usage: bash run_all.sh [--smoke | NUMBER]"; exit 2; }
from() { (( $1 >= first )); }

if from 6; then
    run experiment6 "$PYTHON" experiments/experiment6.py --mode extract \
        --encoders facebook/dinov2-base
fi
if from 14; then
    run experiment14_train "$PYTHON" experiments/experiment14.py --mode train
    run experiment14_extract "$PYTHON" experiments/experiment14.py --mode extract
fi
for n in 22 23 24 25 26 27 28 29; do
    if from "$n"; then run "experiment$n" "$PYTHON" "experiments/experiment$n.py"; fi
done
if from 30; then
    # The paper's run needed --ignore-parity here, see docs/REPRODUCIBILITY.md.
    run experiment30_aggregation "$PYTHON" experiments/experiment30.py \
        --part aggregation --ignore-parity
    run experiment30_parity "$PYTHON" experiments/e30_parity_detail.py
    run experiment30_encoder "$PYTHON" experiments/experiment30.py --part encoder
fi
echo; echo "Finished. Compare with the paper: python tools/compare_results.py"
