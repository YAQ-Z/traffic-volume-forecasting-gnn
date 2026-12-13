#!/bin/sh
set -eu
cd "$(dirname "$0")"

python_bin=${PYTHON:-python}
export S04_RUN=${S04_RUN:-"$PWD/runs/full"}
device=${DEVICE:-cpu}

case "${1:-}" in
    prepare)
        mkdir -p "$S04_RUN/cache"
        clang++ -std=c++17 -O3 -dynamiclib src/full_features.cpp -o "$S04_RUN/cache/encode.dylib"
        "$python_bin" src/full_prepare.py
        "$python_bin" src/full_features.py
        "$python_bin" src/full_graph.py
        ;;
    train)
        "$python_bin" src/full_train.py --device "$device"
        "$python_bin" src/full_train.py --device "$device" --local-only
        "$python_bin" src/full_ridge.py
        "$python_bin" src/full_baseline_ar.py filters
        "$python_bin" src/full_baseline_ar.py arx
        "$python_bin" src/full_baseline_lstm.py --device "$device"
        "$python_bin" src/full_baseline_tree.py
        ;;
    evaluate)
        "$python_bin" src/full_score.py
        for action in risk score publish; do
            "$python_bin" src/full_baseline_export.py "$action"
        done
        ;;
    export)
        "$python_bin" src/full_baseline_export.py export
        "$python_bin" src/full_baseline_export.py verify
        ;;
    *)
        echo "Usage: sh run.sh {prepare|train|evaluate|export}" >&2
        exit 2
        ;;
esac
