#!/bin/sh
set -eu
if [ "$#" -ne 4 ]; then
    echo "Usage: sh score.sh ORGANIZER_REPO REFERENCE_CSV RUN_DIR PYTHON_3_10_OR_NEWER" >&2
    exit 2
fi
for mode in independent joint; do
    PYTHONPATH="$1" "$4" -m evaluation_functions --gold "$2" \
        --predictions "$3/$mode.csv" --output-dir "$3/${mode}_scores"
done
