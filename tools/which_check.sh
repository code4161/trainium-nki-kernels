#!/bin/sh
# For each planted bug in tests/mutants, print the first checker case or probe that rejects it.
set -e
cd "$(dirname "$0")/.."
docker run --rm --platform linux/amd64 --network none --read-only --tmpfs /tmp --cap-drop ALL \
  -e PYTHONWARNINGS=ignore -v "$PWD:/work:ro" nki-kernels-sim python /work/tools/which_check_inner.py
