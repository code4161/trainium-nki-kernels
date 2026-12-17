#!/bin/sh
# Build the simulator image and run the test suite inside it (no network, read-only).
set -e
cd "$(dirname "$0")/.."
docker build -q --platform linux/amd64 -t nki-kernels-sim . >/dev/null
docker run --rm --platform linux/amd64 --network none --read-only --tmpfs /tmp --cap-drop ALL \
  -e PYTHONDONTWRITEBYTECODE=1 -e PYTHONWARNINGS=ignore \
  -v "$PWD:/work:ro" -w /work nki-kernels-sim \
  python -m pytest -q -p no:cacheprovider tests "$@"
