#!/usr/bin/env bash
# Builds the image once, then executes the notebook in a container capped at 1.5 CPUs and 4 GB of memory.
set -euo pipefail
cd "$(dirname "$0")"
docker image inspect voicecode-nb >/dev/null 2>&1 || docker build -q -t voicecode-nb . >/dev/null
docker run --rm --name voicecode-nb-run --cpus 1.5 --memory 4g -e HOME=/tmp -v "$PWD":/work voicecode-nb bash -c '
  jupyter-nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=1800 voicecode_errorbars.ipynb 2>&1 | tail -25
  chown -R '"$(id -u):$(id -g)"' /work 2>/dev/null || true'
