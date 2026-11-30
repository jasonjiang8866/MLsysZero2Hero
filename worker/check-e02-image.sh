#!/usr/bin/env bash
set -euo pipefail
digest=${1:?supply the linux/amd64 image digest}
[[ "$digest" =~ ^sha256:[a-f0-9]{64}$ ]]
docker run --rm --platform linux/amd64 --network none \
  -v "$PWD/src:/course:ro" -e PYTHONPATH=/course -e PYTHONDONTWRITEBYTECODE=1 \
  --entrypoint python "pytorch/pytorch@$digest" -m mlsys_lab.e02_toolchain
