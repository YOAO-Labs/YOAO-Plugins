#!/usr/bin/env bash
# Stage the same SDK pair from a published manifest or two committed worktrees.
set -euo pipefail
if [[ $# != 3 || -z $2 ]]; then
  echo 'Usage: prepare-inference-wheels.sh (--manifest PATH_OR_URL | YOAO_CHECKOUT PLUGIN_SDK_CHECKOUT) OUTPUT' >&2
  echo 'CI requires YOAO_INFERENCE_MANIFEST pointing to the published SDK pair.' >&2
  exit 2
fi
root=$(cd "$(dirname "$0")/.." && pwd)
lock="$root/.github/actions/stage-inference-wheels/manifest.json"
output=$3
if [[ $1 == --manifest ]]; then
  manifest=$2
else
  scratch=$(mktemp -d)
  trap 'rm -rf "$scratch"' EXIT
  revision() {
    python3 -c 'import json,sys; print(next(x["source_revision"] for x in json.load(open(sys.argv[1]))["files"] if x["name"] == sys.argv[2]))' "$lock" "$1"
  }
  uv run --no-project --python 3.11 --script "$2/scripts/build-inference-wheels.py" \
    --platform "$1" --platform-revision "$(revision yoao-sdk)" \
    --revision "$(revision yoao-plugin-sdk)" --output "$scratch/wheels"
  manifest="$scratch/wheels/manifest.json"
fi
sha=$(python3 -c 'import hashlib,sys; print(hashlib.sha256(open(sys.argv[1], "rb").read()).hexdigest())' "$lock")
python3 "$root/scripts/fetch-contracts.py" --manifest "$manifest" --sha256 "$sha" \
  --package yoao-sdk --package yoao-plugin-sdk --output "$output"
cp "$lock" "$output/manifest.json"
