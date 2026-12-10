#!/usr/bin/env bash
# FLUX.1-dev main experiment of the paper: 1024x1024, 20 steps, guidance 3.5,
# ReMatch with r = 0.4, M = 2, k = 4. Every setting can be overridden by an environment
# variable; extra flags are forwarded to scripts/benchmark_flux.py.
#
#   NUM_SAMPLES=20 bash scripts/run_flux_main.sh                       # quick smoke test
#   bash scripts/run_flux_main.sh --fid-reference coco/val2017         # with FID
#   OUTPUT_DIR=outputs/flux_baseline bash scripts/run_flux_main.sh --disable-rematch
set -euo pipefail

cd "$(dirname "$0")/.."
# Models and the `hf auth login` token come from the Hugging Face cache; set HF_HOME to relocate it.
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"

python scripts/benchmark_flux.py \
  --model "${MODEL_NAME:-black-forest-labs/FLUX.1-dev}" \
  --caption-json "${CAPTION_JSON:-coco/annotations/captions_val2017.json}" \
  --output-dir "${OUTPUT_DIR:-outputs/flux_rematch}" \
  --num-samples "${NUM_SAMPLES:-5000}" \
  --steps "${STEPS:-20}" \
  --guidance-scale "${GUIDANCE_SCALE:-3.5}" \
  --ratio "${RATIO:-0.4}" \
  --passes "${PASSES:-2}" \
  --interval "${INTERVAL:-4}" \
  --seed "${SEED:-42}" \
  --save-images \
  "$@"
