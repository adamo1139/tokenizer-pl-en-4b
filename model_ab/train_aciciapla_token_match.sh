#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
root=/media/adamo/usemka/maked/tokenizer_research/aciciapla-10gb
plan="$root/superbpe-token-plan-601.json"
name=dinkelwaffeln-1-64-superbpe-tokenmatch
if [[ -x artifacts/aciciapla/wandb-venv/bin/python ]]; then
  export PATH="$PWD/artifacts/aciciapla/wandb-venv/bin:$PATH"
fi
export PYTHONUNBUFFERED=1
if [[ ! -f "$plan" ]]; then
  python -m model_ab.token_plan "$root/prepared/64k-ns" "$root/prepared/64k" "$plan"
fi
echo "f00cf77bb8ccfd77cf66cd307780be3cd3b1e9b860bbad44ce0f8c01e4cc4a5e  $plan" | sha256sum --check
python -m model_ab.train --prepared "$root/prepared/64k" --token-plan "$plan" \
  --max-steps 601 --bytes-per-step 4000000 --name "$name" --wandb-name "$name" --seed 1 \
  --out "$root/runs-30m-body-muon-4mb/$name/s1" --d-model 512 --n-layers 8 --n-heads 8 \
  --d-ff 1760 --ctx 2048 --optimizer muon --device cuda --micro-bs 3 --lr 0.001 \
  --ckpt-every 100 --log-every 10 --eval-ctx-bytes 1024 --eval-stride-bytes 512 \
  --wandb-project "${WANDB_PROJECT:-aciciapla-30m-body}" --keep-weights --keep-optimizer
