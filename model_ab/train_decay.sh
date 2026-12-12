#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

root=/media/adamo/usemka/maked/tokenizer_research/aciciapla-10gb
parents="$root/runs-30m-body-muon-4mb"
outputs="$root/runs-decay-30-30-140"
plan="$root/superbpe-token-plan-801.json"
export PYTHONUNBUFFERED=1
if [[ -x artifacts/aciciapla/wandb-venv/bin/python ]]; then
  export PATH="$PWD/artifacts/aciciapla/wandb-venv/bin:$PATH"
fi

if [[ ! -f "$plan" ]]; then
  python -m model_ab.token_plan "$root/prepared/64k-ns" "$root/prepared/64k" "$plan" \
    --steps 801 --seed 1 --ctx 2048 --bytes-per-step 4000000
fi

run_decay() {
  local name=$1 variant=$2
  shift 2
  python -m model_ab.train --decay-from "$parents/$name/s1" --prepared "$root/prepared/$variant" \
    --out "$outputs/$name/s1" --name "$name-decay" --wandb-name "$name-decay" \
    --wandb-project "${WANDB_PROJECT:-aciciapla-30m-body}" \
    --seed 1 --max-steps 200 --bytes-per-step 4000000 \
    --d-model 512 --n-layers 8 --n-heads 8 --d-ff 1760 --ctx 2048 \
    --device cuda --optimizer muon --lr 0.001 --micro-bs 3 \
    --ckpt-every 100 --log-every 10 --eval-ctx-bytes 1024 --eval-stride-bytes 512 \
    --keep-weights --keep-optimizer "$@"
}

run_decay dinkelwaffeln-1-64k-bpe 64k-ns
run_decay dinkelwaffeln-1-64-superbpe 64k
run_decay dinkelwaffeln-1-64-superbpe-tokenmatch 64k --token-plan "$plan"
