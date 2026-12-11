#!/usr/bin/env bash
# Dwa treningi na tym samym prefiksie bajtowym korpusu 10 GB.
set -euo pipefail
cd "$(dirname "$0")/.."
root=/media/adamo/usemka/maked/tokenizer_research/aciciapla-10gb
export RAYON_NUM_THREADS="${RAYON_NUM_THREADS:-$(nproc)}"
export PYTHONUNBUFFERED=1
variants=(64k-ns 64k)
declare -A model_names=([64k-ns]=dinkelwaffeln-1-64k-bpe [64k]=dinkelwaffeln-1-64-superbpe)
if [[ -x artifacts/aciciapla/wandb-venv/bin/python ]]; then
  export PATH="$PWD/artifacts/aciciapla/wandb-venv/bin:$PATH"
fi

(
  cd "$root/tokenizers"
  sha256sum --check <<'HASHES'
3b5d7e5df05af8d9552a8fc1c7df9bbc8e5b1e2e45e5061b1ef058b624db1cba  64k-ns.json
2954d10e98de12b6ec3fc3de2e47448a5ca28229a5063c8bdc3f6e70a16b14bd  64k.json
HASHES
)
python -c 'import torch, wandb; print("GPU:", torch.cuda.get_device_name(0))'
for variant in "${variants[@]}"; do
  prepared="$root/prepared/$variant"
  if [[ ! -f "$prepared/meta.json" ]]; then
    python -m model_ab.prepare_tokens --tokenizer "$root/tokenizers/$variant.json" \
      --corpus "$root/corpus" --out "$prepared"
  else
    echo "$variant: używam wcześniej przygotowanych danych z $prepared"
  fi
done

python - "$root" "${variants[@]}" <<'PYTHON'
import hashlib
import json
import sys
from pathlib import Path

root = Path(sys.argv[1])
manifest = json.loads((root / "corpus/manifest.json").read_text())
train = {s["id"]: s["bytes"] for s in manifest["shards"]}
ev = {d: s["bytes"] for d, s in manifest["eval"].items()}
for variant in sys.argv[2:]:
    meta = json.loads((root / "prepared" / variant / "meta.json").read_text())
    digest = hashlib.sha256((root / "tokenizers" / f"{variant}.json").read_bytes()).hexdigest()
    if meta["tokenizer_sha256"] != digest or meta["vocab"] != 65536:
        raise SystemExit(f"{variant}: dane przygotowane dla innego tokenizera")
    if {s: v["bytes"] for s, v in meta["shards"].items()} != train:
        raise SystemExit(f"{variant}: bajty treningu niezgodne z manifestem")
    if {d: v["bytes"] for d, v in meta["eval"].items()} != ev:
        raise SystemExit(f"{variant}: bajty evalu niezgodne z manifestem")
PYTHON

for variant in "${variants[@]}"; do
  name="${model_names[$variant]}"
  python -m model_ab.train --prepared "$root/prepared/$variant" \
    --name "$name" --wandb-name "$name" --seed 1 --out "$root/runs-100m-muon-4mb/$name/s1" \
    --d-model 640 --n-layers 13 --n-heads 10 --d-ff 1472 --ctx 2048 \
    --optimizer muon --device cuda --micro-bs 3 --bytes-per-step 4000000 --max-steps 2001 --log-every 10 --lr 0.001 \
    --wandb-project "${WANDB_PROJECT:-aciciapla-100m}" --eval-ctx-bytes 1024 --eval-stride-bytes 512 --keep-weights
done
