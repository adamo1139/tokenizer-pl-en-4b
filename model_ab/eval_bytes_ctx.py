"""BPB zapisanego modelu na oknach bajtow UTF-8. Wynik: <run>/eval_bytes_ctx.json."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from .bpb import DEFAULT_CTX_BYTES
from .evaluate import evaluate, summarize
from .model import LM, Config
from .train import pick_device


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--run", required=True, help="katalog przebiegu (final.pt)")
    ap.add_argument("--prepared", required=True)
    ap.add_argument("--ctx-bytes", type=int, default=DEFAULT_CTX_BYTES)
    ap.add_argument("--device", default="auto")
    a = ap.parse_args()
    run = Path(a.run)
    device = pick_device(a.device)
    st = torch.load(run / "final.pt", map_location=device)
    cfg = Config(**st["config"])
    model = LM(cfg).to(device)
    model.load_state_dict(st["model"])
    amp = torch.bfloat16 if device == "cuda" else None
    pd, _ = evaluate(model, Path(a.prepared), cfg.ctx, device, amp, ctx_bytes=a.ctx_bytes)
    out = {"eval_ctx_bytes": a.ctx_bytes, "eval_stride_bytes": max(1, a.ctx_bytes // 2), **summarize(pd)}
    (run / "eval_bytes_ctx.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out))


if __name__ == "__main__":
    main()
