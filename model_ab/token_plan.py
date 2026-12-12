"""Plan equal loss-bearing tokens and equal padded compute per optimizer update."""
import argparse
import json
from pathlib import Path

import numpy as np

from .bpb import shard_order
from .byte_batches import ByteStream


class TokenStream:
    def __init__(self, path, meta, order):
        self.paths = [path / "train" / f"{s}.bin" for s in order]
        self.ends = np.cumsum([meta["shards"][s]["tokens"] for s in order])
        self.width = np.load(path / "token_bytes.npy")
        self.bos = meta["bos_id"]

    def read(self, start, size):
        if start < 0 or size <= 0 or start + size > self.ends[-1]:
            raise ValueError("zakres tokenów poza korpusem")
        parts = []
        while size:
            shard = int(self.ends.searchsorted(start, side="right"))
            offset = start - (int(self.ends[shard - 1]) if shard else 0)
            take = min(size, int(self.ends[shard]) - start)
            parts.append(np.memmap(self.paths[shard], np.uint32, mode="r", offset=4 * offset, shape=(take,)))
            size -= take
            start += take
        return np.concatenate(parts).astype(np.int64)


def build_plan(reference, target, seed, steps, batch, ctx):
    ref, tgt = [json.loads((p / "meta.json").read_text()) for p in (reference, target)]
    order = shard_order(list(ref["shards"]), seed)
    if {s: v["bytes"] for s, v in ref["shards"].items()} != {s: v["bytes"] for s, v in tgt["shards"].items()}:
        raise ValueError("różne korpusy")
    bpe = ByteStream(reference, ref, order)
    stream = TokenStream(target, tgt, order)
    pos = 0
    rows = []
    for step in range(steps):
        ids = bpe.read(step * batch, batch)
        scored = int(np.count_nonzero(ids != ref["bos_id"]))
        positions = ((len(ids) + ctx - 1) // ctx) * ctx
        start = pos
        remaining = scored
        byte_count = 0
        while remaining:
            part = stream.read(pos, remaining)
            pos += len(part)
            remaining -= int(np.count_nonzero(part != stream.bos))
            byte_count += int(stream.width[part].sum())
        rows.append(dict(tokens=pos-start, targets=scored, positions=positions, bytes=byte_count))
    return dict(seed=seed, ctx=ctx, tokenizer_sha256=tgt["tokenizer_sha256"],
                reference_sha256=ref["tokenizer_sha256"], reference_bytes_per_step=batch, batches=rows)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("reference", type=Path)
    ap.add_argument("target", type=Path)
    ap.add_argument("output", type=Path)
    ap.add_argument("--steps", type=int, default=601)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--ctx", type=int, default=2048)
    ap.add_argument("--bytes-per-step", type=int, default=4_000_000)
    a = ap.parse_args()
    plan = build_plan(a.reference, a.target, a.seed, a.steps, a.bytes_per_step, a.ctx)
    tmp = a.output.with_suffix(".tmp")
    tmp.write_text(json.dumps(plan, indent=1) + "\n")
    tmp.replace(a.output)
