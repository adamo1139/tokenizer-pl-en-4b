"""Read exact source-byte ranges from prepared ByteLevel shards."""
import json
from pathlib import Path

import numpy as np


class ByteStream:
    """Lazy byte-offset index for one shard at a time, in seeded training order."""

    def __init__(self, prepared: Path, meta: dict, order: list[str]):
        self.paths = [prepared / "train" / f"{s}.bin" for s in order]
        self.ends = np.cumsum([meta["shards"][s]["bytes"] for s in order])
        self.width = np.load(prepared / "token_bytes.npy")
        self.vocab = json.loads((prepared / "byte_vocab.json").read_text())
        self.bos = meta["bos_id"]
        self.loaded = None

    def _load(self, shard):
        if self.loaded != shard:
            self.ids = np.memmap(self.paths[shard], np.uint32, mode="r")
            self.offsets = np.empty(len(self.ids) + 1, dtype=np.int64)
            self.offsets[0] = 0
            np.cumsum(self.width[self.ids], out=self.offsets[1:])
            if self.offsets[-1] != self.ends[shard] - (self.ends[shard - 1] if shard else 0):
                raise ValueError(f"bajty shardu niezgodne z manifestem: {self.paths[shard]}")
            self.loaded = shard

    def _fragment(self, idx, lo, hi):
        # A byte-budget boundary can bisect a BPE token, even inside UTF-8.
        symbols = self.vocab["tokens"][self.ids[idx]][lo:hi]
        return [self.vocab["single"][ch] for ch in symbols]

    def read(self, pos: int, size: int):
        """Return target IDs for [pos, pos+size), preserving interior document BOS."""
        if size <= 0 or pos < 0 or pos + size > self.ends[-1]:
            raise ValueError("zakres bajtow poza strumieniem")
        chunks = []
        while size:
            shard = int(self.ends.searchsorted(pos, side="right"))
            self._load(shard)
            lo = pos - (int(self.ends[shard - 1]) if shard else 0)
            take = min(size, int(self.ends[shard]) - pos)
            hi = lo + take
            first = int(self.offsets.searchsorted(lo, side="right")) - 1
            last = int(self.offsets.searchsorted(hi, side="left"))
            if lo == 0 and chunks:
                chunks.append([self.bos])
            if lo > self.offsets[first]:
                chunks.append(self._fragment(first, lo - self.offsets[first], hi - self.offsets[first]))
                first += 1
            full_end = last if self.offsets[last] == hi else last - 1
            chunks.append(self.ids[first:full_end])
            if full_end >= first and full_end < last:
                chunks.append(self._fragment(full_end, 0, hi - self.offsets[full_end]))
            pos += take
            size -= take
        return np.concatenate(chunks).astype(np.int64)
