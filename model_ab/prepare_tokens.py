"""Tokenizacja korpusu E-005 jednym tokenizerem do plikow .bin (uint32) z liczba bajtow na shard.

Konwencja (identyczna dla wszystkich tokenizerow): kazdy dokument = [BOS] + tokeny dokumentu,
bez tokenow specjalnych dodawanych przez post-processor (`add_special_tokens=False`), bez normalizacji
w tokenizerze (korpus jest juz po NFC). Bajty = len(text.encode("utf-8")) z TEKSTU dokumentu.

Kontrole (blad przerywa przygotowanie):
- decode(encode(x)) == x (co `--verify-every`-ty dokument treningowy, WSZYSTKIE dokumenty evalu);
- zaden dokument nie koduje sie do tokenu dodanego (specjalnego) poza naszym BOS;
- wszystkie id < rozmiar slownika.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer, decoders


def load_tokenizer(path: str) -> tuple[Tokenizer, int, set[int], int]:
    tk = Tokenizer.from_file(path)
    bos = tk.token_to_id("<|bos|>")
    if bos is None:
        raise SystemExit("tokenizer nie ma <|bos|>")
    added = set(tk.get_added_tokens_decoder().keys())
    return tk, bos, added, tk.get_vocab_size(with_added_tokens=True)


def token_byte_lengths(tk: Tokenizer, bos: int) -> np.ndarray:
    """ByteLevel represents each source byte by one vocabulary character,
    including individual bytes of UTF-8 characters split between tokens.
    """
    if not isinstance(tk.decoder, decoders.ByteLevel):
        raise ValueError("eval E-005 wymaga tokenizera z dekoderem ByteLevel")
    lengths = np.zeros(tk.get_vocab_size(), dtype=np.uint32)
    for token, idx in tk.get_vocab().items():
        lengths[idx] = len(token)
    lengths[bos] = 0
    return lengths


def encode_docs(tk: Tokenizer, bos: int, added: set[int], vocab: int, texts: list[str], verify_every: int,
                where: str) -> tuple[np.ndarray, list[int]]:
    """Zwraca (splaszczone id uint32, dlugosci [BOS]+tokeny na dokument)."""
    encs = tk.encode_batch(texts, add_special_tokens=False)
    chunks, lens = [], []
    added_arr = np.fromiter(added, dtype=np.int64) if added else np.zeros(0, dtype=np.int64)
    for i, (t, e) in enumerate(zip(texts, encs)):
        ids = np.asarray(e.ids, dtype=np.int64)
        if ids.size and (ids.max() >= vocab):
            raise SystemExit(f"{where}: id poza slownikiem")
        if added_arr.size and np.isin(ids, added_arr).any():
            raise SystemExit(f"{where}: dokument {i} koduje sie do tokenu dodanego/specjalnego (wstrzykniecie)")
        if verify_every and i % verify_every == 0 and tk.decode(e.ids, skip_special_tokens=False) != t:
            raise SystemExit(f"{where}: decode(encode(x)) != x dla dokumentu {i}")
        chunks.append(np.concatenate(([bos], ids)).astype(np.uint32))
        lens.append(int(ids.size) + 1)
    return (np.concatenate(chunks) if chunks else np.zeros(0, dtype=np.uint32)), lens


def write_json(path: Path, value) -> None:
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(value))
    tmp.replace(path)


def cached_info(marker: Path, binary: Path):
    try:
        info = json.loads(marker.read_text())
        if binary.stat().st_size == info["tokens"] * np.dtype(np.uint32).itemsize:
            return info
    except (FileNotFoundError, ValueError, KeyError, TypeError):
        pass
    return None


def prepare(tokenizer_path: str, corpus: Path, out: Path, verify_every: int = 50) -> dict:
    tk, bos, added, vocab = load_tokenizer(tokenizer_path)
    (out / "train").mkdir(parents=True, exist_ok=True)
    (out / "eval").mkdir(parents=True, exist_ok=True)
    np.save(out / "token_bytes.npy", token_byte_lengths(tk, bos))
    vocab_map = tk.get_vocab()
    tokens = sorted(vocab_map, key=vocab_map.get)
    singles = {s: idx for s, idx in vocab_map.items() if len(s) == 1}
    (out / "byte_vocab.json").write_text(json.dumps({"tokens": tokens, "single": singles}))
    t0 = time.time()
    meta = {
        "tokenizer": tokenizer_path,
        "tokenizer_sha256": hashlib.sha256(Path(tokenizer_path).read_bytes()).hexdigest(),
        "vocab": vocab, "bos_id": bos, "shards": {}, "eval": {},
    }
    shards = sorted((corpus / "train").glob("shard-*.jsonl"))
    print(f"{out.name}: przygotowanie {len(shards)} shardów treningowych", flush=True)
    for sp in shards:
        info = cached_info(out / "train" / f"{sp.stem}.json", out / "train" / f"{sp.stem}.bin")
        if info is not None:
            meta["shards"][sp.stem] = info
    print(f"{out.name}: używam {len(meta['shards'])}/{len(shards)} zapisanych shardów", flush=True)
    for index, sp in enumerate(shards, start=1):
        done = out / "train" / f"{sp.stem}.json"
        if sp.stem in meta["shards"]:
            continue
        rows = [json.loads(x) for x in sp.read_text(encoding="utf-8").split("\n") if x.strip()]
        texts = [r["text"] for r in rows]
        flat, lens = encode_docs(tk, bos, added, vocab, texts, verify_every, sp.name)
        flat.tofile(out / "train" / f"{sp.stem}.bin")
        info = {"bytes": sum(len(t.encode("utf-8")) for t in texts), "docs": len(texts), "tokens": int(flat.size)}
        write_json(done, info)
        meta["shards"][sp.stem] = info
        if index == 1 or index % 25 == 0 or index == len(shards):
            print(f"{out.name}: gotowe {index}/{len(shards)} shardów", flush=True)
    print(f"{out.name}: przygotowanie evalu", flush=True)
    for ep in sorted((corpus / "eval").glob("*.jsonl")):
        marker = out / "eval" / f"{ep.stem}.info.json"
        docs_path = out / "eval" / f"{ep.stem}.docs.json"
        cached = cached_info(marker, out / "eval" / f"{ep.stem}.bin")
        if cached is not None and docs_path.is_file():
            meta["eval"][ep.stem] = cached
            continue
        rows = [json.loads(x) for x in ep.read_text(encoding="utf-8").split("\n") if x.strip()]
        texts = [r["text"] for r in rows]
        flat, lens = encode_docs(tk, bos, added, vocab, texts, 1, ep.name)
        flat.tofile(out / "eval" / f"{ep.stem}.bin")
        docs = [{"id": r["id"], "bytes": len(r["text"].encode("utf-8")), "n_ids": n} for r, n in zip(rows, lens)]
        write_json(docs_path, docs)
        meta["eval"][ep.stem] = {"docs": len(docs), "bytes": sum(d["bytes"] for d in docs), "tokens": int(flat.size)}
        write_json(marker, meta["eval"][ep.stem])
    meta["seconds"] = round(time.time() - t0, 1)
    meta["train_bytes"] = sum(s["bytes"] for s in meta["shards"].values())
    meta["train_tokens"] = sum(s["tokens"] for s in meta["shards"].values())
    write_json(out / "meta.json", meta)
    return meta


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--corpus", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--verify-every", type=int, default=50, help="0 = bez weryfikacji, 1 = kazdy dokument")
    a = ap.parse_args()
    m = prepare(a.tokenizer, Path(a.corpus), Path(a.out), a.verify_every)
    print(f"{a.out}: {m['train_bytes']:,} B tekstu, {m['train_tokens']:,} tokenow, "
          f"{m['train_bytes'] / max(1, m['train_tokens']):.3f} B/tok, {m['seconds']} s")


if __name__ == "__main__":
    main()
