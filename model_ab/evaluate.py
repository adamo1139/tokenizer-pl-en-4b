"""Ewaluacja BPB na odlozonym tekscie per domena (okna przesuwne, wynik per dokument).

Wymaga torcha. Konwencja: kazdy dokument to [BOS] + tokeny, oceniamy KAZDY token dokumentu dokladnie raz
(BOS nie jest oceniany; pierwszy prawdziwy token jest przewidywany z samego BOS). Mianownik BPB to bajty
tekstu dokumentu (z `*.docs.json`), taki sam dla wszystkich tokenizerow.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import torch

from .bpb import DEFAULT_CTX_BYTES, bpb, nats_to_bits, weighted_bpb, window_plan, PROFIL_PUBLICZNE_ROWNE

DOMAIN_GROUP = {"pl": "pl", "en": "en", "code": "code", "math": "math"}  # agent poza srednia wazona


def dense_bf16_peak(device, dtype):
    # NVIDIA RTX Blackwell GPU Architecture, Table 4: dense BF16, FP32 accumulation.
    if dtype == torch.bfloat16 and device.startswith("cuda") and torch.cuda.get_device_name(device) == "NVIDIA GeForce RTX 5080":
        return 112.6
    return None


@torch.no_grad()
def evaluate(model, prepared: Path, ctx: int, device: str, autocast_dtype=None, stride_bytes: int | None = None,
             max_bytes_per_domain: int | None = None, batch_windows: int = 16, domains: list[str] | None = None,
             *, ctx_bytes: int = DEFAULT_CTX_BYTES):
    """Zwraca (per_domain, per_doc). `max_bytes_per_domain` obcina do pierwszych dokumentow (krzywa w trakcie treningu)."""
    table = prepared / "token_bytes.npy"
    if not table.exists():
        raise ValueError(f"{table}: uruchom ponownie model_ab.prepare_tokens dla tego tokenizera")
    byte_lengths = np.load(table)
    peak = dense_bf16_peak(device, autocast_dtype)
    model.eval()
    per_domain: dict[str, dict] = {}
    per_doc: list[dict] = []
    for dbin in sorted((prepared / "eval").glob("*.bin")):
        dom = dbin.stem
        if domains and dom not in domains:
            continue
        started = time.perf_counter()
        ids_all = np.fromfile(dbin, dtype=np.uint32)
        docs = json.loads((prepared / "eval" / f"{dom}.docs.json").read_text())
        offs = np.concatenate(([0], np.cumsum([d["n_ids"] for d in docs])))
        windows: list[tuple[int, np.ndarray, int, int]] = []  # (doc_idx, ids, offset_first_scored_in_targets)
        used_docs = []
        total_bytes = 0
        for di, d in enumerate(docs):
            if max_bytes_per_domain and total_bytes >= max_bytes_per_domain:
                break
            total_bytes += d["bytes"]
            used_docs.append(di)
            seq = ids_all[offs[di]:offs[di + 1]].astype(np.int64)
            ends = np.cumsum(byte_lengths[seq], dtype=np.int64)
            if ends[-1] != d["bytes"] or ends[0] != 0:
                raise ValueError(f"{dom}/{d['id']}: dlugosci tokenow nie odpowiadaja bajtom dokumentu")
            offsets = np.concatenate(([0], ends[:-1]))
            for start, end, first in window_plan(offsets, ctx, ctx_bytes, stride_bytes):
                windows.append((di, seq[start:end], first - (start + 1), 0))
        nats = np.zeros(len(docs))
        toks = np.zeros(len(docs), dtype=np.int64)
        windows.sort(key=lambda w: len(w[1]))
        for i in range(0, len(windows), batch_windows):
            part = windows[i:i + batch_windows]
            L = max(len(w[1]) for w in part)
            x = torch.zeros(len(part), L - 1, dtype=torch.long)
            y = torch.zeros(len(part), L - 1, dtype=torch.long)
            for j, (_, s, _, _) in enumerate(part):
                x[j, :len(s) - 1] = torch.from_numpy(s[:-1])
                y[j, :len(s) - 1] = torch.from_numpy(s[1:])
            x, y = x.to(device), y.to(device)
            if autocast_dtype is not None:
                with torch.autocast(device_type=device.split(":")[0], dtype=autocast_dtype):
                    nll = model.per_token_nll(x, y)
            else:
                nll = model.per_token_nll(x, y)
            nll = nll.float().cpu().numpy()
            for j, (di, s, skip, _) in enumerate(part):
                valid = nll[j, skip:len(s) - 1]
                nats[di] += float(valid.sum())
                toks[di] += valid.size
        dom_nats = dom_bytes = dom_toks = 0
        for di in used_docs:
            b = docs[di]["bytes"]
            per_doc.append({"domain": dom, "id": docs[di]["id"], "bytes": b, "tokens": int(toks[di]),
                            "bits": nats_to_bits(float(nats[di]))})
            dom_nats += float(nats[di]); dom_bytes += b; dom_toks += int(toks[di])
        per_domain[dom] = {"docs": len(used_docs), "bytes": dom_bytes, "tokens": dom_toks,
                           "bits": nats_to_bits(dom_nats), "bpb": bpb(dom_nats, dom_bytes)}
        elapsed = time.perf_counter() - started  # per_token_nll has been copied to CPU
        per_domain[dom]["eval_seconds"] = elapsed
        if peak is not None:
            lengths = [len(w[1]) - 1 for w in windows]
            _, params = model.n_params()
            flops = 2 * params * sum(lengths) + 4 * model.cfg.n_layers * model.cfg.d_model * sum(n*n for n in lengths)
            per_domain[dom].update(forward_flops=flops, peak_bf16_tflops=peak)
    model.train()
    return per_domain, per_doc


def summarize(per_domain: dict[str, dict]) -> dict:
    out = {"per_domain_bpb": {d: v["bpb"] for d, v in per_domain.items()}}
    g = {d: v["bpb"] for d, v in per_domain.items() if d in DOMAIN_GROUP}
    if set(PROFIL_PUBLICZNE_ROWNE) <= set(g):
        out["weighted_bpb_publiczne_rowne"] = weighted_bpb(g, PROFIL_PUBLICZNE_ROWNE)
    if per_domain and all("eval_seconds" in v for v in per_domain.values()):
        seconds = sum(v["eval_seconds"] for v in per_domain.values())
        out["eval_seconds"] = seconds
        out["scored_tok_s"] = sum(v["tokens"] for v in per_domain.values()) / seconds
        if all("forward_flops" in v for v in per_domain.values()):
            out["mfu_pct"] = 100 * sum(v["forward_flops"] / (v["peak_bf16_tflops"] * 1e12) for v in per_domain.values()) / seconds
    return out
