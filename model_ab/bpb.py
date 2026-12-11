"""Czysta matematyka testu E-005 (bez torcha): bity na bajt, okna ewaluacji, plan shardow,
harmonogram LR, bootstrap. Testowane w tests/test_model_ab.py bez GPU.

Definicja: BPB = suma po tokenach z (-log2 p) / liczba BAJTOW tekstu zrodlowego
(len(text.encode("utf-8")) po NFC, liczone z tekstu, nie z tokenow).
"""

from __future__ import annotations

from bisect import bisect_left, bisect_right
import math
import random
from collections.abc import Sequence

LN2 = math.log(2.0)


def nats_to_bits(nats: float) -> float:
    return nats / LN2


def bpb(total_nats: float, n_bytes: int) -> float:
    """Bity na bajt z sumy -ln p (w natach) po wszystkich ocenionych tokenach."""
    if n_bytes <= 0:
        raise ValueError("n_bytes musi byc > 0")
    return nats_to_bits(total_nats) / n_bytes


def uniform_bpb(vocab_size: int, n_scored_tokens: int, n_bytes: int) -> float:
    """BPB modelu o rownych prawdopodobienstwach: tokeny * log2(V) / bajty (test poprawnosci)."""
    return n_scored_tokens * math.log2(vocab_size) / n_bytes


DEFAULT_CTX_BYTES = 1024


def window_plan(offsets: Sequence[int], ctx: int, ctx_bytes: int, stride_bytes: int | None = None):
    """offsets[i] is the byte position before ID i, including a zero-width BOS.
    Yield (start, end, first_target). Inputs are IDs [start, end-1).
    The final target is outside the input byte budget.
    """
    stride = max(1, ctx_bytes // 2) if stride_bytes is None else stride_bytes
    if ctx < 1 or not 1 <= stride <= ctx_bytes:
        raise ValueError("ctx musi byc dodatni, stride_bytes w [1, ctx_bytes]")
    start, first = 0, 1
    while first < len(offsets):
        # The last target's offset is the end of its full input context.
        stop = min(start + ctx + 1, len(offsets))
        end = bisect_right(offsets, int(offsets[start]) + ctx_bytes, first, stop)
        if end == first:
            raise ValueError("pojedynczy token kontekstu przekracza ctx_bytes")
        yield start, end, first
        if end == len(offsets):
            break
        # Advance in bytes, rounding up to a token boundary. When RoPE is
        # the limiting factor retain half its capacity for overlapping input.
        next_start = bisect_left(offsets, int(offsets[start]) + stride, start + 1, end)
        if end == start + ctx + 1:
            next_start = min(next_start, start + max(1, ctx // 2))
        # Make room for the first unscored target even across a long BPE token.
        required = bisect_left(offsets, int(offsets[end]) - ctx_bytes, start + 1, end)
        start = min(end - 1, max(next_start, required))
        first = end


def lr_at(progress: float, peak: float, warmup_frac: float = 0.02, final_frac: float = 0.1) -> float:
    """Harmonogram LR liczony od POSTEPU budzetu bajtow (0..1), nie od numeru kroku.

    Liniowa rozgrzewka przez `warmup_frac` postepu, potem cosinus do `final_frac * peak`.
    Ten sam kształt dla wszystkich tokenizerow, mimo ze maja rozna liczbe krokow.
    """
    progress = min(max(progress, 0.0), 1.0)
    if progress < warmup_frac:
        return peak * (progress + 1e-9) / warmup_frac
    t = (progress - warmup_frac) / max(1e-12, 1.0 - warmup_frac)
    return peak * (final_frac + (1.0 - final_frac) * 0.5 * (1.0 + math.cos(math.pi * t)))


def shard_order(shard_ids: Sequence[str], seed: int) -> list[str]:
    """Kolejnosc shardow zalezy WYLACZNIE od ziarna (nie od tokenizera): ten sam tekst w tej samej kolejnosci."""
    ids = sorted(shard_ids)
    random.Random(f"e005-shards-{seed}").shuffle(ids)
    return ids


def consumed_bytes(order: Sequence[str], shard_bytes: dict[str, int]) -> int:
    return sum(shard_bytes[s] for s in order)


def weighted_bpb(per_domain: dict[str, float], weights: dict[str, float]) -> float:
    """Srednia arytmetyczna BPB z wagami (BPB to koszt na bajt, wiec srednia wazona = koszt mieszanki)."""
    tot = sum(weights.values())
    if tot <= 0:
        raise ValueError("suma wag = 0")
    missing = [d for d, w in weights.items() if w > 0 and d not in per_domain]
    if missing:
        raise ValueError(f"brak domen w wynikach: {missing}")
    return sum(per_domain[d] * w for d, w in weights.items() if w > 0) / tot


# Profil `publiczne-rowne`: po 25% na grupe pl/en/kod/math; agent osobno (nie wchodzi do sredniej).
PROFIL_PUBLICZNE_ROWNE = {"pl": 25.0, "en": 25.0, "code": 25.0, "math": 25.0}


def bootstrap_diff(
    a_docs: Sequence[tuple[float, int]],
    b_docs: Sequence[tuple[float, int]],
    n_boot: int = 2000,
    seed: int = 20261207,
) -> tuple[float, float, float]:
    """Sparowany bootstrap po dokumentach: roznica BPB(a) - BPB(b) z przedzialem 95%.

    a_docs i b_docs to listy (bity, bajty) tych SAMYCH dokumentow w tej samej kolejnosci.
    Zwraca (roznica punktowa, dolna 2,5%, gorna 97,5%). Ujemna roznica = a lepszy (mniej bitow).
    """
    if len(a_docs) != len(b_docs) or not a_docs:
        raise ValueError("listy musza byc rowne i niepuste")
    n = len(a_docs)
    rng = random.Random(seed)
    ab = sum(x[1] for x in a_docs)
    point = sum(x[0] for x in a_docs) / ab - sum(x[0] for x in b_docs) / ab
    diffs = []
    for _ in range(n_boot):
        idx = [rng.randrange(n) for _ in range(n)]
        by = sum(a_docs[i][1] for i in idx)
        diffs.append(sum(a_docs[i][0] for i in idx) / by - sum(b_docs[i][0] for i in idx) / by)
    diffs.sort()
    return point, diffs[int(0.025 * n_boot)], diffs[int(0.975 * n_boot) - 1]
