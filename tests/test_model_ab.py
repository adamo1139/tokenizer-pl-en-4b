"""Testy E-005 (model_ab): matematyka BPB, budzet bajtow, rozlacznosc. Czesc z torchem jest opcjonalna."""

from __future__ import annotations

import json
import math
import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:  # model_ab/ nie jest w pakiecie src/, wiec dodajemy korzen repo tylko tutaj
    sys.path.insert(0, str(ROOT))

from model_ab import bpb as B  # noqa: E402
from model_ab import budget as BU  # noqa: E402
from model_ab import disjoint as DJ  # noqa: E402


def test_bpb_definition():
    # 8 bajtow, 4 tokeny po 1 bicie kazdy (ln 2 nata) -> 4 bity / 8 bajtow = 0,5
    assert B.bpb(4 * math.log(2), 8) == pytest.approx(0.5)
    with pytest.raises(ValueError):
        B.bpb(1.0, 0)


def test_uniform_bpb_formula():
    assert B.uniform_bpb(65536, 1000, 4000) == pytest.approx(1000 * 16 / 4000)


def test_window_plan_scores_every_target_once():
    from itertools import accumulate

    for widths in ([0], [0, 3], [0, 1, 4, 2, 1, 3, 2], [0] + [1, 2, 4, 3] * 50):
        offsets = list(accumulate(widths, initial=0))[:-1]
        for ctx, budget, stride in ((8, 4, 2), (3, 8, 8), (2, 16, 1), (64, 10, 5)):
            scored = []
            for start, end, first in B.window_plan(offsets, ctx, budget, stride):
                assert start < first < end
                assert end - start - 1 <= ctx
                assert offsets[end - 1] - offsets[start] <= budget
                scored.extend(range(first, end))
            assert scored == list(range(1, len(widths)))
    with pytest.raises(ValueError, match="token"):
        list(B.window_plan([0, 0, 9], 10, 8))


def test_prepare_byte_lengths_split_utf8(tmp_path):
    import numpy as np
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers
    from model_ab.prepare_tokens import prepare

    vocab = {ch: i for i, ch in enumerate(sorted(pre_tokenizers.ByteLevel.alphabet()))}
    vocab["ab"] = len(vocab)
    tk = Tokenizer(models.BPE(vocab, [("a", "b")]))
    tk.add_special_tokens(["<|bos|>"])
    tk.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tk.decoder = decoders.ByteLevel()
    path = tmp_path / "tk.json"
    tk.save(str(path))
    corpus = tmp_path / "corpus" / "eval"
    corpus.mkdir(parents=True)
    (corpus / "pl.jsonl").write_text(json.dumps({"id": "1", "text": "abą🙂"}))
    prepared = tmp_path / "prepared"
    prepare(str(path), corpus.parent, prepared)
    ids = np.fromfile(prepared / "eval/pl.bin", dtype=np.uint32)
    assert np.load(prepared / "token_bytes.npy")[ids].tolist() == [0, 2, 1, 1, 1, 1, 1, 1]


def test_lr_schedule_shape_same_for_any_step_count():
    peak = 1e-3
    # ksztalt zalezy od postepu, nie od liczby krokow
    for steps in (100, 217, 1000):
        assert B.lr_at(0.0, peak) < 1e-6
        assert B.lr_at(0.02, peak) == pytest.approx(peak)
        assert B.lr_at(1.0, peak) == pytest.approx(0.1 * peak)
        assert B.lr_at(0.5, peak) < peak
    assert B.lr_at(0.3, peak) == B.lr_at(0.3, peak)


def test_shard_order_depends_only_on_seed():
    ids = [f"shard-{i:05d}" for i in range(40)]
    assert B.shard_order(ids, 1) == B.shard_order(list(reversed(ids)), 1)
    assert B.shard_order(ids, 1) != B.shard_order(ids, 2)
    assert sorted(B.shard_order(ids, 3)) == ids


def test_equal_bytes_by_construction():
    """Ten sam zestaw shardow => te same bajty niezaleznie od tokenizera i kolejnosci ziarna."""
    shard_bytes = {f"s{i}": 1000 + i for i in range(10)}
    totals = {B.consumed_bytes(B.shard_order(list(shard_bytes), seed), shard_bytes) for seed in (1, 2, 3)}
    assert totals == {sum(shard_bytes.values())}


def test_weighted_bpb_and_missing_domain():
    per = {"pl": 1.0, "en": 2.0, "code": 3.0, "math": 4.0, "agent": 9.0}
    assert B.weighted_bpb(per, B.PROFIL_PUBLICZNE_ROWNE) == pytest.approx(2.5)
    with pytest.raises(ValueError):
        B.weighted_bpb({"pl": 1.0}, B.PROFIL_PUBLICZNE_ROWNE)


def test_bootstrap_detects_clear_difference_and_noise():
    a = [(80.0 + (i % 5), 100) for i in range(200)]
    b = [(90.0 + (i % 5), 100) for i in range(200)]
    d, lo, hi = B.bootstrap_diff(a, b, n_boot=300)
    assert d < 0 and hi < 0  # a lepszy, przedzial calkowicie ponizej 0
    d2, lo2, hi2 = B.bootstrap_diff(a, a, n_boot=300)
    assert d2 == 0 and lo2 <= 0 <= hi2  # ta sama lista -> szum obejmuje 0


def test_budget_shape_numbers():
    s = BU.ModelShape()
    assert 29e6 < s.body_params() < 32e6  # ok. 30M bez embeddingow
    assert s.embed_params() == 65536 * 512
    s128 = BU.ModelShape(vocab=131072)
    assert s128.embed_params() == 2 * s.embed_params()
    bpt = {"pl": 4.0, "en": 4.0, "code": 4.0, "agent": 4.0, "math": 4.0}
    assert BU.tokens_per_byte(bpt) == pytest.approx(0.25)
    assert BU.run_tokens(4e9, bpt) == pytest.approx(1e9)
    # lepsza kompresja => mniej tokenow => mniej FLOPs przy tej samej liczbie bajtow
    better = {k: 5.0 for k in bpt}
    assert BU.run_flops(s, 3e9, better) < BU.run_flops(s, 3e9, bpt)


SPEC = {"domains": {"agent": {"train": [{"repo": "glaiveai/glaive-function-calling-v2", "file": "x.json"}], "eval": []},
                    "pl": {"train": [{"repo": "HuggingFaceFW/fineweb-2", "file": "data/pol_Latn/train/003_00000.parquet"}],
                           "eval": [{"repo": "HuggingFaceFW/fineweb-2", "file": "data/pol_Latn/train/000_00000.parquet"}]}}}


def test_disjoint_flags_family_and_used_file(tmp_path):
    man = {"sources": [{"repo": "glaiveai/glaive-function-calling-v2", "files": ["default/train/0000.parquet"]},
                       {"repo": "HuggingFaceFW/fineweb-2", "files": ["data/pol_Latn/train/000_00000.parquet"]}]}
    p = tmp_path / "m.json"
    p.write_text(json.dumps(man))
    probs = DJ.check_spec(SPEC, DJ.used_files([str(p)]))
    text = "\n".join(probs)
    assert "rodzina 'glaive'" in text  # inny plik, ta sama rodzina
    assert "000_00000" in text  # ten sam plik w evalu
    assert "003_00000" not in text  # niewykorzystany shard przechodzi


def test_uniform_logits_give_exact_bpb():
    """Model o zerowych wagach wyjscia daje rowne logity: strata = ln V, BPB = tokeny * log2 V / bajty."""
    torch = pytest.importorskip("torch")
    from model_ab.model import LM, Config

    cfg = Config(vocab=64, d_model=16, n_layers=1, n_heads=2, d_ff=32, ctx=8)
    m = LM(cfg)
    with torch.no_grad():
        m.emb.weight.zero_()
    x = torch.randint(0, 64, (3, 8))
    y = torch.randint(0, 64, (3, 8))
    nll = m.loss_sum(x, y).item()
    assert nll == pytest.approx(24 * math.log(64), rel=1e-5)
    assert B.bpb(nll, 100) == pytest.approx(B.uniform_bpb(64, 24, 100), rel=1e-5)


def test_evaluate_matches_uniform(tmp_path):
    torch = pytest.importorskip("torch")
    from model_ab.evaluate import evaluate
    from model_ab.model import LM, Config
    import numpy as np

    cfg = Config(vocab=64, d_model=16, n_layers=1, n_heads=2, d_ff=32, ctx=8)
    m = LM(cfg)
    with torch.no_grad():
        m.emb.weight.zero_()
    (tmp_path / "eval").mkdir()
    docs, flat = [], []
    for i, n in enumerate((3, 12, 30)):  # dlugosci [BOS]+tokeny: krotki, dluzszy od ctx, znacznie dluzszy
        ids = np.array([0] + list(range(1, n)), dtype=np.uint32)
        flat.append(ids)
        docs.append({"id": f"d{i}", "bytes": 2 * (n - 1), "n_ids": n})
    np.concatenate(flat).tofile(tmp_path / "eval" / "pl.bin")
    (tmp_path / "eval" / "pl.docs.json").write_text(json.dumps(docs))
    np.save(tmp_path / "token_bytes.npy", np.array([0] + [2] * 63))
    per_domain, per_doc = evaluate(m, tmp_path, ctx=8, device="cpu", ctx_bytes=8, stride_bytes=4)
    scored = sum(n - 1 for n in (3, 12, 30))  # kazdy token poza BOS, dokladnie raz
    assert per_domain["pl"]["tokens"] == scored
    assert per_domain["pl"]["bpb"] == pytest.approx(B.uniform_bpb(64, scored, sum(d["bytes"] for d in docs)), rel=1e-5)
    assert {d["id"] for d in per_doc} == {"d0", "d1", "d2"}


def test_evaluate_matches_direct_loss_random_init(tmp_path):
    """Losowy model: evaluate() (okna przesuwne) = bezposrednia strata dla dokumentu krotszego niz kontekst,
    a dla dlugiego dokumentu z oknem pelnym (stride = ctx) = suma strat okien liczona recznie."""
    torch = pytest.importorskip("torch")
    import numpy as np
    from model_ab.evaluate import evaluate
    from model_ab.model import LM, Config

    torch.manual_seed(0)
    cfg = Config(vocab=50, d_model=16, n_layers=2, n_heads=2, d_ff=32, ctx=8)
    m = LM(cfg).float()
    rng = np.random.default_rng(1)
    short = np.concatenate(([0], rng.integers(1, 50, 4))).astype(np.uint32)
    long_ = np.concatenate(([0], rng.integers(1, 50, 20))).astype(np.uint32)
    (tmp_path / "eval").mkdir()
    np.concatenate([short, long_]).tofile(tmp_path / "eval" / "en.bin")
    docs = [{"id": "s", "bytes": 8, "n_ids": 5}, {"id": "l", "bytes": 40, "n_ids": 21}]
    (tmp_path / "eval" / "en.docs.json").write_text(json.dumps(docs))
    np.save(tmp_path / "token_bytes.npy", np.array([0] + [2] * 49))
    _, per_doc = evaluate(m, tmp_path, ctx=8, device="cpu", ctx_bytes=8, stride_bytes=8)
    got = {d["id"]: d["bits"] * math.log(2) for d in per_doc}  # bity -> naty

    def direct(ids):
        x = torch.tensor(ids[:-1].astype(np.int64))[None]
        y = torch.tensor(ids[1:].astype(np.int64))[None]
        with torch.no_grad():
            return float(m.loss_sum(x, y))

    assert got["s"] == pytest.approx(direct(short), rel=1e-4)
    # BOS has zero bytes. Four 2-byte inputs fit in each subsequent window.
    manual = sum(direct(long_[a:b]) for a, b in [(0, 6), (5, 10), (9, 14), (13, 18), (17, 21)])
    assert got["l"] == pytest.approx(manual, rel=1e-4)


def test_build_corpus_pools_mix_eval_disjoint_and_shortfall(tmp_path):
    from model_ab import build_corpus as BC

    def mk(name, n, tag):
        p = tmp_path / f"{name}.jsonl"
        with open(p, "w") as f:
            for i in range(n):
                f.write(json.dumps({"text": (f"{tag} dokument numer {i}. " * 40)}) + "\n")
        return {"path": str(p), "kind": "jsonl_local"}

    spec = {"budget_bytes": 60_000, "shard_bytes": 20_000, "eval_bytes_per_domain": 3_000, "mix": {"pl": 60, "code": 40},
            "pool_order": ["code", "pl"],
            "domains": {"pl": {"train": [mk("pl", 200, "pl")], "eval": [mk("pl", 200, "pl")], "eval_same_file_ok": True},
                        "code": {"train": [mk("code", 200, "code")], "eval": [mk("code", 200, "code")], "eval_same_file_ok": True}}}
    out = tmp_path / "c1"
    man = BC.build(spec, out, seed=3)
    assert man["n_shards"] == 3 and not man["shortfall_bytes_by_domain"]
    ev_ids = {json.loads(x)["id"] for d in ("pl", "code") for x in (out / "eval" / f"{d}.jsonl").read_text().splitlines()}
    tr_ids = {json.loads(x)["id"] for sh in (out / "train").glob("*.jsonl") for x in sh.read_text().splitlines()}
    assert ev_ids and tr_ids and not (ev_ids & tr_ids)  # eval rozlaczny z treningiem
    for sh in man["shards"]:  # mieszanka 60/40 w kazdym shardzie (+- jeden dokument)
        share = sh["bytes_by_domain"]["pl"] / sh["bytes"]
        assert 0.5 < share < 0.7
    assert BC.build(spec, tmp_path / "c2", seed=3)["shards"][0]["sha256"] == man["shards"][0]["sha256"]  # determinizm
    spec["budget_bytes"] = 10_000_000  # za duzy wzgledem puli -> blad, a nie cichy niedobor
    with pytest.raises(SystemExit):
        BC.build(spec, tmp_path / "c3", seed=3)


# ---------------------------------------------------------------- obserwowalnosc i straznicy (atrapy, bez sieci)
def _mk_status(phase="train", step=10, util=90.0, ts=0.0, **kw):
    s = {"phase": phase, "ts": ts, "gpu_util_mean": util, "active_runs": [{"run": "t/s1", "step": step}], "done_runs": 0, "guard": "ok"}
    s.update(kw)
    return s


def test_watch_decisions_on_mock():
    from model_ab import watch as W

    inst = {"actual_status": "running"}
    kw = dict(usd_limit=30.0, usd_per_h=1.0)
    t0 = 1_000_000.0
    st = W.State(start_wall=t0)
    # zdrowy przebieg
    assert W.decide(st, t0 + 900, inst, _mk_status(ts=t0 + 900, step=10), "", **kw)[0] is None
    assert W.decide(st, t0 + 1800, inst, _mk_status(ts=t0 + 1800, step=60), "", **kw)[0] is None
    # bezczynnosc GPU: dwa odczyty < 10%
    assert W.decide(st, t0 + 2700, inst, _mk_status(ts=t0 + 2700, step=90, util=3), "", **kw)[0] is None
    assert W.decide(st, t0 + 3600, inst, _mk_status(ts=t0 + 3600, step=120, util=2), "", **kw)[0] == 4
    # brak postepu kroku > 20 min (status swiezy, krok ten sam)
    st = W.State(start_wall=t0)
    assert W.decide(st, t0, inst, _mk_status(ts=t0, step=5), "", **kw)[0] is None
    assert W.decide(st, t0 + 1300, inst, _mk_status(ts=t0 + 1300, step=5), "", **kw)[0] == 5
    # status.json nieswiezy
    st = W.State(start_wall=t0)
    assert W.decide(st, t0, inst, _mk_status(ts=t0), "", **kw)[0] is None
    assert W.decide(st, t0 + 1500, inst, _mk_status(ts=t0), "", **kw)[0] == 5
    # blad SSH dwa razy z rzedu; jeden blad nie wystarcza; udany odczyt zeruje licznik
    st = W.State(start_wall=t0)
    assert W.decide(st, t0, inst, None, "timeout", **kw)[0] is None
    assert W.decide(st, t0 + 900, inst, _mk_status(ts=t0 + 900), "", **kw)[0] is None
    assert W.decide(st, t0 + 1800, inst, None, "timeout", **kw)[0] is None
    assert W.decide(st, t0 + 2700, inst, None, "timeout", **kw)[0] == 3
    # koszt > 90% limitu (30 h x $1 = 30; 27,1 h > 27)
    st = W.State(start_wall=t0)
    assert W.decide(st, t0 + 27.1 * 3600, inst, _mk_status(ts=t0 + 27.1 * 3600), "", **kw)[0] == 6
    # done, instancja zniknela, faza failed
    st = W.State(start_wall=t0)
    assert W.decide(st, t0, inst, _mk_status(phase="done", ts=t0), "", **kw)[0] == 10
    assert W.decide(st, t0, None, None, "x", **kw)[0] == 2
    assert W.decide(st, t0, inst, _mk_status(phase="failed", ts=t0), "", **kw)[0] == 7
    # faza data: GPU bezczynne to norma, ale > 90 min = 8
    st = W.State(start_wall=t0)
    assert W.decide(st, t0, inst, _mk_status(phase="data", util=0, ts=t0), "", **kw)[0] is None
    assert W.decide(st, t0 + 5500, inst, _mk_status(phase="data", util=0, ts=t0 + 5500), "", **kw)[0] == 8


def test_status_daemon_snapshot_and_cost_guard(tmp_path, monkeypatch):
    from model_ab import status as S

    root = tmp_path
    for d in ("runs/t1/s1", "tok/t1", "logs"):
        (root / d).mkdir(parents=True)
    monkeypatch.setenv("E005_TOKENIZERS", "t1")
    monkeypatch.setenv("E005_EXTRA_TOKENIZERS", "t1-128")
    monkeypatch.setenv("E005_SEEDS", "1")
    monkeypatch.setenv("E005_TOKENS_PER_RUN", "400000000")
    monkeypatch.setenv("E005_PILOT", "0")
    now = 2_000_000.0
    (root / "START_TS").write_text(str(now - 3600))   # 1 h temu
    (root / "phase.json").write_text(json.dumps({"phase": "train", "detail": ""}))
    (root / "calib64.json").write_text(json.dumps({"tok_s_per_gpu": 100_000}))
    log = root / "runs/t1/s1/train_log.jsonl"
    log.write_text("\n".join(json.dumps(x) for x in [
        {"start": {"steps": 1000}}, {"step": 100, "loss_nats_tok": 5.0, "tok_s": 100_000, "train_bpb_est": 2.1, "lr": 1e-3}]) + "\n")
    os.utime(log, (now, now))
    (root / "logs/train.log").write_text("ok\nBLAD t1 seed 1\n")
    # tanio: projekcja ponizej limitu, guard ok
    st = S.snapshot(root, usd_per_h=1.0, usd_limit=30.0, now=now)
    assert st["guard"] == "ok" and st["step"] == 100 and st["steps"] == 1000 and "BLAD" in st["last_error"]
    assert st["usd_spent_est"] == 1.0 and st["eta_h"] > 0
    # drogo: $/h tak duze, ze projekcja > limit -> najpierw SKIP_EXTRA, potem (drugi odczyt) STOP
    st = S.snapshot(root, usd_per_h=20.0, usd_limit=30.0, now=now)
    assert (root / "SKIP_EXTRA").exists() and not (root / "STOP").exists()
    st = S.snapshot(root, usd_per_h=20.0, usd_limit=30.0, now=now)
    assert (root / "STOP").exists() and st["guard"].startswith("STOP")
    # twardy stop z wydatku niezaleznie od projekcji
    (root / "STOP").unlink()
    (root / "START_TS").write_text(str(now - 29 * 3600))
    st = S.snapshot(root, usd_per_h=1.0, usd_limit=30.0, now=now)
    assert (root / "STOP").exists() and "wydatek" in st["guard"]


def test_model_30m_shape_and_queue():
    s = BU.ModelShape()
    assert (s.d_model, s.n_layers, s.n_heads, s.d_ff, s.ctx) == (512, 8, 8, 1792, 2048)
    assert 29e6 < s.body_params() < 32e6  # ok. 30M ciala
    assert s.embed_params() == 65536 * 512
    emb_share = s.embed_params() / s.total_params()
    assert 0.5 < emb_share < 0.55  # przy 30M embeddingi to ok. polowa parametrow
    s128 = BU.ModelShape(vocab=131072)
    assert s128.embed_params() / s128.total_params() > 0.65
    # kolejka: kazde zadanie bierze pierwsza wolna karte, w kolejnosci listy
    span, plan = BU.queue_schedule([3.0, 3.0, 3.0, 3.0, 1.0, 1.0], 4)
    assert span == 4.0 and sum(len(p) for p in plan) == 6
    span1, _ = BU.queue_schedule([2.0, 2.0, 2.0], 1)
    assert span1 == 6.0
    # 12 rownych przebiegow na 4 kartach = 3 fale; na 8 kartach 2 fale (czas = 2, nie 1,5)
    assert BU.queue_schedule([1.0] * 12, 4)[0] == 3.0 and BU.queue_schedule([1.0] * 12, 8)[0] == 2.0


def test_real_config_matches_budget_params():
    torch = pytest.importorskip("torch")
    from model_ab.model import LM, Config

    cfg = Config(vocab=1024)
    body, total = LM(cfg).n_params()
    s = BU.ModelShape(vocab=1024)
    assert body == s.body_params() and total == s.total_params()


def test_estimate_plan_on_mock_offer():
    from model_ab import estimate as E

    o = {"id": 1, "gpu_name": "A100 PCIE", "num_gpus": 4, "dph_total": 2.0, "dlperf": 380.0, "reliability2": 0.99, "disk_space": 500,
         "inet_down": 900, "cuda_max_good": 13.0, "geolocation": "Estonia, EE", "cpu_cores_effective": 32, "cpu_ram": 100000}
    assert E.eligible(o) and not E.eligible({**o, "geolocation": "Shanghai, CN"}) and not E.eligible({**o, "reliability2": 0.97})
    p4, p2 = E.plan(o, 1.5e9, 3, 1.0), E.plan({**o, "num_gpus": 2}, 1.5e9, 3, 1.0)
    assert p4["z128"]["wall_h"] < p2["z128"]["wall_h"]       # wiecej kart = krocej
    assert p4["z128"]["cost"] > 0 and p4["pilot_h"] > 0 and p2["pilot_h"] == 0 and E.plan({**o, "num_gpus": 1}, 1.5e9, 3, 1.0)["pilot_h"] == 0


def test_status_per_card_and_queue_projection(tmp_path, monkeypatch):
    from model_ab import status as S

    root = tmp_path
    for d in ("runs/t1/s1", "runs/t2/s1", "tok/t1", "tok/t2", "logs"):
        (root / d).mkdir(parents=True)
    monkeypatch.setenv("E005_TOKENIZERS", "t1 t2")
    monkeypatch.setenv("E005_EXTRA_TOKENIZERS", "")
    monkeypatch.setenv("E005_SEEDS", "1")
    monkeypatch.setenv("E005_TOKENS_PER_RUN", "360000000")
    monkeypatch.setenv("E005_PILOT", "0")
    monkeypatch.setenv("E005_NGPU", "2")
    monkeypatch.setattr(S, "gpu_info", lambda: [{"gpu": 0, "util": 95.0, "mem_used_mb": 9000.0, "mem_total_mb": 24000.0, "temp": "60", "power_w": "300"},
                                              {"gpu": 1, "util": 93.0, "mem_used_mb": 9100.0, "mem_total_mb": 24000.0, "temp": "61", "power_w": "310"}])
    now = 3_000_000.0
    (root / "START_TS").write_text(str(now - 600))
    (root / "phase.json").write_text(json.dumps({"phase": "train"}))
    (root / "calib64.json").write_text(json.dumps({"tok_s_per_gpu": 100_000}))
    for i, t in enumerate(("t1", "t2")):
        log = root / f"runs/{t}/s1/train_log.jsonl"
        log.write_text("\n".join(json.dumps(x) for x in [{"start": {"steps": 2000, "gpu": str(i)}},
                       {"step": 500 * (i + 1), "loss_nats_tok": 5.0, "tok_s": 100_000, "train_bpb_est": 2.0, "lr": 1e-3}]) + "\n")
        os.utime(log, (now, now))
    st = S.snapshot(root, usd_per_h=2.0, usd_limit=30.0, now=now)
    assert [c["gpu"] for c in st["cards"]] == [0, 1] and [c["run"] for c in st["cards"]] == ["t1/s1", "t2/s1"]
    assert st["cards"][0]["step"] == 500 and st["cards"][1]["step"] == 1000 and st["cards"][0]["eta_min"] > st["cards"][1]["eta_min"]
    assert st["gpu_util_busy_mean"] == pytest.approx(94.0) and st["n_gpu"] == 2
    # dwie karty pracuja rownolegle: ETA = najdluzszy przebieg, nie suma
    one_run_h = 360e6 / 100_000 / 3600
    assert st["eta_h"] < one_run_h and st["eta_h"] > 0.5 * one_run_h


def test_exact_byte_batches_two_segmentations(tmp_path):
    import numpy as np
    from model_ab.byte_batches import ByteStream

    # Virtual ByteLevel alphabet, two shards and repeated BOS document boundaries.
    tokens = ["<bos>", "a", "b", "c", "abc", "ab"]
    (tmp_path / "byte_vocab.json").write_text(json.dumps({
        "tokens": tokens, "single": {ch: tokens.index(ch) for ch in "abc"}
    }))
    np.save(tmp_path / "token_bytes.npy", np.array([0, 1, 1, 1, 3, 2]))
    train = tmp_path / "train"
    train.mkdir()
    raw = "abcabcabcab"
    for first, second in [([0, 4, 0, 4], [0, 4, 5]), ([0, 5, 3, 0, 1, 2, 3], [0, 1, 2, 3, 1, 2])]:
        for name, ids in zip(("s1", "s2"), (first, second)):
            np.asarray(ids, dtype=np.uint32).tofile(train / f"{name}.bin")
        meta = {"bos_id": 0, "shards": {"s1": {"bytes": 6}, "s2": {"bytes": 5}}}
        stream = ByteStream(tmp_path, meta, ["s1", "s2"])
        for lo in range(len(raw)):
            for hi in range(lo + 1, len(raw) + 1):
                ids = stream.read(lo, hi-lo)
                assert "".join(tokens[t] for t in ids if t) == raw[lo:hi]


def test_token_matched_decay_continues_from_parent(tmp_path, monkeypatch):
    pytest.importorskip("torch")
    import numpy as np
    from model_ab import train
    from model_ab.token_plan import build_plan

    prepared = tmp_path / "prepared"
    (prepared / "train").mkdir(parents=True)
    (prepared / "eval").mkdir()
    tokens = np.array([0] + [1, 2] * 405, dtype=np.uint32)
    tokens.tofile(prepared / "train/s.bin")
    tokens[:5].tofile(prepared / "eval/pl.bin")
    (prepared / "eval/pl.docs.json").write_text(json.dumps([{"id": "p", "n_ids": 5, "bytes": 4}]))
    np.save(prepared / "token_bytes.npy", np.array([0, 1, 1]))
    (prepared / "byte_vocab.json").write_text(json.dumps({"tokens": ["", "a", "b"], "single": {"a": 1, "b": 2}}))
    meta = {"bos_id": 0, "vocab": 3, "tokenizer_sha256": "test",
            "shards": {"s": {"tokens": len(tokens), "bytes": len(tokens) - 1}}}
    (prepared / "meta.json").write_text(json.dumps(meta))
    plan = build_plan(prepared, prepared, 1, 201, 4, 4)
    base = tmp_path / "base"
    stage = tmp_path / "decay"
    for out, steps in [(base, 1), (stage, 200)]:
        path = tmp_path / f"{steps}.json"
        path.write_text(json.dumps({**plan, "batches": plan["batches"][:1] if out == base else plan["batches"]}))
        args = ["train", "--out", str(out), "--name", "tiny", "--seed", "1", "--prepared", str(prepared),
                "--max-steps", str(steps), "--token-plan", str(path), "--bytes-per-step", "4", "--device", "cpu",
                "--ctx", "4", "--d-model", "4", "--d-ff", "8", "--n-heads", "1", "--n-layers", "1",
                "--eval-points", "0", "--log-every", "1", "--keep-weights"]
        if out == stage:
            args += ["--decay-from", str(base)]
        monkeypatch.setattr(sys, "argv", args)
        train.main()
    r = json.loads((stage / "results.json").read_text())
    assert (r["bytes_consumed"], r["stage_bytes"], r["parent_step"]) == (804, 800, 1)
    logs = [json.loads(line) for line in (stage / "train_log.jsonl").read_text().splitlines()]
    rates = [row["lr"] for row in logs if "loss_nats_tok" in row]
    assert len(rates) == 200
    assert rates[0] == pytest.approx(.001 / 30)
    assert rates[29:60] == [.001] * 31
    assert rates[60] == pytest.approx(.00005 + .00095 * (1 - math.sqrt(1 / 140)))
    assert rates[-1] == pytest.approx(.00005)
