"""Trening E-005 na rownych batchach bajtowych, ze stalym learning rate."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import signal
import subprocess
import time
from pathlib import Path

import numpy as np
import torch

from .bpb import DEFAULT_CTX_BYTES, shard_order
from .budget import ModelShape
from .byte_batches import ByteStream
from .token_plan import TokenStream
from .evaluate import dense_bf16_peak, evaluate, summarize
from .model import LM, Config


def pick_device(arg: str) -> str:
    if arg != "auto":
        return arg
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def git_sha() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True,
                              cwd=Path(__file__).parent).stdout.strip() or "unknown"
    except Exception:
        return "unknown"


def build_optimizers(model, kind, lr, weight_decay, device):
    matrices, auxiliary = [], []
    for p in model.parameters():
        if p.ndim == 2 and p is not model.emb.weight:
            matrices.append(p)
        else:
            auxiliary.append(p)
    adam_kwargs = dict(lr=lr, betas=(0.9, 0.95), eps=1e-8, fused=(device == "cuda"))
    if kind == "muon":
        return {
            "muon": torch.optim.Muon(matrices, lr=lr, weight_decay=weight_decay,
                                     adjust_lr_fn="match_rms_adamw"),
            "adam": torch.optim.Adam(auxiliary, **adam_kwargs),
        }
    groups = [{"params": matrices, "weight_decay": weight_decay}, {"params": auxiliary, "weight_decay": 0.0}]
    return {"adamw": torch.optim.AdamW(groups, **adam_kwargs)}


def consumed_shards(meta, order, byte_budget):
    consumed = []
    remaining = byte_budget
    for shard in order:
        used = min(remaining, meta["shards"][shard]["bytes"])
        consumed.append({"shard": shard, "bytes": used})
        remaining -= used
        if not remaining:
            break
    return consumed


def decay_lr(step, peak):
    """Learning rate for update 1..200 of the continuation."""
    if not 1 <= step <= 200:
        raise ValueError("krok harmonogramu poza zakresem 1..200")
    if step <= 30:
        return peak * step / 30
    if step <= 60:
        return peak
    floor = peak / 20
    return floor + (peak - floor) * (1 - math.sqrt((step - 60) / 140))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--prepared", required=True, help="katalog z prepare_tokens.py dla tego tokenizera")
    ap.add_argument("--name", required=True, help="etykieta tokenizera w logach")
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-shards", type=int, default=0, help="0 = wszystkie; >0 pierwsze N w kolejnosci z ziarna")
    ap.add_argument("--d-model", type=int, default=512)
    ap.add_argument("--n-layers", type=int, default=8)
    ap.add_argument("--n-heads", type=int, default=8)
    ap.add_argument("--d-ff", type=int, default=1792)
    ap.add_argument("--ctx", type=int, default=2048)
    ap.add_argument("--bytes-per-step", type=int, default=524288)
    ap.add_argument("--token-plan", help="plan batchy dopasowanych do referencyjnego BPE")
    ap.add_argument("--decay-from", help="katalog ukończonego przebiegu bazowego")
    ap.add_argument("--keep-optimizer", action="store_true", help="zachowaj końcowy checkpoint ze stanem optymalizatorów")
    ap.add_argument("--extend-checkpoint", action="store_true", help="pozwol wydluzyc identyczny plan ze stalym LR")
    ap.add_argument("--snapshot-step", type=int, help="zachowaj wagi i wynik pelnego evalu po tylu aktualizacjach")
    ap.add_argument("--max-steps", type=int, help="limit pelnych krokow bajtowych")
    ap.add_argument("--micro-bs", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--optimizer", choices=("adamw", "muon"), default="adamw")
    ap.add_argument("--weight-decay", type=float, default=0.1)
    ap.add_argument("--grad-clip", type=float, default=1.0)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--compile", action="store_true")
    ap.add_argument("--log-every", type=int, default=10)
    ap.add_argument("--ckpt-every", type=int, default=500)
    ap.add_argument("--eval-points", type=int, default=3, help="ile ewaluacji w trakcie treningu (zakres jak koncowa, chyba ze --eval-bytes-mid > 0)")
    ap.add_argument("--eval-bytes-mid", type=int, default=0)
    ap.add_argument("--eval-bytes-final", type=int, default=0, help="0 = caly odlozony tekst")
    ap.add_argument("--eval-ctx-bytes", type=int, default=DEFAULT_CTX_BYTES)
    ap.add_argument("--eval-stride-bytes", type=int, help="domyslnie polowa okna bajtowego")
    ap.add_argument("--wandb-name", help="nazwa przebiegu w W&B (domyslnie nazwa modelu i ziarno)")
    ap.add_argument("--wandb-project", help="projekt W&B dla metryk treningu i evalu")
    ap.add_argument("--keep-weights", action="store_true")
    a = ap.parse_args()

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    prepared = Path(a.prepared)
    meta = json.loads((prepared / "meta.json").read_text())
    order = shard_order(list(meta["shards"]), a.seed)
    if a.max_shards:
        order = order[: a.max_shards]
    stream = ByteStream(prepared, meta, order)
    batch_bytes = a.bytes_per_step
    if batch_bytes < 1 or a.micro_bs < 1 or a.ctx < 1:
        ap.error("bytes-per-step, micro-bs i ctx musza byc dodatnie")
    parent = None
    start_bytes = 0
    start_step = 0
    if a.decay_from:
        source = Path(a.decay_from)
        if source.resolve() == out.resolve() or not (source / "DONE").is_file():
            ap.error("decay wymaga ukończonego przebiegu i osobnego katalogu wyjściowego")
        if a.max_steps != 200 or a.extend_checkpoint:
            ap.error("decay wymaga --max-steps 200")
        parent = json.loads((source / "results.json").read_text())
        if (parent["seed"], parent["tokenizer_sha256"], bool(parent.get("token_plan_sha256"))) != (
                a.seed, meta["tokenizer_sha256"], bool(a.token_plan)):
            ap.error("niezgodny seed, tokenizer lub tryb batchy")
        if parent["args"]["bytes_per_step"] != batch_bytes:
            ap.error("niezgodny batch referencyjny")
        start_bytes = parent["bytes_consumed"]
        start_step = parent["steps"]
        if consumed_shards(meta, order, start_bytes) != parent["consumed"]:
            ap.error("niezgodny prefiks korpusu")
    batches = None
    if a.token_plan:
        plan = json.loads(Path(a.token_plan).read_text())
        if a.extend_checkpoint or (plan["ctx"], plan["seed"], plan["tokenizer_sha256"]) != (a.ctx, a.seed, meta["tokenizer_sha256"]):
            ap.error("plan tokenowy niezgodny z konfiguracją")
        batches = plan["batches"]
        if parent:
            prefix = {**plan, "batches": batches[:start_step]}
            digest = hashlib.sha256(json.dumps(prefix, sort_keys=True).encode()).hexdigest()
            if digest != parent["token_plan_sha256"]:
                ap.error("rozszerzony plan zmienia przebieg bazowy")
        steps = len(batches) - start_step
        if a.max_steps is not None and steps != a.max_steps:
            ap.error("liczba batchy w planie różni się od liczby kroków")
        token_stream = TokenStream(prepared, meta, order)
        token_offsets = np.cumsum([0] + [r["tokens"] for r in batches]).tolist()
        bytes_at = np.cumsum([0] + [r["bytes"] for r in batches]).tolist()
        if token_offsets[-1] > token_stream.ends[-1] or bytes_at[-1] > stream.ends[-1]:
            ap.error("plan przekracza rozmiar korpusu")
        batches = batches[start_step:]
        token_offsets = token_offsets[start_step:]
        bytes_at = bytes_at[start_step:]
        if bytes_at[0] != start_bytes:
            ap.error("niezgodna pozycja początkowa w korpusie")
    else:
        steps = (int(stream.ends[-1]) - start_bytes) // batch_bytes
        if a.max_steps is not None:
            if not 1 <= a.max_steps <= steps:
                ap.error(f"max-steps musi byc w zakresie 1..{steps}")
            steps = a.max_steps
        bytes_at = range(start_bytes, start_bytes + (steps + 1) * batch_bytes, batch_bytes)
    if steps == 0:
        ap.error("za malo danych na jeden batch")
    if a.snapshot_step is not None and not 0 < a.snapshot_step < steps:
        ap.error("snapshot-step musi wskazywac krok posredni")
    bytes_consumed = bytes_at[steps]
    micro = a.micro_bs
    consumed = consumed_shards(meta, order, bytes_consumed)
    plan_sha = hashlib.sha256(json.dumps(consumed).encode()).hexdigest()
    run_config = {"optimizer": a.optimizer, "bytes_per_step": batch_bytes, "steps": steps, "lr": a.lr, "seed": a.seed,
                  "bytes_consumed_sha256": plan_sha, "tokenizer_sha256": meta["tokenizer_sha256"]}
    schedule = "warmup30-hold30-decay140-1sqrt" if parent else "constant"
    if parent:
        run_config.update(parent_run=parent["name"], parent_step=start_step, lr_schedule=schedule,
                          stage_bytes=bytes_consumed - start_bytes)
    if batches:
        run_config.update(bytes_per_step=None, token_plan_sha256=hashlib.sha256(json.dumps(plan, sort_keys=True).encode()).hexdigest())
    if (out / "DONE").exists():
        old = json.loads((out / "results.json").read_text())
        recorded = {"optimizer": "adamw", **old, "lr": old["args"]["lr"]}
        if any(recorded.get(key) != value for key, value in run_config.items()):
            raise ValueError(f"{out}: DONE pochodzi z innego planu treningu")
        print(f"{out}: DONE, pomijam")
        return
    device = pick_device(a.device)
    use_bf16 = device == "cuda"
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    cfg = Config(vocab=meta["vocab"], d_model=a.d_model, n_layers=a.n_layers, n_heads=a.n_heads, d_ff=a.d_ff, ctx=a.ctx)
    model = LM(cfg).to(device)
    if parent:
        if parent["config"] != cfg.as_dict():
            ap.error("niezgodna architektura")
        if not (out / "ckpt.pt").exists():
            weights = torch.load(source / "final.pt", map_location="cpu", weights_only=True)
            model.load_state_dict(weights["model"])
            del weights
    n_body, n_total = model.n_params()
    optimizers = build_optimizers(model, a.optimizer, a.lr, a.weight_decay, device)
    loss_fn = torch.compile(model.loss_sum) if (a.compile and device == "cuda") else model.loss_sum
    amp = torch.bfloat16 if use_bf16 else None

    peak = dense_bf16_peak(device, amp)
    shape = ModelShape(**{k: getattr(cfg, k) for k in ModelShape.__dataclass_fields__})
    train_flops = shape.train_flops_per_token()

    step0 = 0
    wandb_state = None
    ck = out / "ckpt.pt"
    if ck.exists():
        st = torch.load(ck, map_location=device)
        previous = {"optimizer": "adamw", **st["run_config"]}
        expected = run_config
        if a.extend_checkpoint and previous["steps"] < steps:
            prefix = consumed_shards(meta, order, previous["steps"] * batch_bytes)
            expected = {**run_config, "steps": previous["steps"],
                        "bytes_consumed_sha256": hashlib.sha256(json.dumps(prefix).encode()).hexdigest()}
        if previous != expected:
            raise ValueError("checkpoint ma inny plan treningowy")
        states = st["optimizers"] if "optimizers" in st else {"adamw": st["opt"]}
        for name, opt in optimizers.items():
            opt.load_state_dict(states[name])
        model.load_state_dict(st["model"])
        step0 = st["step"]
        wandb_state = st.get("wandb")
        print(f"wznowienie od kroku {step0}")

    def save_checkpoint(completed):
        states = {name: opt.state_dict() for name, opt in optimizers.items()}
        torch.save({"model": model.state_dict(), "optimizers": states, "step": completed,
                    "run_config": run_config, "wandb": wandb_state}, ck.with_suffix(".tmp"))
        os.replace(ck.with_suffix(".tmp"), ck)

    run = None
    if a.wandb_project:
        import wandb

        if wandb_state and wandb_state["project"] != a.wandb_project:
            raise ValueError("projekt W&B jest inny niz w checkpoincie")
        run = wandb.init(
            project=a.wandb_project, name=a.wandb_name or f"{a.name}-s{a.seed}", dir=str(out.resolve()),
            id=wandb_state["id"] if wandb_state else None,
            entity=wandb_state.get("entity") if wandb_state else None,
            resume="must" if wandb_state else None,
            config={**vars(a), **run_config, **cfg.as_dict(), "n_params_total": n_total,
                    "lr_schedule": schedule, "git": git_sha()},
        )
        if wandb_state and a.extend_checkpoint:
            run.config.update({"steps": steps, "max_steps": steps, "bytes_consumed_sha256": plan_sha},
                              allow_val_change=True)
        wandb_state = {"id": run.id, "project": a.wandb_project, "entity": run.entity}
        run.define_metric("train/*", step_metric="optimizer_step")
        run.define_metric("eval/*", step_metric="optimizer_step")

    log = open(out / "train_log.jsonl", "a")
    def emit(rec: dict) -> None:
        log.write(json.dumps(rec) + "\n"); log.flush()

        if "eval" in rec:
            ev = rec["eval"]
            step = ev["step"]
            metrics = {f"eval/bpb_{d}": b for d, b in ev["per_domain_bpb"].items()}
            if "weighted_bpb_publiczne_rowne" in ev:
                metrics["eval/weighted_bpb"] = ev["weighted_bpb_publiczne_rowne"]
            metrics.update({f"eval/{k}": ev[k] for k in ("mfu_pct", "eval_seconds", "scored_tok_s") if k in ev})
            mfu = f"{ev['mfu_pct']:.1f}%" if "mfu_pct" in ev else "n/a"
            print(f"eval {step}/{steps}  MFU {mfu}  {ev['eval_seconds']:.1f} s  BPB {ev['per_domain_bpb']}", flush=True)
            history_step = 2 * step + 1
        elif "loss_nats_tok" in rec:
            step = rec["step"] + 1  # record is emitted after the optimizer update
            metrics = {f"train/{k}": rec[k] for k in ("loss_nats_tok", "train_bpb_est", "lr", "grad_norm", "tok_s")}
            mfu = "n/a"
            if "mfu_pct" in rec:
                metrics["train/mfu_pct"] = rec["mfu_pct"]
                mfu = f"{rec['mfu_pct']:.1f}%"
            print(f"krok {step}/{steps}  loss {rec['loss_nats_tok']:.4f}  BPB {rec['train_bpb_est']:.4f}"
                  f"  {rec['tok_s']:,.0f} tok/s  MFU {mfu}", flush=True)
            history_step = 2 * step
        else:
            return
        # A recovered checkpoint can precede metrics already synced to W&B.
        if run is not None and history_step >= run.step:
            run.log({"optimizer_step": step, "bytes_seen": bytes_at[step], **metrics}, step=history_step)

    processed_tokens = 0
    interval_tokens = 0
    stride = a.eval_stride_bytes if a.eval_stride_bytes is not None else max(1, a.eval_ctx_bytes // 2)
    eval_config = {"eval_ctx_bytes": a.eval_ctx_bytes, "eval_stride_bytes": stride}
    mid_steps = {int(steps * (k + 1) / (a.eval_points + 1)) for k in range(a.eval_points)}
    evals = []
    if step0:
        previous_evals = {}
        with open(out / "train_log.jsonl") as history:
            for line in history:
                ev = json.loads(line).get("eval")
                if ev and ev["step"] <= step0:
                    previous_evals[ev["step"]] = {**ev, "progress": ev["step"] / steps}
        evals = [previous_evals[k] for k in sorted(previous_evals)]
    if step0 == 0:
        pd, _ = evaluate(model, prepared, a.ctx, device, amp, stride, a.eval_bytes_mid, ctx_bytes=a.eval_ctx_bytes)
        evals.append({"step": 0, "progress": 0.0, **eval_config, **summarize(pd)}); emit({"eval": evals[-1]})

    emit({"start": {"name": a.name, "seed": a.seed, "steps": steps, "bytes_consumed": bytes_consumed,
                    "n_params_body": n_body, "n_params_total": n_total, "device": device, "bytes_per_step": run_config["bytes_per_step"],
                    "unused_bytes": int(stream.ends[-1]) - bytes_consumed, "shards": len(order),
                    "gpu": os.environ.get("CUDA_VISIBLE_DEVICES", ""), "micro_bs": micro}})
    t0 = time.time(); t_last = t0
    model.train()
    stop_file = os.environ.get("E005_STOP_FILE", "")
    interrupted = False

    def request_stop(signum, frame):
        nonlocal interrupted
        interrupted = True

    signal.signal(signal.SIGINT, request_stop)
    for step in range(step0, steps):
        if step == a.snapshot_step:
            snapshot_start = time.time()
            snapshot = out / "snapshots" / f"step-{step}"
            snapshot.mkdir(parents=True, exist_ok=True)
            snapshot_bytes = bytes_at[step]
            prefix = consumed_shards(meta, order, snapshot_bytes)
            torch.save({"model": model.state_dict(), "config": cfg.as_dict(), "step": step},
                       snapshot / "final.tmp")
            os.replace(snapshot / "final.tmp", snapshot / "final.pt")
            pd, docs = evaluate(model, prepared, a.ctx, device, amp, stride,
                                a.eval_bytes_final or None, ctx_bytes=a.eval_ctx_bytes)
            summary = {**eval_config, **summarize(pd)}
            with (snapshot / "per_doc.jsonl").open("w") as f:
                for doc in docs:
                    f.write(json.dumps(doc) + "\n")
            result = {"name": a.name, "seed": a.seed, "steps": step, "bytes_consumed": snapshot_bytes,
                      "bytes_consumed_sha256": hashlib.sha256(json.dumps(prefix).encode()).hexdigest(),
                      "eval_per_domain": pd, **summary}
            (snapshot / "results.tmp").write_text(json.dumps(result, indent=1))
            os.replace(snapshot / "results.tmp", snapshot / "results.json")
            ev = {"step": step, "progress": step / steps, **summary}
            evals = [e for e in evals if e["step"] != step]
            evals.append(ev)
            emit({"eval": ev})
            t_last += time.time() - snapshot_start
        if interrupted or (stop_file and step % 5 == 0 and os.path.exists(stop_file)):  # straznik kosztu/koordynator: zapisz stan i wyjdz
            save_checkpoint(step)
            emit({"stopped": {"step": step, "reason": "SIGINT" if interrupted else "STOP file"}})
            print(f"STOP: zapisano ckpt na kroku {step}")
            if run is not None:
                run.finish(exit_code=3)
            raise SystemExit(3)
        lr = a.lr
        if parent:
            lr = decay_lr(step + 1, a.lr)
            for opt in optimizers.values():
                for group in opt.param_groups:
                    group["lr"] = lr
        progress = step / steps
        batch_bytes = bytes_at[step + 1] - bytes_at[step]
        if batches:
            row = batches[step]
            ids = token_stream.read(token_offsets[step], row["tokens"])
            if int(token_stream.width[ids].sum()) != batch_bytes:
                raise ValueError(f"bajty niezgodne z planem w kroku {step + 1}")
        else:
            ids = stream.read(bytes_at[step], batch_bytes)
        target_count = int(np.count_nonzero(ids != meta["bos_id"]))
        inputs = np.empty_like(ids)
        inputs[0] = meta["bos_id"]
        inputs[1:] = ids[:-1]
        ids[ids == meta["bos_id"]] = -100
        pad = -len(ids) % a.ctx
        if batches:
            if target_count != row["targets"] or row["positions"] % a.ctx or row["positions"] < target_count:
                raise ValueError(f"niezgodny budżet tokenowy w kroku {step + 1}")
            # BOS targets carry no loss. Keep their input at the next real target.
            excess = len(ids) - row["positions"]
            if excess > 0:
                keep = np.ones(len(ids), dtype=bool)
                keep[np.flatnonzero(ids == -100)[:excess]] = False
                inputs, ids = inputs[keep], ids[keep]
            pad = row["positions"] - len(ids)
        x_all = torch.from_numpy(np.pad(inputs, (0, pad))).view(-1, a.ctx).to(device)
        y_all = torch.from_numpy(np.pad(ids, (0, pad), constant_values=-100)).view(-1, a.ctx).to(device)
        processed_tokens += target_count
        interval_tokens += target_count
        loss_acc = torch.zeros((), device=device)
        for i in range(0, len(x_all), micro):
            x, y = x_all[i:i + micro], y_all[i:i + micro]
            if amp is not None:
                with torch.autocast(device_type="cuda", dtype=amp):
                    ls = loss_fn(x, y)
            else:
                ls = loss_fn(x, y)
            (ls / target_count).backward()
            loss_acc += ls.detach()
        gn = torch.nn.utils.clip_grad_norm_(model.parameters(), a.grad_clip)
        for opt in optimizers.values():
            opt.step()
        model.zero_grad(set_to_none=True)
        if (step + 1) % a.log_every == 0 or step == steps - 1:
            if device.startswith("cuda"):
                torch.cuda.synchronize(device)
            now = time.time()
            tok_s = interval_tokens / max(1e-9, now - t_last)
            perf = {"mfu_pct": 100 * tok_s * train_flops / (peak * 1e12)} if peak else {}
            loss_sum = loss_acc.item()
            loss = loss_sum / target_count
            emit({"step": step, "progress": round(progress, 4), "loss_nats_tok": loss, "train_bpb_est": loss_sum / math.log(2) / batch_bytes,
                  "lr": lr, "batch_bytes": batch_bytes, "target_tokens": target_count, "padded_positions": x_all.numel(), "grad_norm": float(gn), "tok_s": tok_s, **perf,
                  "elapsed_s": round(now - t0, 1)})
            t_last = now
            interval_tokens = 0
        if (step + 1) in mid_steps and step + 1 != a.snapshot_step:
            eval_start = time.time()
            pd, _ = evaluate(model, prepared, a.ctx, device, amp, stride, a.eval_bytes_mid, ctx_bytes=a.eval_ctx_bytes)
            evals.append({"step": step + 1, "progress": (step + 1) / steps, **eval_config, **summarize(pd)}); emit({"eval": evals[-1]})
            t_last += time.time() - eval_start
        if a.ckpt_every and (step + 1) % a.ckpt_every == 0 and step + 1 < steps:
            save_checkpoint(step + 1)

    train_seconds = time.time() - t0
    pd, per_doc = evaluate(model, prepared, a.ctx, device, amp, stride, a.eval_bytes_final or None, ctx_bytes=a.eval_ctx_bytes)
    summ = {**eval_config, **summarize(pd)}
    evals.append({"step": steps, "progress": 1.0, **summ})
    emit({"eval": evals[-1]})
    with open(out / "per_doc.jsonl", "w") as f:
        for r in per_doc:
            f.write(json.dumps(r) + "\n")
    results = {
        "name": a.name, "seed": a.seed, "tokenizer_sha256": meta["tokenizer_sha256"], "vocab": meta["vocab"],
        "config": cfg.as_dict(), "n_params_body": n_body, "n_params_total": n_total,
        "args": vars(a), "device": device, "torch": torch.__version__, "python": platform.python_version(),
        "git": git_sha(), **run_config,
        "unused_bytes": int(stream.ends[-1]) - bytes_consumed, "bytes_consumed": bytes_consumed,
        "bytes_consumed_sha256": plan_sha,
        "optimizer": a.optimizer, "consumed": consumed, "lr_schedule": schedule,
        "train_seconds": train_seconds, "tokens_per_second": processed_tokens / max(1e-9, train_seconds),
        "eval_curve": evals, "eval_per_domain": pd, **summ,
    }
    (out / "results.json").write_text(json.dumps(results, indent=1))
    if a.keep_weights:
        torch.save({"model": model.state_dict(), "config": cfg.as_dict()}, out / "final.pt")
    if run is not None:
        run.finish()
    log.close()
    if a.keep_optimizer:
        save_checkpoint(steps)
    elif ck.exists():
        ck.unlink()
    (out / "DONE").write_text("ok\n")
    print(json.dumps({"name": a.name, "seed": a.seed, "steps": steps, **summ}))


if __name__ == "__main__":
    main()
