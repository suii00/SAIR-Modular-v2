"""Training and held-out prime evaluation for SAIR-Modular v2.1 (StructuredArithmeticEmbedding + SwiGLU).

Highlights:
  - 2-stage quotient loss curriculum:
      * Phase A (steps 1..q_ramp_start): uniform cross-entropy (q_weight=1.0) so u, v, rem converge fast
      * Phase B (steps q_ramp_start..steps): ramps q_weight to --q-loss-weight (default 8.0) to crush q off-by-1
  - Online raw-operand sampling across Tiers 1--4 with strict held-out prime evaluation
  - Full reproducibility metadata + random-weight control + automatic submission packaging
"""

from __future__ import annotations

import argparse
import contextlib
from dataclasses import asdict
import json
import math
import random
import shutil
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from model import (
    DEFAULT_SPEC,
    TOK_FIELD_END,
    TOK_PHASE_END,
    DecoderConfig,
    HexModDecoder,
    TraceSpec,
    decode_hex_int,
    encode_hex_lsb,
    make_prompt,
)

TIER_SPECS = {
    1: {"min_p_bits": 1, "max_p_bits": 3, "op_bits": 32},
    2: {"min_p_bits": 4, "max_p_bits": 8, "op_bits": 48},
    3: {"min_p_bits": 9, "max_p_bits": 16, "op_bits": 64},
    4: {"min_p_bits": 17, "max_p_bits": 32, "op_bits": 96},
}
T1_PRIMES = (2, 3, 5, 7)


def build_training_sequence(a: int, b: int, p: int, spec: TraceSpec = DEFAULT_SPEC) -> list[int]:
    """Generate prompt + exact Base-16 quotient-first Horner trace (training-only)."""
    a_digits = encode_hex_lsb(a, spec.operand_hex)
    b_digits = encode_hex_lsb(b, spec.operand_hex)
    seq = make_prompt(a, b, p, spec)

    # Stage 1: reduce raw a modulo p (MSB to LSB hex digits)
    rem = 0
    for d in reversed(a_digits):
        q1, rem = divmod(spec.radix * rem + d, p)
        seq.append(q1)
        seq.extend(encode_hex_lsb(rem, spec.acc_hex))
        seq.append(TOK_FIELD_END)
    a_mod = rem
    seq.append(TOK_PHASE_END)

    # Stage 2: multiply-accumulate (a_mod * b) modulo p (MSB to LSB hex digits)
    rem = 0
    for d in reversed(b_digits):
        u = a_mod * d
        v = spec.radix * rem + u
        q2, rem = divmod(v, p)
        seq.extend(encode_hex_lsb(u, spec.prod_hex))
        seq.append(TOK_FIELD_END)
        seq.extend(encode_hex_lsb(v, spec.sum_hex))
        seq.append(TOK_FIELD_END)
        seq.append(q2)
        seq.extend(encode_hex_lsb(rem, spec.acc_hex))
        seq.append(TOK_FIELD_END)

    assert len(seq) == spec.total_len, f"Expected {spec.total_len}, got {len(seq)}"
    return seq


def build_quotient_mask(spec: TraceSpec = DEFAULT_SPEC) -> torch.Tensor:
    """Binary float mask over the generated trace (1.0 on the 48 quotient positions, 0.0 elsewhere)."""
    mask = [0.0] * spec.trace_len
    for step in range(spec.operand_hex):
        mask[step * spec.stage1_step_len] = 1.0
    s2_base = spec.stage1_total_len + 1
    q2_offset = (spec.prod_hex + 1) + (spec.sum_hex + 1)
    for step in range(spec.operand_hex):
        mask[s2_base + step * spec.stage2_step_len + q2_offset] = 1.0
    return torch.tensor(mask, dtype=torch.float32)


def current_q_weight(step: int, ramp_start: int, ramp_len: int, target_weight: float) -> float:
    if step <= ramp_start or target_weight <= 1.0:
        return 1.0
    if ramp_len <= 0 or step >= ramp_start + ramp_len:
        return target_weight
    frac = float(step - ramp_start) / float(ramp_len)
    return 1.0 + frac * (target_weight - 1.0)


def is_prime(n: int, rng: random.Random, rounds: int = 10) -> bool:
    if n < 2:
        return False
    for sp in (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37):
        if n == sp:
            return True
        if n % sp == 0:
            return False
    d, s = n - 1, 0
    while d % 2 == 0:
        d //= 2
        s += 1
    for _ in range(rounds):
        base = rng.randrange(2, n - 1)
        x = pow(base, d, n)
        if x == 1 or x == n - 1:
            continue
        for _ in range(s - 1):
            x = (x * x) % n
            if x == n - 1:
                break
        else:
            return False
    return True


def sample_prime(min_bits: int, max_bits: int, rng: random.Random, exclude: set[int]) -> int:
    if max_bits <= 3:
        return rng.choice(T1_PRIMES)
    while True:
        bits = rng.randint(min_bits, max_bits)
        cand = rng.getrandbits(bits) | (1 << (bits - 1)) | 1
        if cand not in exclude and is_prime(cand, rng):
            return cand


def make_heldout_primes(seed: int = 2026) -> dict[int, list[int]]:
    rng = random.Random(seed)
    held: dict[int, list[int]] = {1: list(T1_PRIMES)}
    for tier in (2, 3, 4):
        spec = TIER_SPECS[tier]
        chosen: list[int] = []
        used: set[int] = set()
        while len(chosen) < 5:
            p = sample_prime(spec["min_p_bits"], spec["max_p_bits"], rng, used)
            used.add(p)
            chosen.append(p)
        held[tier] = chosen
    return held


def sample_training_batch(
    batch_size: int,
    tier_weights: list[float],
    heldout_set: set[int],
    rng: random.Random,
    device: torch.device,
    spec: TraceSpec = DEFAULT_SPEC,
) -> torch.Tensor:
    tiers = (1, 2, 3, 4)
    rows: list[list[int]] = []
    for _ in range(batch_size):
        t = rng.choices(tiers, weights=tier_weights, k=1)[0]
        tspec = TIER_SPECS[t]
        excl = set() if t == 1 else heldout_set
        p = sample_prime(tspec["min_p_bits"], tspec["max_p_bits"], rng, excl)

        u = rng.random()
        if u < 0.05:
            a = rng.choice((0, 1, p - 1))
            b = rng.getrandbits(tspec["op_bits"])
        elif u < 0.10:
            a = rng.getrandbits(tspec["op_bits"])
            b = rng.choice((0, 1, p - 1))
        else:
            abits = rng.randint(1, tspec["op_bits"]) if rng.random() < 0.3 else tspec["op_bits"]
            bbits = rng.randint(1, tspec["op_bits"]) if rng.random() < 0.3 else tspec["op_bits"]
            a = rng.getrandbits(abits)
            b = rng.getrandbits(bbits)
        rows.append(build_training_sequence(a, b, p, spec))
    return torch.tensor(rows, dtype=torch.long, device=device)


@torch.no_grad()
def evaluate_heldout(
    net: HexModDecoder,
    heldout: dict[int, list[int]],
    *,
    cases_per_tier: int,
    batch_size: int,
    seed: int,
    device: torch.device,
    autocast_ctx,
    spec: TraceSpec = DEFAULT_SPEC,
    include_edge_cases: bool = True,
) -> dict[str, dict[str, float | int]]:
    net.eval()
    rng = random.Random(seed)
    out: dict[str, dict[str, float | int]] = {}
    start_off = spec.answer_offset
    end_off = start_off + spec.acc_hex

    for tier in (1, 2, 3, 4):
        tspec = TIER_SPECS[tier]
        primes = heldout[tier]
        cases: list[tuple[int, int, int]] = []
        if include_edge_cases:
            for idx in range(min(4, cases_per_tier)):
                p = primes[idx % len(primes)]
                if idx == 0:
                    a, b = 0, rng.getrandbits(tspec["op_bits"])
                elif idx == 1:
                    a, b = rng.getrandbits(tspec["op_bits"]), 0
                elif idx == 2:
                    a, b = 1, rng.getrandbits(tspec["op_bits"])
                else:
                    a, b = rng.getrandbits(tspec["op_bits"]), 1
                cases.append((a, b, p))
        while len(cases) < cases_per_tier:
            p = primes[len(cases) % len(primes)]
            cases.append((rng.getrandbits(tspec["op_bits"]), rng.getrandbits(tspec["op_bits"]), p))

        exact = 0
        t0 = time.perf_counter()
        for pos in range(0, len(cases), batch_size):
            chunk = cases[pos : pos + batch_size]
            pt = torch.tensor(
                [make_prompt(a, b, p, spec) for a, b, p in chunk],
                dtype=torch.long,
                device=device,
            )
            with autocast_ctx():
                gen = net.decode_greedy(pt, spec.trace_len).cpu().tolist()
            for (a, b, p), trace in zip(chunk, gen):
                if decode_hex_int(trace[start_off:end_off]) == (a * b) % p:
                    exact += 1
        out[f"t{tier}"] = {
            "exact": exact,
            "total": cases_per_tier,
            "acc": round(exact / max(1, cases_per_tier), 4),
            "seconds": round(time.perf_counter() - t0, 2),
        }
    return out


def make_autocast(device: torch.device, precision: str):
    if device.type != "cuda" or precision == "fp32":
        return contextlib.nullcontext
    dtype = torch.bfloat16 if precision == "bf16" else torch.float16
    return lambda: torch.autocast(device_type="cuda", dtype=dtype)


def export_submission(
    out_dir: Path,
    net: HexModDecoder,
    metrics: dict,
    cli_args: dict,
) -> None:
    sub_dir = out_dir / "submission"
    sub_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(Path(__file__).resolve().parent / "model.py", sub_dir / "model.py")
    torch.save(
        {
            "model_config": net.config_dict(),
            "state_dict": net.state_dict(),
        },
        sub_dir / "weights.pt",
    )
    manifest = {
        "entry_class": "model.HexModularModel",
        "output_base": 16,
        "framework": "pytorch",
        "model_description": (
            "Independent StructuredArithmeticEmbedding + SwiGLU causal Transformer computing "
            "Base-16 quotient-first modular multiplication traces over Tiers 1--4 "
            "(p < 2^32, operands up to 96 bits). Pure string hex tokenization with single "
            "unconstrained greedy decoding."
        ),
        "training_description": (
            "Trained from random initialization with a 2-stage quotient-weighted cross-entropy "
            "curriculum on online self-generated raw-operand traces with held-out prime evaluation."
        ),
    }
    (sub_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    (sub_dir / "requirements.txt").write_text("torch>=2.1.0\n", encoding="utf-8")
    (sub_dir / "eval_summary.json").write_text(
        json.dumps({"metrics": metrics, "cli_args": cli_args}, indent=2),
        encoding="utf-8",
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=15000)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--lr", type=float, default=6e-4)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--warmup-steps", type=int, default=500)
    ap.add_argument("--q-loss-weight", type=float, default=8.0)
    ap.add_argument("--q-ramp-start", type=int, default=10000)
    ap.add_argument("--q-ramp-len", type=int, default=1000)
    ap.add_argument("--hidden-dim", type=int, default=384)
    ap.add_argument("--num-heads", type=int, default=8)
    ap.add_argument("--num-layers", type=int, default=8)
    ap.add_argument("--ffn-dim", type=int, default=768)
    ap.add_argument("--tier-weights", type=str, default="0.10,0.25,0.25,0.40")
    ap.add_argument("--precision", choices=["bf16", "fp16", "fp32"], default="bf16")
    ap.add_argument("--eval-every", type=int, default=2500)
    ap.add_argument("--eval-cases", type=int, default=50)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--warm-start", type=str, default="")
    ap.add_argument("--out-dir", type=str, required=True)
    args = ap.parse_args()

    spec = DEFAULT_SPEC
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tier_weights = [float(x) for x in args.tier_weights.split(",")]
    assert len(tier_weights) == 4

    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    precision = args.precision
    if device.type == "cuda" and precision == "bf16" and not torch.cuda.is_bf16_supported():
        precision = "fp16"
    autocast_ctx = make_autocast(device, precision)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda" and precision == "fp16"))

    cfg = DecoderConfig(
        hidden_dim=args.hidden_dim,
        num_heads=args.num_heads,
        num_layers=args.num_layers,
        ffn_dim=args.ffn_dim,
        max_len=spec.total_len,
    )
    net = HexModDecoder(cfg, spec=spec).to(device)
    if args.warm_start:
        payload = torch.load(args.warm_start, map_location=device, weights_only=True)
        net.load_state_dict(payload["state_dict"])
        print(f"Warm-started from {args.warm_start}")

    q_mask = build_quotient_mask(spec).to(device)
    heldout = make_heldout_primes(seed=2026)
    heldout_set = {p for t in (2, 3, 4) for p in heldout[t]}

    optimizer = torch.optim.AdamW(
        net.parameters(), lr=args.lr, weight_decay=args.weight_decay, betas=(0.9, 0.95)
    )

    def lr_schedule(step: int) -> float:
        if step < args.warmup_steps:
            return float(step + 1) / float(max(1, args.warmup_steps))
        prog = float(step - args.warmup_steps) / float(max(1, args.steps - args.warmup_steps))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_schedule)
    cli_args = vars(args)

    print(
        f"Training HexModDecoder v2.1 ({net.count_parameters():,} params, total_len={spec.total_len}, "
        f"trace_len={spec.trace_len}) | device={device} precision={precision} "
        f"steps={args.steps} eff_bs={args.batch_size * args.grad_accum} "
        f"q_weight=1.0->{args.q_loss_weight} (start={args.q_ramp_start})"
    )

    log_path = out_dir / "metrics.jsonl"
    best_mean = -1.0
    t_start = time.perf_counter()

    for step in range(1, args.steps + 1):
        net.train()
        optimizer.zero_grad(set_to_none=True)
        qw = current_q_weight(step, args.q_ramp_start, args.q_ramp_len, args.q_loss_weight)
        pos_weights = 1.0 + (qw - 1.0) * q_mask
        pos_weights = pos_weights / pos_weights.mean()

        loss_val = 0.0
        for _ in range(args.grad_accum):
            seq = sample_training_batch(args.batch_size, tier_weights, heldout_set, rng, device, spec)
            inp = seq[:, :-1]
            tgt = seq[:, 1:]
            with autocast_ctx():
                logits = net(inp)
                trace_logits = logits[:, spec.prompt_len - 1 :, :]
                trace_tgt = tgt[:, spec.prompt_len - 1 :]
                per_tok = F.cross_entropy(
                    trace_logits.reshape(-1, trace_logits.shape[-1]),
                    trace_tgt.reshape(-1),
                    reduction="none",
                ).view_as(trace_tgt)
                loss = (per_tok * pos_weights.unsqueeze(0)).mean() / args.grad_accum
            scaler.scale(loss).backward()
            loss_val += loss.item()

        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        scaler.step(optimizer)
        scaler.update()
        scheduler.step()

        do_eval = (step % args.eval_every == 0) or (step == args.steps)
        do_log = do_eval or (step % 200 == 0) or (step == 1)
        if do_log:
            rec: dict = {
                "step": step,
                "loss": round(loss_val, 5),
                "lr": round(scheduler.get_last_lr()[0], 7),
                "q_weight": round(qw, 2),
                "elapsed_s": round(time.perf_counter() - t_start, 1),
            }
            if do_eval:
                eval_res = evaluate_heldout(
                    net,
                    heldout,
                    cases_per_tier=args.eval_cases,
                    batch_size=min(64, args.eval_cases),
                    seed=args.seed + 10000 + step,
                    device=device,
                    autocast_ctx=autocast_ctx,
                    spec=spec,
                )
                mean_acc = sum(v["acc"] for v in eval_res.values()) / 4.0
                rec["eval"] = eval_res
                rec["t1_t4_mean_acc"] = round(mean_acc, 4)
                print(
                    f"[step {step:5d}] loss={rec['loss']:.4f} qw={qw:.1f} | "
                    + " ".join(f"{k.upper()}={v['acc']*100:.1f}%" for k, v in eval_res.items())
                    + f" | mean={mean_acc*100:.1f}% ({rec['elapsed_s']}s)"
                )
                if mean_acc >= best_mean:
                    best_mean = mean_acc
                    export_submission(out_dir, net, rec, cli_args)
            else:
                print(
                    f"[step {step:5d}] loss={rec['loss']:.4f} lr={rec['lr']:.6f} qw={qw:.1f} ({rec['elapsed_s']}s)"
                )
            with log_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(rec) + "\n")

    # Random-weight anti-cheat verification (pure random operands)
    rand_net = HexModDecoder(cfg, spec=spec).to(device)
    rand_res = evaluate_heldout(
        rand_net,
        heldout,
        cases_per_tier=20,
        batch_size=20,
        seed=99999,
        device=device,
        autocast_ctx=autocast_ctx,
        spec=spec,
        include_edge_cases=False,
    )
    summary = {
        "best_t1_t4_mean_acc": round(best_mean, 4),
        "random_weight_control": rand_res,
        "total_seconds": round(time.perf_counter() - t_start, 1),
        "params": net.count_parameters(),
        "model_config": net.config_dict(),
        "trace_spec": asdict(spec),
        "cli_args": cli_args,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("Done! Summary:", json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
