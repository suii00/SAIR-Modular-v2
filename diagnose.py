"""Per-tier, per-prime, and first-error field diagnostic for SAIR-Modular v3 (Tiers 1--5)."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import random
import torch

from model import (
    DEFAULT_SPEC,
    DecoderConfig,
    HexModDecoder,
    TraceSpec,
    decode_hex_int,
    make_prompt,
)
from train import TIER_SPECS, build_training_sequence, make_heldout_primes


def trace_field_name(pos: int, spec: TraceSpec = DEFAULT_SPEC) -> str:
    if pos < spec.stage1_total_len:
        off = pos % spec.stage1_step_len
        if off == 0:
            return "S1_q"
        return "S1_rem" if off <= spec.acc_hex else "S1_sep"
    if pos == spec.stage1_total_len:
        return "PHASE_END"
    off = (pos - spec.stage1_total_len - 1) % spec.stage2_step_len
    if off < spec.prod_hex:
        return "S2_u"
    if off == spec.prod_hex:
        return "S2_sep"
    off -= spec.prod_hex + 1
    if off < spec.sum_hex:
        return "S2_v"
    if off == spec.sum_hex:
        return "S2_sep"
    off -= spec.sum_hex + 1
    if off == 0:
        return "S2_q"
    return "S2_rem" if off <= spec.acc_hex else "S2_sep"


@torch.no_grad()
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=str, default="./runs/sair_v3/submission/weights.pt")
    ap.add_argument("--cases-per-tier", type=int, default=40)
    args = ap.parse_args()

    spec = DEFAULT_SPEC
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    payload = torch.load(args.ckpt, map_location=device, weights_only=True)
    cfg = DecoderConfig(**payload.get("model_config", {}))
    net = HexModDecoder(cfg, spec=spec).to(device)
    net.load_state_dict(payload["state_dict"])
    net.eval()

    heldout = make_heldout_primes(seed=2026)
    rng = random.Random(20260)
    ans_start = spec.answer_offset
    ans_end = ans_start + spec.acc_hex

    for tier in (1, 2, 3, 4, 5):
        tspec = TIER_SPECS[tier]
        primes = heldout[tier]
        cases = [
            (rng.getrandbits(tspec["op_bits"]), rng.getrandbits(tspec["op_bits"]), primes[i % len(primes)])
            for i in range(args.cases_per_tier)
        ]
        pt = torch.tensor([make_prompt(a, b, p, spec) for a, b, p in cases], dtype=torch.long, device=device)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            gens = net.decode_greedy(pt, spec.trace_len).cpu().tolist()

        exact = 0
        first_err = Counter()
        q_off1 = 0
        q_errs = 0
        per_prime = defaultdict(lambda: [0, 0])

        for (a, b, p), gen in zip(cases, gens):
            gold = build_training_sequence(a, b, p, spec)[spec.prompt_len :]
            ok = decode_hex_int(gen[ans_start:ans_end]) == (a * b) % p
            exact += int(ok)
            per_prime[p][0] += int(ok)
            per_prime[p][1] += 1
            if not ok:
                for pos, (g_tok, t_tok) in enumerate(zip(gen, gold)):
                    if g_tok != t_tok:
                        lbl = trace_field_name(pos, spec)
                        first_err[lbl] += 1
                        if lbl in ("S1_q", "S2_q"):
                            q_errs += 1
                            if abs(g_tok - t_tok) == 1:
                                q_off1 += 1
                        break

        print(f"\n=== Tier {tier}: {exact}/{args.cases_per_tier} ({exact/args.cases_per_tier*100:.1f}%) ===")
        print("  Per-prime acc:", {p: f"{c}/{n}" for p, (c, n) in per_prime.items()})
        print("  First-error field:", dict(first_err.most_common()))
        if q_errs:
            print(f"  Quotient off-by-1: {q_off1}/{q_errs}")


if __name__ == "__main__":
    main()
