"""Independent Base-16 Quotient-First Causal Transformer for Modular Multiplication (Tiers 1--4).

Pure inference module for the SAIR Foundation Modular Arithmetic Challenge:
  - Modern decoder-only Transformer: RMSNorm + Rotary Position Embeddings (RoPE) + SwiGLU + SDPA
  - Pre-allocated KVCache for fast greedy autoregressive decoding
  - String-based hexadecimal tokenization (zero `%` or `divmod` operators in this file)
  - Single unconstrained greedy rollout from raw (a, b, p) with fixed-offset readout
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math
import os
from pathlib import Path
from typing import Iterable, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

HEX_ALPHABET = "0123456789abcdef"
HEX_TO_ID = {ch: idx for idx, ch in enumerate(HEX_ALPHABET)}

# Token IDs:
#   0..15  : hexadecimal digits 0..f
#   16..30 : extended Stage-2 quotient values (16..30)
#   31..35 : control tokens
TOK_START = 31
TOK_FIELD_END = 32
TOK_PHASE_END = 33
TOK_STOP = 34
TOK_PAD = 35
VOCAB_SIZE = 36


@dataclass(frozen=True)
class TraceSpec:
    """Fixed-width Base-16 quotient-first Horner trace specification."""

    radix: int = 16
    operand_hex: int = 24     # 96-bit raw operands (covers Tiers 1--4)
    modulus_hex: int = 8      # 32-bit prime modulus (p < 2^32)

    @property
    def prod_hex(self) -> int:
        return self.modulus_hex + 1

    @property
    def sum_hex(self) -> int:
        return self.modulus_hex + 2

    @property
    def acc_hex(self) -> int:
        return self.modulus_hex

    @property
    def max_modulus(self) -> int:
        return self.radix ** self.modulus_hex

    @property
    def max_operand(self) -> int:
        return self.radix ** self.operand_hex

    @property
    def prompt_len(self) -> int:
        return 1 + (self.operand_hex + 1) + (self.operand_hex + 1) + (self.modulus_hex + 1)

    @property
    def stage1_step_len(self) -> int:
        # [q1] + acc(8) + [FIELD_END]
        return 1 + self.acc_hex + 1

    @property
    def stage2_step_len(self) -> int:
        # u(9)+[FIELD_END] + v(10)+[FIELD_END] + [q2] + acc(8)+[FIELD_END]
        return (self.prod_hex + 1) + (self.sum_hex + 1) + 1 + (self.acc_hex + 1)

    @property
    def stage1_total_len(self) -> int:
        return self.operand_hex * self.stage1_step_len

    @property
    def trace_len(self) -> int:
        return self.stage1_total_len + 1 + self.operand_hex * self.stage2_step_len

    @property
    def total_len(self) -> int:
        return self.prompt_len + self.trace_len

    @property
    def answer_offset(self) -> int:
        """Start index (relative to generated trace) of the final Stage-2 residue."""
        last_step_start = self.stage1_total_len + 1 + (self.operand_hex - 1) * self.stage2_step_len
        return last_step_start + (self.prod_hex + 1) + (self.sum_hex + 1) + 1


DEFAULT_SPEC = TraceSpec()


def encode_hex_lsb(value: int, width: int) -> list[int]:
    """Encode non-negative integer as LSB-first hex tokens using pure string formatting."""
    hx = format(value, f"0{width}x")
    if len(hx) > width:
        hx = hx[-width:]
    return [HEX_TO_ID[ch] for ch in reversed(hx)]


def decode_hex_msb_digits(tokens: Sequence[int]) -> list[int]:
    """Decode LSB-first hex tokens into MSB-first base-16 digits without leading zeros."""
    msb = [int(t) if 0 <= int(t) <= 15 else 0 for t in reversed(list(tokens))]
    first_nz = 0
    while first_nz < len(msb) - 1 and msb[first_nz] == 0:
        first_nz += 1
    return msb[first_nz:]


def decode_hex_int(tokens: Sequence[int]) -> int:
    """Decode LSB-first hex tokens into a Python integer."""
    hx = "".join(HEX_ALPHABET[int(t) if 0 <= int(t) <= 15 else 0] for t in reversed(list(tokens)))
    return int(hx, 16)


def make_prompt(a: int, b: int, p: int, spec: TraceSpec = DEFAULT_SPEC) -> list[int]:
    """Build fixed-length prompt token sequence for raw (a, b, p)."""
    return (
        [TOK_START]
        + encode_hex_lsb(a, spec.operand_hex) + [TOK_FIELD_END]
        + encode_hex_lsb(b, spec.operand_hex) + [TOK_FIELD_END]
        + encode_hex_lsb(p, spec.modulus_hex) + [TOK_FIELD_END]
    )


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        norm = torch.rsqrt(x.float().pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (x.float() * norm).to(x.dtype) * self.weight


class RotaryCache(nn.Module):
    """Precomputed sin/cos tables for Rotary Position Embeddings (RoPE)."""

    def __init__(self, head_dim: int, max_len: int, base: float = 10000.0) -> None:
        super().__init__()
        half = head_dim // 2
        inv_freq = 1.0 / (base ** (torch.arange(0, half, dtype=torch.float32) / float(half)))
        positions = torch.arange(max_len, dtype=torch.float32)
        angles = torch.outer(positions, inv_freq)
        self.register_buffer("cos_table", angles.cos()[None, None, :, :], persistent=False)
        self.register_buffer("sin_table", angles.sin()[None, None, :, :], persistent=False)

    def apply(self, x: torch.Tensor, offset: int) -> torch.Tensor:
        seq_len = x.shape[2]
        cos = self.cos_table[:, :, offset : offset + seq_len, :].to(x.dtype)
        sin = self.sin_table[:, :, offset : offset + seq_len, :].to(x.dtype)
        x_even = x[..., 0::2]
        x_odd = x[..., 1::2]
        out_even = x_even * cos - x_odd * sin
        out_odd = x_even * sin + x_odd * cos
        return torch.stack((out_even, out_odd), dim=-1).flatten(-2)


class LayerKVCache:
    """Pre-allocated per-layer key/value buffer for zero-reallocation decoding."""

    def __init__(
        self,
        batch_size: int,
        num_heads: int,
        max_len: int,
        head_dim: int,
        dtype: torch.dtype,
        device: torch.device,
    ) -> None:
        self.k = torch.empty((batch_size, num_heads, max_len, head_dim), dtype=dtype, device=device)
        self.v = torch.empty((batch_size, num_heads, max_len, head_dim), dtype=dtype, device=device)
        self.cursor = 0

    def append(self, k_new: torch.Tensor, v_new: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        step = k_new.shape[2]
        end = self.cursor + step
        self.k[:, :, self.cursor : end, :] = k_new
        self.v[:, :, self.cursor : end, :] = v_new
        self.cursor = end
        return self.k[:, :, :end, :], self.v[:, :, :end, :]


class DecoderLayer(nn.Module):
    """Pre-RMSNorm causal attention + SwiGLU MLP block."""

    def __init__(self, hidden_dim: int, num_heads: int, ffn_dim: int) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = hidden_dim // num_heads
        self.attn_norm = RMSNorm(hidden_dim)
        self.qkv_proj = nn.Linear(hidden_dim, 3 * hidden_dim, bias=False)
        self.out_proj = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.ffn_norm = RMSNorm(hidden_dim)
        self.gate_up_proj = nn.Linear(hidden_dim, 2 * ffn_dim, bias=False)
        self.down_proj = nn.Linear(ffn_dim, hidden_dim, bias=False)

    def forward(
        self,
        x: torch.Tensor,
        rope: RotaryCache,
        offset: int = 0,
        kv_cache: LayerKVCache | None = None,
    ) -> torch.Tensor:
        bsz, seq_len, dim = x.shape
        h = self.attn_norm(x)
        q, k, v = self.qkv_proj(h).split(dim, dim=-1)
        q = q.view(bsz, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        k = k.view(bsz, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        v = v.view(bsz, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        q = rope.apply(q, offset)
        k = rope.apply(k, offset)
        if kv_cache is not None:
            k, v = kv_cache.append(k, v)
        attn_out = F.scaled_dot_product_attention(q, k, v, is_causal=(seq_len > 1))
        attn_out = attn_out.transpose(1, 2).reshape(bsz, seq_len, dim)
        x = x + self.out_proj(attn_out)

        u = self.ffn_norm(x)
        gate, up = self.gate_up_proj(u).chunk(2, dim=-1)
        x = x + self.down_proj(F.silu(gate) * up)
        return x


@dataclass
class DecoderConfig:
    vocab_size: int = VOCAB_SIZE
    hidden_dim: int = 384
    num_heads: int = 8
    num_layers: int = 8
    ffn_dim: int = 768
    max_len: int = DEFAULT_SPEC.total_len
    rope_base: float = 10000.0


class HexModDecoder(nn.Module):
    """Standalone RoPE + SwiGLU Causal Transformer for Base-16 modular arithmetic."""

    def __init__(self, cfg: DecoderConfig | None = None) -> None:
        super().__init__()
        self.cfg = cfg or DecoderConfig()
        self.embed = nn.Embedding(self.cfg.vocab_size, self.cfg.hidden_dim)
        self.rope = RotaryCache(
            head_dim=self.cfg.hidden_dim // self.cfg.num_heads,
            max_len=self.cfg.max_len,
            base=self.cfg.rope_base,
        )
        self.layers = nn.ModuleList(
            [
                DecoderLayer(self.cfg.hidden_dim, self.cfg.num_heads, self.cfg.ffn_dim)
                for _ in range(self.cfg.num_layers)
            ]
        )
        self.final_norm = RMSNorm(self.cfg.hidden_dim)
        self.lm_head = nn.Linear(self.cfg.hidden_dim, self.cfg.vocab_size, bias=False)
        self._init_weights()

    def _init_weights(self) -> None:
        std = 0.02
        residual_std = std / math.sqrt(2.0 * self.cfg.num_layers)
        for name, module in self.named_modules():
            if isinstance(module, nn.Linear):
                s = residual_std if (name.endswith("out_proj") or name.endswith("down_proj")) else std
                nn.init.normal_(module.weight, mean=0.0, std=s)
            elif isinstance(module, nn.Embedding):
                nn.init.normal_(module.weight, mean=0.0, std=std)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        h = self.embed(tokens)
        for layer in self.layers:
            h = layer(h, self.rope, offset=0, kv_cache=None)
        return self.lm_head(self.final_norm(h))

    @torch.no_grad()
    def decode_greedy(self, prompt_tokens: torch.Tensor, num_steps: int) -> torch.Tensor:
        """Single unconstrained greedy rollout with pre-allocated KV cache."""
        bsz, prompt_len = prompt_tokens.shape
        device = prompt_tokens.device
        h = self.embed(prompt_tokens)
        caches = [
            LayerKVCache(
                batch_size=bsz,
                num_heads=self.cfg.num_heads,
                max_len=prompt_len + num_steps,
                head_dim=self.cfg.hidden_dim // self.cfg.num_heads,
                dtype=h.dtype,
                device=device,
            )
            for _ in self.layers
        ]
        for layer, cache in zip(self.layers, caches):
            h = layer(h, self.rope, offset=0, kv_cache=cache)

        out = torch.empty((bsz, num_steps), dtype=torch.long, device=device)
        next_tok = self.lm_head(self.final_norm(h[:, -1:, :])).argmax(dim=-1)
        out[:, 0] = next_tok.squeeze(1)

        pos = prompt_len
        for step_idx in range(1, num_steps):
            h = self.embed(next_tok)
            for layer, cache in zip(self.layers, caches):
                h = layer(h, self.rope, offset=pos, kv_cache=cache)
            next_tok = self.lm_head(self.final_norm(h[:, -1:, :])).argmax(dim=-1)
            out[:, step_idx] = next_tok.squeeze(1)
            pos += 1
        return out

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def config_dict(self) -> dict:
        return asdict(self.cfg)


try:
    from modchallenge.interface.base_model import ModularMultiplicationModel
except ImportError:
    class ModularMultiplicationModel:  # type: ignore[no-redef]
        pass


class HexModularModel(ModularMultiplicationModel):
    """SAIR competition entry point: raw (a, b, p) -> single greedy rollout -> base-16 digits."""

    def __init__(self) -> None:
        self.net: HexModDecoder | None = None
        self.device: torch.device | None = None
        self.spec: TraceSpec = DEFAULT_SPEC

    def load(self, model_dir: str) -> None:
        if os.environ.get("MODCH_FORCE_CPU") == "1":
            self.device = torch.device("cpu")
        elif torch.cuda.is_available():
            self.device = torch.device("cuda")
        elif torch.backends.mps.is_available():
            self.device = torch.device("mps")
        else:
            self.device = torch.device("cpu")

        payload = torch.load(
            Path(model_dir) / "weights.pt",
            map_location=self.device,
            weights_only=True,
        )
        cfg = DecoderConfig(**payload.get("model_config", {}))
        self.net = HexModDecoder(cfg).to(self.device)
        self.net.load_state_dict(payload["state_dict"])
        self.net.eval()

    def preprocess_a(self, a: str) -> str:
        return a

    def preprocess_b(self, b: str) -> str:
        return b

    def preprocess_p(self, p: str) -> str:
        return p

    @torch.no_grad()
    def predict_digits(self, a_enc: str, b_enc: str, p_enc: str) -> list[int]:
        return self.predict_digits_batch([(a_enc, b_enc, p_enc)])[0]

    @torch.no_grad()
    def predict_digits_batch(self, inputs: Iterable[tuple[str, str, str]]) -> list[list[int]]:
        assert self.net is not None and self.device is not None
        items = list(inputs)
        answers: list[list[int]] = [[0] for _ in items]
        valid_indices: list[int] = []
        valid_prompts: list[list[int]] = []

        for idx, (a_raw, b_raw, p_raw) in enumerate(items):
            a_val, b_val, p_val = int(a_raw), int(b_raw), int(p_raw)
            in_domain = (
                2 <= p_val < self.spec.max_modulus
                and 0 <= a_val < self.spec.max_operand
                and 0 <= b_val < self.spec.max_operand
            )
            if in_domain:
                valid_indices.append(idx)
                valid_prompts.append(make_prompt(a_val, b_val, p_val, self.spec))

        if valid_prompts:
            prompt_tensor = torch.tensor(valid_prompts, dtype=torch.long, device=self.device)
            generated = self.net.decode_greedy(prompt_tensor, self.spec.trace_len).cpu().tolist()
            start = self.spec.answer_offset
            end = start + self.spec.acc_hex
            for row_idx, batch_idx in enumerate(valid_indices):
                answers[batch_idx] = decode_hex_msb_digits(generated[row_idx][start:end])

        return answers

    def max_batch_size(self) -> int:
        return 128
