# Experiment Log

| Exp | Tag | Architecture / Settings | Steps | Official Harness (T1 / T2 / T3 / T4) | Overall (T1-T10) | Highest >=90% | Notes |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| `exp01` | `exp01-rope-only` | RoPE-only + RMSNorm + SwiGLU, `q_weight=8.0` from step 0 | 15,000 | (held-out: 100 / 10 / 4 / 4) | - | - | RoPE alone struggled with long-range digit alignment; early 8x quotient weighting slowed convergence. |
| `exp02` | `exp02-v2.1` | `StructuredArithmeticEmbedding` (pos + 24-digit Abacus + 8 `FieldRole`) + Pre-LN SwiGLU, 2-stage `q_weight` (`1.0 -> 8.0` at 10k) | 15,000 | 100% / 92% / 88% / 78% | **37.00%** | 2 | HF `e55efc0`, 38.1s, deterministic. |
| `exp03` | `exp03-v2.2` | Warm-start from `exp02`, `lr=2e-4`, `q_weight=10.0`, `tier_weights=0.05,0.20,0.30,0.45` | +15,000 | **100% / 96% / 90% / 84%** | **38.20%** | **3** | HF `b8caded`, 38.0s, deterministic, best held-out mean 86.5%. |
