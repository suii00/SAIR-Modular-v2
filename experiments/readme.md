# Experiment Log

| Exp | Tag | Architecture / Settings | Steps | Official Harness (T1 / T2 / T3 / T4 / T5) | Overall (T1-T10) | Highest >=90% | Inference | Notes |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| `exp01` | `exp01-rope-only` | RoPE-only + RMSNorm + SwiGLU, `q_weight=8.0` from step 0 | 15,000 | (held-out: 100 / 10 / 4 / 4 / -) | - | - | - | RoPE alone struggled with long-range digit alignment; early 8x quotient weighting slowed convergence. |
| `exp02` | `exp02-v2.1` | `StructuredArithmeticEmbedding` + Pre-LN SwiGLU (T1-T4), 2-stage `q_weight` (`1.0 -> 8.0` at 10k) | 15,000 | 100% / 92% / 88% / 78% / 2% | **37.00%** | 2 | 38.1s | HF `e55efc0`, deterministic. |
| `exp03` | `exp03-v2.2` | Warm-start from `exp02`, `lr=2e-4`, `q_weight=10.0`, `tier_weights=0.05,0.20,0.30,0.45` | +15,000 | 100% / 96% / 90% / 84% / 2% | **38.20%** | **3** | 38.0s | HF `b8caded`, deterministic, best held-out mean 86.5%. |
| `exp04` | `exp04-v3` | Scaled to T1-T5 (`operand_hex=32`, `modulus_hex=16`, `total_len=2421`, 12.78M params), `q_weight` (`1.0 -> 8.0` at 13k) | 20,000 | **100% / 87% / 80% / 73% / 80%** | **43.00%** | 1 | 243.5s | HF `894658c`, deterministic, T0=30%, random-weight control 0.0% across T1-T5. |
