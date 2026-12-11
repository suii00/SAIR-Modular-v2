# Experiment Log

| Exp | Tag | Architecture / Settings | Steps | T1 | T2 | T3 | T4 | T1-T4 Mean | Notes / Takeaways |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `exp01` | `exp01-rope-only` | RoPE-only + RMSNorm + SwiGLU, `q_weight=8.0` from step 0 | 15,000 | 100.0% | 10.0% | 4.0% | 4.0% | 29.5% | RoPE alone struggled with long-range digit alignment; early 8x quotient weighting slowed convergence. |
| `exp02` | `exp02-v2.1` | `StructuredArithmeticEmbedding` (pos + 24-digit Abacus + 8 `FieldRole`) + Pre-LN SwiGLU, 2-stage `q_weight` (`1.0 -> 8.0` at step 10k) | 15,000 | 100.0% | 62.0% | 76.0% | 70.0% | 77.0% | `diagnose.py` (50 held-out cases/tier): 0 errors on `S2_u` and `S2_v`; 43/46 errors are quotient off-by-1. Estimated T1-T10 score: 30.8%. |
