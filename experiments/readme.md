# Experiment Log

| Exp | Tag | Architecture / Settings | Steps | Final Loss | T1 | T2 | T3 | T4 | T1–T4 Mean | Notes / Takeaways |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `exp01` | `exp01-rope-only` | RoPE-only + RMSNorm + SwiGLU, `q_weight=8.0` from step 0 | 15,000 | 0.1509 | 100.0% | 10.0% | 4.0% | 4.0% | 29.5% | RoPE alone struggled with long-range digit-place alignment (300–900 tokens); early 8x quotient weighting also slowed convergence. |