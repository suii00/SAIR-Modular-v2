---
license: apache-2.0
tags:
  - modular-arithmetic
  - transformer
  - pytorch
---

# SAIR-Modular v2 (`HexModDecoder`)

Independent, clean-room end-to-end neural network for the **SAIR Foundation Modular Arithmetic Challenge**, computing `(a * b) mod p` directly from raw operands `(a, b, p)` across Tiers 1-4.

## Experiments

See [`experiments/readme.md`](experiments/readme.md) for ablation logs and results.

## Acknowledgments & Development Tools

- We thank **MCSC** (`MAC01-T00008`, `MCarreira/recurrent-raw`, commit `f9a757ab5c52d12f0beb6fc76b43a9ff326f327f`) for demonstrating that an end-to-end single-model autoregressive scratchpad architecture satisfies the strict competition compliance standard. All code and weights in `v2` were written and trained independently from scratch.
- Architecture design, clean-room implementation, training/diagnostic scripts, and documentation were developed with assistance from **Gemini 4 Neon**.

## License

Apache License 2.0.
