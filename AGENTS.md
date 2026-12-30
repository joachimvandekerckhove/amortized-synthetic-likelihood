# AI Coding Agent Instructions (`AGENTS.md`)

This repository provides self-contained instructions and guardrails for AI coding agents reproducing the paper's analyses or extending the amortized synthetic likelihood (ASL) framework to new generative models.

## Quick Entry Points (from repository root)

- `make preflight` — Run the full `pytest` suite (`tests/` and `scripts/vpw08/tests/`).
- `make replay-paper` — Regenerate all manuscript figures directly from committed summary artifacts (`results/`), without neural network training or MCMC.
- `make smoke-jags` — Verify ONNX Runtime C++ SDK setup and active JAGS synthetic-likelihood parity (`models/*.jnnx`).

## Detailed Agent Prompts & Workflows

See [`agent/README.md`](agent/README.md) for an overview of the agent prompt files:

1. **Reproducing existing models (`ddm3`, `ddm4`, `ddm4a`, `ddmcollapsesig`, `dw`, `vpw08`)**:
   - Follow [`agent/REPRODUCE.md`](agent/REPRODUCE.md) for environment setup, pipeline execution (`generate-data` -> `train-emulator` -> `wire-to-jags` -> `confirm-recovery`), and automated quality-assurance gates.
2. **Extending the framework to a new generative model**:
   - Follow [`agent/EXTEND.md`](agent/EXTEND.md) for step-by-step instructions on specifying a new simulator and summary statistics, registering the model in `models/catalog.py`, verifying mutual-information and $R^2$ gates, compiling the JNNX module for JAGS, and validating parameter recovery.
