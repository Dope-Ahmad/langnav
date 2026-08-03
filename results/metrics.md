# LangNav — Evaluation Results

Evaluated over **100 episodes**, deterministic policy, randomly sampled goals.

| Metric | Value |
|---|---|
| Success rate | **66.0%** (95% CI [56.7%, 75.3%]) |
| Tip-over rate | 34.0% (34/100) |
| Timeout rate | 0.0% (0/100) |
| Path efficiency | 32.8% ± 24.5% (mean ± SD, successes only, n=66) |
| Steps to goal | 162 ± 81 (mean ± SD, successes only) |
| Raw episode reward | 55.15 ± 31.29 (mean ± SD, all episodes) |

**Limitation:** terrain is not held out — training and evaluation use the same Gale Crater patch. Goal positions are randomly sampled and therefore unseen. Results are from a single training seed.
