# LangNav — Evaluation Results

Evaluated over **100 episodes**, deterministic policy, randomly sampled goals.

| Metric | Value |
|---|---|
| Success rate | **85.0%** (95% CI [78.0%, 92.0%]) |
| Tip-over rate | 14.0% (14/100) |
| Timeout rate | 1.0% (1/100) |
| Path efficiency | 48.1% ± 9.2% (mean ± SD, successes only, n=85) |
| Steps to goal | 228 ± 120 (mean ± SD, successes only) |
| Raw episode reward | 47.30 ± 53.33 (mean ± SD, all episodes) |

**Limitation:** terrain is not held out — training and evaluation use the same Gale Crater patch. Goal positions are randomly sampled and therefore unseen. Results are from a single training seed.
