# LangNav — Evaluation Results

Evaluated over **400 episodes**, deterministic policy, randomly sampled goals.

| Metric | Value |
|---|---|
| Success rate | **89.8%** (95% CI [86.8%, 92.7%]) |
| Tip-over rate | 8.0% (32/400) |
| Timeout rate | 2.2% (9/400) |
| Path efficiency | 48.9% ± 9.6% (mean ± SD, successes only, n=359) |
| Steps to goal | 209 ± 147 (mean ± SD, successes only) |
| Raw episode reward | 35.41 ± 96.48 (mean ± SD, all episodes) |

**Limitation:** terrain is not held out — training and evaluation use the same Gale Crater patch. Goal positions are randomly sampled and therefore unseen. Results are from a single training seed.
