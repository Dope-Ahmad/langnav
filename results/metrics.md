# LangNav — Evaluation Results

Evaluated over **400 episodes**, deterministic policy, randomly sampled goals.

| Metric | Value |
|---|---|
| Success rate | **81.5%** (95% CI [77.7%, 85.3%]) |
| Tip-over rate | 14.8% (59/400) |
| Timeout rate | 3.8% (15/400) |
| Path efficiency | 45.0% ± 10.7% (mean ± SD, successes only, n=326) |
| Steps to goal | 278 ± 210 (mean ± SD, successes only) |
| Raw episode reward | 35.12 ± 72.66 (mean ± SD, all episodes) |

**Limitation:** terrain is not held out — training and evaluation use the same Gale Crater patch. Goal positions are randomly sampled and therefore unseen. Results are from a single training seed.
