# LangNav

A PPO policy that drives a Clearpath Husky A200 to a goal across Mars-like terrain in PyBullet.

The long-term aim is language-guided navigation for several robots. Today the repository contains the single-robot navigation layer only.

| Component | Status |
|---|---|
| Gymnasium environment (Husky, Gale Crater mesh, Mars gravity) | Built |
| PPO training with Stable-Baselines3 | Built |
| Evaluation script with confidence intervals, plots and video | Built |
| CLIP-based terrain perception | Planned |
| LLM task planner | Planned |
| Multi-robot execution | Planned |

## How it works

```mermaid
flowchart LR
    O["Observation (37 values)"] --> P["PPO policy (256 x 256 MLP)"]
    P --> A["4 wheel speeds"]
    A --> S["PyBullet: 8 physics steps"]
    S --> O
    S --> R["Reward and termination"]
```

**Observation (37):** linear and angular velocity, orientation quaternion, wheel contacts, goal position in the robot frame, distance to goal, a 4 x 4 height patch around the robot, and the previous action.

**Action (4):** one target speed per wheel, scaled to ±9 rad/s, with a 10 N·m torque limit. Placeholder masses in the PyBullet Husky model are overridden.

**Reward:** progress toward the goal, a small survival bonus, penalties for roll, pitch and sudden action changes, +2 for reaching the goal and -5 for tipping over.

**Episode end:** within 0.5 m of the goal (success), roll or pitch above 40° (tipped), or 2000 steps (timeout).

**Training:** 2 million timesteps, 8 parallel environments, observation and reward normalization, seed 42.

## Results

400 episodes, deterministic policy, random goals ([full table](results/metrics.md)):

| Metric | Value |
|---|---|
| Success rate | **81.5%** (95% CI 77.7% to 85.3%) |
| Tip-over rate | 14.8% (59 of 400) |
| Timeout rate | 3.8% (15 of 400) |
| Path efficiency, successful episodes | 45.0% ± 10.7% |

![Path efficiency of successful episodes](results/efficiency_hist.png)

## Limitations

- Training and evaluation use the same terrain patch, so there is no held-out terrain.
- Results come from one training seed.
- The committed training curve predates the robot mass and torque corrections. Retraining on the corrected robot is still to be done.

## Setup

```bash
git clone https://github.com/Dope-Ahmad/langnav.git
cd langnav
python -m venv venv
venv\Scripts\activate        # Windows; on Linux or macOS: source venv/bin/activate
pip install -r requirements.txt
```

## Usage

Train (logs to Weights & Biases; set `WANDB_MODE=offline` to train without an account):

```bash
python scripts/train.py
```

Evaluate the best checkpoint. Trained weights are not included, so train first:

```bash
python scripts/evaluate.py --n-episodes 100 --plots
```

Add `--video` to record one video per episode. Results are written to `results/`.

## Project layout

```
langnav/env.py        environment, observation, reward, termination
scripts/train.py      PPO training
scripts/evaluate.py   evaluation, plots, video
assets/               terrain mesh
```

## Next steps

1. Retrain on the corrected robot.
2. Evaluate over several seeds and on unseen terrain.
3. Add CLIP terrain labels, then the language planner.

## Credits

Terrain mesh: Mars Gale Crater Patch 1 by jasmeetsingh, from Gazebo Fuel.
