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

**Action (4):** one target speed per wheel, scaled to ±10 rad/s.

**Reward:** progress toward the goal, a small survival bonus, penalties for roll, pitch and sudden action changes, +2 for reaching the goal and -5 for tipping over.

**Episode end:** within 0.5 m of the goal (success), roll above 25° or pitch above 35° (tipped), or 1000 steps (timeout).

**Training:** 2 million timesteps, 8 parallel environments, observation and reward normalization, seed 42.

## Results

100 episodes, deterministic policy, random goals, using the settings in this repository:

| Metric | Value |
|---|---|
| Success rate | **66%** (95% CI about 57% to 75%) |
| Tip-over rate | 34% |
| Timeout rate | 0% |
| Path efficiency, successful episodes | about 50% |

**Sensitivity to the success criteria.** In a separate 400-episode run with the tip-over limit raised to about 85° and the step limit doubled, success was 89.8%. That run changes what counts as failure, so it is not comparable with the 66% above, and those settings are not in this repository.

## Limitations

- Training and evaluation use the same terrain patch, so there is no held-out terrain.
- Results come from one training seed.
- The PyBullet Husky model includes links with placeholder mass, which makes the simulated robot heavier than it should be.
- The wheel torque limit (30 N·m) is high enough to lift the front wheels in Mars gravity.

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

Add `--video` to record a demo. Results are written to `results/`.

## Project layout

```
langnav/env.py        environment, observation, reward, termination
scripts/train.py      PPO training
scripts/evaluate.py   evaluation, plots, video
assets/               terrain mesh
```

## Next steps

1. Correct the robot's mass and torque limit, then retrain.
2. Evaluate over several seeds and on unseen terrain.
3. Add CLIP terrain labels, then the language planner.

## Credits

Terrain mesh: Mars Gale Crater Patch 1 by jasmeetsingh, from Gazebo Fuel.
