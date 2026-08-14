import argparse
import json
import sys
from pathlib import Path
import numpy as np
import pybullet as p

root_dir = str(Path(__file__).parent.parent)
if root_dir not in sys.path:
    sys.path.append(root_dir)

from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from langnav.env import HuskyTerrainEnv

RESULTS_DIR = Path(root_dir) / "results"

def load_policy(model_path, vecnorm_path, render_mode = None):
    enviroment = DummyVecEnv([lambda: HuskyTerrainEnv(render_mode=render_mode)])
    enviroment = VecNormalize.load(str(vecnorm_path), enviroment)

    enviroment.training = False
    enviroment.norm_reward = False

    model = PPO.load(str(model_path), device="auto")

    return model, enviroment
def _robot_position(enviroment):
    husky_id = enviroment.get_attr("husky_id")[0]
    client = enviroment.get_attr("client")[0]
    position, _= p.getBasePositionAndOrientation(husky_id, physicsClientId=client)
    return np.array([position[0], position[1]], dtype=np.float64)

def _goal_position(enviroment):
    goal = enviroment.get_attr("goal_position")[0]
    return np.array([goal[0], goal[1]], dtype=np.float64)


def evaluation(model, enviroment, num_episodes = 100, seed_offset = 0, verbose = True):

    metrics = []

    for episode in range(num_episodes):
        enviroment.seed(seed_offset + episode)
        observation_vector = enviroment.reset()
        goal_vector = _goal_position(enviroment)
        inital_position = _robot_position(enviroment)
        shortest_distance = float(np.linalg.norm(goal_vector - inital_position))
        previous_position = inital_position.copy()
        path_distance = 0.0
        path_points = [inital_position.copy()]
        acc_reward = 0.0
        steps = 0

        reached = tipped = timeout = False
        finished = False

        while not finished:
            action, _ = model.predict(observation_vector, deterministic=True)
            observation_vector, reward, status, info = enviroment.step(action)
            acc_reward += float(reward[0])
            steps += 1

            current_position = _robot_position(enviroment)
            path_points.append(current_position.copy())
            path_distance += float(np.linalg.norm(current_position - previous_position))

            previous_position = current_position

            finished = bool(status[0])
            if finished:
                actual_info = info[0]
                reached = actual_info.get("reached", False)
                tipped = actual_info.get("tipped", False)
                timeout = not (reached or tipped)
        if reached and path_distance > 1e-6:
            efficency = (shortest_distance/path_distance)
        else:
            efficency = 0.0

        metrics.append({"episode": episode,
                        "reached": reached,
                        "tipped": tipped,
                        "timeout": timeout,
                        "steps": steps,
                        "raw_reward": acc_reward,
                        "straight_dist": shortest_distance,
                        "path_dist": path_distance,
                        "efficiency": efficency,
                        "path": [pt.tolist() for pt in path_points],
                        "goal": goal_vector.tolist()})

        if verbose and (episode + 1) % 10 == 0:
            so_far = sum(r["reached"] for r in metrics) / len(metrics)
            print(f"  episode {episode + 1:>4}/{num_episodes}  running success: {so_far:.1%}")

    return metrics

def calculate_metrics(records):
    n = len(records)
    n_reached, n_tipped, n_timeout = 0, 0, 0

    for record in records:
        if record["reached"]:
            n_reached += 1
        if record["tipped"]:
            n_tipped += 1
        if record["timeout"]:
            n_timeout += 1

    success_rate = n_reached / n if n else 0.0
    se = float(np.sqrt(success_rate * (1.0 - success_rate) / n)) if n else 0.0
    ci_low = max(0.0, success_rate - 1.96 * se)
    ci_high = min(1.0, success_rate + 1.96 * se)

    effs = [r["efficiency"] for r in records if r["reached"]]
    eff_mean = float(np.mean(effs)) if effs else float("nan")
    eff_sd = float(np.std(effs, ddof=1)) if len(effs) > 1 else float("nan")

    succ_steps = [r["steps"] for r in records if r["reached"]]
    steps_mean = float(np.mean(succ_steps)) if succ_steps else float("nan")
    steps_sd = float(np.std(succ_steps, ddof=1)) if len(succ_steps) > 1 else float("nan")

    rewards = [r["raw_reward"] for r in records]
    rew_mean = float(np.mean(rewards)) if rewards else float("nan")
    rew_sd = float(np.std(rewards, ddof=1)) if len(rewards) > 1 else float("nan")

    return {
        "n_episodes": n,
        "success_rate": success_rate,
        "success_se": se,
        "success_ci_low": ci_low,
        "success_ci_high": ci_high,
        "tip_rate": n_tipped / n if n else 0.0,
        "timeout_rate": n_timeout / n if n else 0.0,
        "n_reached": n_reached,
        "n_tipped": n_tipped,
        "n_timeout": n_timeout,
        "efficiency_mean": eff_mean,
        "efficiency_sd": eff_sd,
        "steps_mean": steps_mean,
        "steps_sd": steps_sd,
        "reward_mean": rew_mean,
        "reward_sd": rew_sd,
    }

def format_metrics(m):
    """Render the metrics dict as a markdown table for results/metrics.md."""
    lines = [
        "# LangNav — Evaluation Results",
        "",
        f"Evaluated over **{m['n_episodes']} episodes**, deterministic policy, "
        "randomly sampled goals.",
        "",
        "| Metric | Value |",
        "|---|---|",
        f"| Success rate | **{m['success_rate']:.1%}** "
        f"(95% CI [{m['success_ci_low']:.1%}, {m['success_ci_high']:.1%}]) |",
        f"| Tip-over rate | {m['tip_rate']:.1%} ({m['n_tipped']}/{m['n_episodes']}) |",
        f"| Timeout rate | {m['timeout_rate']:.1%} ({m['n_timeout']}/{m['n_episodes']}) |",
        f"| Path efficiency | {m['efficiency_mean']:.1%} ± {m['efficiency_sd']:.1%} "
        f"(mean ± SD, successes only, n={m['n_reached']}) |",
        f"| Steps to goal | {m['steps_mean']:.0f} ± {m['steps_sd']:.0f} "
        "(mean ± SD, successes only) |",
        f"| Raw episode reward | {m['reward_mean']:.2f} ± {m['reward_sd']:.2f} "
        "(mean ± SD, all episodes) |",
        "",
        "**Limitation:** terrain is not held out — training and evaluation use the "
        "same Gale Crater patch. Goal positions are randomly sampled and therefore "
        "unseen. Results are from a single training seed.",
    ]
    return "\n".join(lines)


def record_video(model_path, vecnorm_path, video_path, n_episodes=50,
                 width=960, height=720, fps=30):
    import cv2
    from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

    raw_env = HuskyTerrainEnv(render_mode="human")
    vec = VecNormalize.load(str(vecnorm_path), DummyVecEnv([lambda: HuskyTerrainEnv()]))
    model = PPO.load(str(model_path), device="auto")

    out_path = Path(video_path)
    out_path.parent.mkdir(exist_ok=True, parents=True)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    outcomes = []

    for ep in range(n_episodes):
        obs, _ = raw_env.reset(seed=700000 + ep)

        # Read the client AFTER reset — this is where p.connect() happens
        client = raw_env.client

        done = False
        reached = tipped = False
        writer = cv2.VideoWriter(str(out_path / f"episode_{ep:02d}.mp4"), fourcc, fps, (width, height))

        while not done:
            norm_obs = vec.normalize_obs(obs)
            action, _ = model.predict(norm_obs, deterministic=True)
            obs, reward, terminated, truncated, info = raw_env.step(action)
            done = terminated or truncated

            position, _ = p.getBasePositionAndOrientation(
                raw_env.husky_id, physicsClientId=client)

            view = p.computeViewMatrixFromYawPitchRoll(
                cameraTargetPosition=[position[0], position[1], position[2]],
                distance=12.0, yaw=50.0, pitch=-35.0, roll=0.0,
                upAxisIndex=2, physicsClientId=client)
            proj = p.computeProjectionMatrixFOV(
                fov=60.0, aspect=width / height, nearVal=0.1, farVal=100.0,
                physicsClientId=client)
            _, _, rgb, _, _ = p.getCameraImage(
                width=width, height=height, viewMatrix=view,
                projectionMatrix=proj, renderer=p.ER_BULLET_HARDWARE_OPENGL,
                physicsClientId=client)

            frame = np.reshape(np.array(rgb, dtype=np.uint8), (height, width, 4))[:, :, :3]

            # after building `frame`, before writer.write()
            bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)

            dist = np.linalg.norm(np.array(raw_env.goal_position) - np.array(position[:2]))
            cv2.putText(bgr, f"Episode {ep}  |  dist to goal: {dist:.2f} m",
                        (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
            if done:
                reached = bool(info.get("reached", False))
                tipped = bool(info.get("tipped", False))

            if done:
                label = "GOAL REACHED" if reached else ("TIPPED OVER" if tipped else "TIMEOUT")
                color = (0, 255, 0) if reached else (0, 0, 255)
                # hold the final frame for ~1.5s so the result is readable
                cv2.putText(bgr, label, (20, 90), cv2.FONT_HERSHEY_SIMPLEX, 1.4, color, 3)
                for _ in range(int(fps * 1.5)):
                    writer.write(bgr)

            writer.write(bgr)


        outcomes.append("REACHED" if reached else ("TIPPED" if tipped else "TIMEOUT"))
        print(f"  demo episode {ep + 1}: {outcomes[-1]}")
        writer.release()
        import os
        os.rename(str(out_path / f"episode_{ep:02d}.mp4"), str(out_path / f"episode_{ep:02d}_{reached}.mp4"))


    raw_env.close()
    print(f"\nVideo saved to {out_path}\nOutcomes: {outcomes}")
    return outcomes

def plot_training_curve(npz_path, out_path):
    """Success rate vs training step, from EvalCallback's evaluations.npz.
    This is the strongest single figure in the paper: 0% -> peak."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    data = np.load(str(npz_path))
    timesteps = data["timesteps"]
    success_rate = data["successes"].mean(axis=1)

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(timesteps, success_rate * 100, linewidth=1.4)
    peak_i = int(np.argmax(success_rate))
    ax.scatter([timesteps[peak_i]], [success_rate[peak_i] * 100], zorder=5, s=40)
    ax.annotate(f"peak {success_rate[peak_i]:.0%}",
                xy=(timesteps[peak_i], success_rate[peak_i] * 100),
                xytext=(8, -14), textcoords="offset points", fontsize=9)
    ax.set_xlabel("Training timesteps")
    ax.set_ylabel("Held-out success rate (%)")
    ax.set_title("LangNav — goal-reach success during training")
    ax.set_ylim(-2, 102)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(str(out_path), dpi=200)
    plt.close(fig)
    print(f"Saved {out_path}")

def plot_efficiency_hist(records, out_path):
    """Histogram of path efficiency over successful episodes."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    effs = [r["efficiency"] for r in records if r["reached"]]
    if not effs:
        print("No successful episodes — skipping efficiency histogram.")
        return

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.hist(effs, bins=15, edgecolor="black", alpha=0.8)
    ax.axvline(float(np.mean(effs)), linestyle="--", linewidth=1.5,
               label=f"mean {np.mean(effs):.1%}")
    ax.set_xlabel("Path efficiency (straight-line / driven)")
    ax.set_ylabel("Episodes")
    ax.set_title(f"Path efficiency, successful episodes (n={len(effs)})")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(str(out_path), dpi=200)
    plt.close(fig)
    print(f"Saved {out_path}")

def plot_episode_path(record, out_path):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    path = np.array(record["path"])
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.plot(path[:, 0], path[:, 1], linewidth=1.5, label="Path", zorder=3)
    ax.scatter(*path[0],  marker="o", s=120, facecolors="none",
               edgecolors="green", linewidths=2, label="Start", zorder=4)
    ax.scatter(*path[-1], marker="s", s=100, color="red",
               label="Final pose", zorder=4)
    ax.scatter(*record["goal"], marker="X", s=200, color="purple",
               label="Goal waypoint", zorder=5)

    outcome = ("REACHED" if record["reached"]
               else "TIPPED" if record["tipped"] else "TIMEOUT")
    ax.set_title(f"Episode {record['episode']} — {outcome}  "
                 f"(efficiency {record['efficiency']:.1%})"
                 if record["reached"] else
                 f"Episode {record['episode']} — {outcome}")
    ax.set_xlabel("X (m)"); ax.set_ylabel("Y (m)")
    ax.set_aspect("equal"); ax.grid(alpha=0.3); ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(out_path, dpi=200); plt.close(fig)
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="./checkpoints/best/best_model.zip",
                    help="Path to the checkpoint (use best_model.zip, not final)")
    ap.add_argument("--vecnorm", default="./vecnormalize2.pkl",
                    help="Path to the MATCHING normalization stats")
    ap.add_argument("--n-episodes", type=int, default=100)
    ap.add_argument("--video", action="store_true", help="also record demo.mp4")
    ap.add_argument("--plots", action="store_true", help="also generate figures")
    ap.add_argument("--evaluations-npz", default="./logs/evaluations.npz")
    args = ap.parse_args()

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    print(f"Loading policy from {args.model}")
    print(f"Loading normalization from {args.vecnorm}")
    model, env = load_policy(args.model, args.vecnorm)

    print(f"\nRunning {args.n_episodes} deterministic episodes...")
    records = evaluation(model, env, num_episodes=args.n_episodes)

    # Save raw records so you never have to re-run to recompute a statistic
    records_path = RESULTS_DIR / "eval_records.json"
    with open(records_path, "w") as f:
        json.dump(records, f, indent=2)
    print(f"\nRaw records saved to {records_path}")

    metrics = calculate_metrics(records)
    table = format_metrics(metrics)
    print("\n" + table)

    metrics_path = RESULTS_DIR / "metrics.md"
    with open(metrics_path, "w") as f:
        f.write(table + "\n")
    print(f"\nMetrics saved to {metrics_path}")

    env.close()

    if args.plots:
        npz = Path(args.evaluations_npz)
        if npz.exists():
            plot_training_curve(npz, RESULTS_DIR / "success_rate_curve.png")
        else:
            print(f"(skipping training curve — {npz} not found)")
        plot_efficiency_hist(records, RESULTS_DIR / "efficiency_hist.png")

    if args.video:
        print("\nRecording demo video (GUI mode)...")
        record_video(args.model, args.vecnorm, RESULTS_DIR)


if __name__ == "__main__":
    main()




