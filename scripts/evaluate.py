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
        shortest_distance = float(np.linglg.norm(goal_vector - inital_position))
        previous_position = inital_position.copy()
        path_distance = 0.0
        acc_reward = 0.0
        steps = 0

        reached = tipped = timeout = False
        finished = False

        while not finished:
            action, _ = model.predict(observation_vector, deterministic=True)
            observation, reward, status, info = enviroment.step(action)
            acc_reward += float(reward)
            steps += 1

            current_position = _robot_position(enviroment)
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
                        "efficiency": efficency})

        if verbose and (episode + 1) % 10 == 0:
            so_far = sum(r["reached"] for r in metrics) / len(metrics)
            print(f"  episode {episode + 1:>4}/{num_episodes}  running success: {so_far:.1%}")

    return metrics
