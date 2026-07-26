import wandb
from wandb.integration.sb3 import WandbCallback
from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import SubprocVecEnv, VecNormalize
from stable_baselines3.common.callbacks import CheckpointCallback, EvalCallback
import sys
from pathlib import Path
root_dir = str(Path(__file__).parent.parent)
if root_dir not in sys.path:
    sys.path.append(root_dir)

from langnav.env import HuskyTerrainEnv

def main(total_timestamps = 2_000_000, num_of_enviroments = 8, name= 'ppo-langnav'):
    run = wandb.init(project='langnav', name=name, sync_tensorboard=True)
    enviroment = make_vec_env(HuskyTerrainEnv, n_envs=num_of_enviroments, vec_env_cls= SubprocVecEnv)
    enviroment = VecNormalize(enviroment, norm_obs=True, norm_reward=True, clip_obs=10.0)
    eval_env = make_vec_env(HuskyTerrainEnv, n_envs=1, vec_env_cls=SubprocVecEnv)
    eval_env = VecNormalize(eval_env, norm_obs=True, norm_reward=False, training=False)

    model = PPO(
        "MlpPolicy", enviroment,
        learning_rate=3e-4, n_steps=2048, batch_size=64, n_epochs=10,
        gamma=0.99, gae_lambda=0.95, clip_range=0.2,
        ent_coef=0.01, vf_coef=0.5, max_grad_norm=0.5,
        policy_kwargs=dict(net_arch=[256, 256]),
        verbose=1, seed=42, device="auto",
    )

    eval_callback = EvalCallback(
        eval_env,
        n_eval_episodes=20,  # run 20 episodes each evaluation
        eval_freq=max(25_000 // num_of_enviroments, 1),  # evaluate every ~25k steps
        deterministic=True,  # no exploration noise during eval
        render=False,
        best_model_save_path="./checkpoints/best/",  # auto-saves best policy
        log_path="./logs/",
    )

    checkpoint_cb = CheckpointCallback(
        save_freq=max(50_000 // num_of_enviroments, 1),
        save_path="./checkpoints/",
        name_prefix="ppo_langnav",
    )
    wandb_cb = WandbCallback(gradient_save_freq=1000, verbose=1)

    model.learn(total_timesteps=total_timestamps, callback=[checkpoint_cb, wandb_cb, eval_callback])
    model.save("ppo_langnav_final")
    enviroment.save("vecnormalize2.pkl")
    run.finish()

if __name__ == '__main__':
    main()

