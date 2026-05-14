"""
A example script for collecting rollouts using the diffusion policy using step_rand.

Usage:
    python collect_rollouts.py \
        --task_id 13 \
        --diffusion_policy_path /path/to/diffusion_policy \
        --num_rollouts 10
"""
import os
if 'SLURM_STEP_GPUS' in os.environ:
    os.environ['EGL_DEVICE_ID'] = os.environ['SLURM_STEP_GPUS']
    os.environ['MUJOCO_EGL_DEVICE_ID'] = "0"

import pickle
import argparse
import numpy as np
import torch

import sys
sys.path.append('/home/raymond112514/dsrl/stable-baselines3')
sys.path.append('/home/raymond112514/dsrl/classifier')

import robomimic.utils.obs_utils as ObsUtils
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import SubprocVecEnv
from libero.libero.benchmark import get_benchmark
from libero.libero.envs import OffScreenRenderEnv
from libero.libero import get_libero_path

from libero_wrapper import LiberoGymEnvWrapper, DiffusionPolicyEnvWrapper

MAX_STEPS = int(300 / 4)
TASK_EMBEDDINGS_PATH = '/home/raymond112514/DSRL/libero_commands_bert_embeddings.pkl'

def make_env(env_arg):
    def _init():
        env = OffScreenRenderEnv(**env_arg)
        return LiberoGymEnvWrapper(env)
    return _init

def collect_rollouts(env, num_rollouts, max_steps):
    successes = []
    for ep in range(num_rollouts):
        obs = env.reset()
        total_reward = 0.0
        success = False
        for t in range(max_steps):
            obs, reward, done, info, _ = env.step_rand()
            total_reward += reward.sum()
            if np.any(reward >= 0):
                success = True
            if np.all(done):
                break
        successes.append(success)
        print(f"Episode {ep+1:>2}/{num_rollouts}  success={success}  total_reward={total_reward:.2f}")
    print(f"\nSuccess rate: {np.mean(successes)*100:.1f}%  ({sum(successes)}/{num_rollouts})")

def main(args):
    with open('libero_cfg', 'rb') as f:
        cfg = pickle.load(f)
    cfg.folder = get_libero_path("datasets")
    cfg.bddl_folder = get_libero_path("bddl_files")
    cfg.init_states_folder = get_libero_path("init_states")
    cfg.device = 'cuda:0'

    ObsUtils.initialize_obs_utils_with_obs_specs({"obs": cfg.data.obs.modality})

    benchmark = get_benchmark('libero_90')(cfg.data.task_order_index)
    task = benchmark.get_task(args.task_id)
    env_arg = {
        "bddl_file_name": os.path.join(cfg.bddl_folder, task.problem_folder, task.bddl_file),
        "camera_heights": cfg.data.img_h,
        "camera_widths": cfg.data.img_w,
        "render_gpu_device_id": 0,
    }

    vec_env = make_vec_env(make_env(env_arg), n_envs=1, vec_env_cls=SubprocVecEnv)
    env = DiffusionPolicyEnvWrapper(
        vec_env,
        cfg=cfg,
        num_env=1,
        action_horizon=args.action_horizon,
        task=task,
        diffusion_policy_path=args.agent_path,
        task_embeddings_path=TASK_EMBEDDINGS_PATH,
    )

    print(f"Task: {task.language}")
    print(f"Obs space:    {env.observation_space}")
    print(f"Action space: {env.action_space}")
    print(f"Collecting {args.num_rollouts} rollouts (max {MAX_STEPS} steps each)...\n")

    collect_rollouts(env, args.num_rollouts, MAX_STEPS)
    env.close()

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--task_id", type=int, default=13)
    parser.add_argument("--action_horizon", type=int, default=4)
    parser.add_argument("--num_rollouts", type=int, default=10)
    parser.add_argument("--agent_path", type=str,
                        default="/home/raymond112514/DSRL/checkpoints/libero90-kitchen1-3_25traj_base_act4_iter50k")
    return parser.parse_args()


if __name__ == "__main__":
    main(parse_args())
