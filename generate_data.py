import os
if 'SLURM_STEP_GPUS' in os.environ:
    os.environ['EGL_DEVICE_ID'] = '0'
    os.environ['MUJOCO_EGL_DEVICE_ID'] = '0'
os.environ["D4RL_SUPPRESS_IMPORT_ERROR"] = "1"
import warnings
warnings.filterwarnings("ignore")
import imageio
import yaml

import math
import torch
import pickle
import random
import argparse

import gym, d4rl
import numpy as np
from stable_baselines3.common.callbacks import CheckpointCallback
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import SubprocVecEnv, DummyVecEnv
import wandb
from wandb.integration.sb3 import WandbCallback

from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.vec_env import VecEnvWrapper

import cv2
from libero_wrapper import LiberoGymEnvWrapper, DiffusionPolicyEnvWrapper
from wandb.integration.sb3 import WandbCallback
import torch.autograd.functional as F

from libero.lifelong.utils import torch_load_model
from libero.libero.benchmark import get_benchmark
import robomimic.utils.obs_utils as ObsUtils
from libero.libero.envs import OffScreenRenderEnv, SubprocVectorEnv
from libero.libero import get_libero_path

import robomimic.utils.tensor_utils as TensorUtils
from libero.lifelong.utils import *
from torchvision import transforms

import sys
sys.path.append("/global/home/users/r112358/dsrl/qfilter")
from iql import *

def print_green(text):
    print(f'\033[92m{text}\033[0m')

def collect_rollouts_and_save_until(
    env,
    max_steps,
    classifier=None,
    n_actions=8,
    target_per_class=100,     # n success + n fail to collect
    max_rollouts=2000         # safety cap on number of rollout episodes attempted
):
    """
    Keeps sampling rollouts (vectorized) until it collects at least `target_per_class`
    successful and failed trajectories each, or until `max_rollouts` is reached.

    Returns:
        success_rate_overall: float (mean success over all finished episodes sampled)
        success_trajectories: list of length >= target_per_class (will be sliced to exactly target_per_class)
        failed_trajectories: list of length >= target_per_class (will be sliced to exactly target_per_class)
        episodes_run: int (how many rollout episodes were attempted)
    """
    success_rates = []
    success_trajectories = []
    failed_trajectories = []
    act_chunk = None

    episodes_run = 0

    # Keep sampling until we have enough of BOTH classes or hit the cap
    while (len(success_trajectories) < target_per_class or len(failed_trajectories) < target_per_class) \
            and episodes_run < max_rollouts:
        print(f"Rollout: {episodes_run}")
        # One rollout episode across all envs in the VecEnv
        trajectory = [[] for _ in range(env.num_envs)]
        obs, info = env.reset()
        reward_total = None
        is_success = np.zeros(env.num_envs, dtype=bool)

        for _ in range(max_steps):
            next_obs, reward, done, info, action_diffusion = env.step_rand(
                q_func=classifier
            )

            # record step for each env that hasn't already succeeded
            for k in range(env.num_envs):
                if not is_success[k]:
                    trajectory[k].append(
                        dict(obs=obs[k], action=action_diffusion[k])
                    )

            # success defined by reward == 0 at any step (as in your code)
            is_success = is_success | (reward == 0)

            # (optional) track chunk info; keep your behavior intact
            if act_chunk is None:
                act_chunk = action_diffusion.shape[1]

            # keep your scaling call order (even if not used downstream)
            #flat = action_diffusion.reshape(-1, action_diffusion.shape[1] * action_diffusion.shape[2])
            #_ = model.policy.scale_action(flat)

            obs = next_obs

            # if everyone in the vector env has succeeded, we can end this episode early
            if np.all(is_success):
                break

            # accumulate rewards per env
            if reward_total is None:
                reward_total = reward.copy()
            else:
                reward_total += reward

        # Handle the edge case where no rewards were accumulated (0 steps somehow)
        if reward_total is None:
            # treat as fully failed episode with worst possible returns
            reward_total = np.full((env.num_envs,), -max_steps, dtype=float)

        # Your success criterion per env
        success_mask = (reward_total > -max_steps)

        # Book-keeping: success rate over this episode across envs
        success_rates.append(np.mean(success_mask))

        # Append trajectories, but stop adding for a class once it hits the target
        for k in range(env.num_envs):
            if success_mask[k]:
                if len(success_trajectories) < target_per_class:
                    success_trajectories.append(trajectory[k])
            else:
                if len(failed_trajectories) < target_per_class:
                    failed_trajectories.append(trajectory[k])

        episodes_run += 1

    # Slice to exactly target_per_class if we overshot
    success_trajectories = success_trajectories[:target_per_class]
    failed_trajectories = failed_trajectories[:target_per_class]

    success_rate_overall = float(np.mean(success_rates)) if success_rates else 0.0

    return success_rate_overall, success_trajectories, failed_trajectories, episodes_run

def main(args):
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    if args.use_wandb:
        wandb.init(
            project=args.wandb_project,
            name=args.name,
            group=args.wandb_group,
            monitor_gym=True,
            save_code=True,
            config=vars(args),
        )

    with open('libero_cfg', 'rb') as f:
        cfg = pickle.load(f)
    cfg.folder = get_libero_path("datasets")
    cfg.bddl_folder = get_libero_path("bddl_files")
    cfg.init_states_folder = get_libero_path("init_states")
    cfg.only_train_history = False
    cfg.device = 'cuda:0'
    benchmark = get_benchmark('libero_90')(cfg.data.task_order_index)
    obs_modality=cfg.data.obs.modality
    ObsUtils.initialize_obs_utils_with_obs_specs({"obs": obs_modality})
    task = benchmark.get_task(args.task_id)
    env_arg = {
        "bddl_file_name": os.path.join(
            cfg.bddl_folder, task.problem_folder, task.bddl_file
        ),
        "camera_heights": cfg.data.img_h,
        "camera_widths": cfg.data.img_w,
        "render_gpu_device_id": 0
    }
    init_states_path = os.path.join(
        cfg.init_states_folder, task.problem_folder, task.init_states_file
    )
    init_states = torch.load(init_states_path)
    init_states = None
    
    def make_env():
        env = OffScreenRenderEnv(**env_arg)
        env.render_mode = None
        wrapper = LiberoGymEnvWrapper(env, init_states=init_states, action_mag=args.action_magnitude)
        return wrapper
    
    obs_modality = cfg.data.obs.modality
    ObsUtils.initialize_obs_utils_with_obs_specs({"obs": obs_modality})

    num_env = 10
    env = make_vec_env(make_env, n_envs=num_env, vec_env_cls=SubprocVecEnv)
    env = DiffusionPolicyEnvWrapper(env, 
        cfg=cfg, 
        num_env=num_env, 
        noise_state=args.noise_state, 
        standard_actions=args.standard_actions, 
        action_mag=args.action_magnitude,
        action_mode=args.action_mode,
        action_horizon=args.action_horizon,
        task=args.task_id,
    )
    env.seed(args.seed + 1)
    print_green("loaded env")
    
    MAX_STEPS = 30
    num_initial_rollouts = 3
    num_eval_rollouts = 10

    success_rate_overall, success_trajectories, failed_trajectories, episodes_run = collect_rollouts_and_save_until(env, max_steps=MAX_STEPS, classifier=None, n_actions=8, target_per_class=15, max_rollouts=2000)
    
    print(success_rate_overall)
    print(len(success_trajectories), len(failed_trajectories))

    with open(f"/global/scratch/users/r112358/libero_trajectory/{args.task_id}_success.pkl", "wb") as f:
        pickle.dump(success_trajectories, f)

    with open(f"/global/scratch/users/r112358/libero_trajectory/{args.task_id}_fail.pkl", "wb") as f:
        pickle.dump(failed_trajectories, f)

    if args.use_wandb:
        wandb.finish()

def parse_args():
    parser = argparse.ArgumentParser(description="Libero Guidance Evaluation")
    parser.add_argument("--name", type=str, default="libero_guidance")
    parser.add_argument("--use_wandb", action="store_true")
    parser.add_argument("--wandb_project", type=str, default="libero-iql")
    parser.add_argument("--wandb_group", type=str, default="guidance-eval")

    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--task_id", type=int, default=67)

    parser.add_argument("--noise_state", action="store_true")
    parser.add_argument("--standard_actions", action="store_true")
    parser.add_argument("--action_magnitude", type=int, default=2)
    parser.add_argument("--action_mode", type=str, default="standard")
    parser.add_argument("--action_horizon", type=int, default=-1)
    
    parser.add_argument("--state_dim", type=int, default=1024)
    parser.add_argument("--action_dim", type=int, default=70)
    parser.add_argument("--buffer_size", type=int, default=100000)
    parser.add_argument("--discount", type=float, default=0.99)
    parser.add_argument("--tau", type=float, default=0.005)
    parser.add_argument("--beta", type=float, default=3.0)
    parser.add_argument("--iql_tau", type=float, default=0.7)
    parser.add_argument("--max_timesteps", type=int, default=2000)
    parser.add_argument("--vf_lr", type=float, default=3e-4)
    parser.add_argument("--qf_lr", type=float, default=3e-4)
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--eval_period", type=int, default=100)
    return parser.parse_args()

if __name__ == "__main__":
    args = parse_args()
    main(args)
    
