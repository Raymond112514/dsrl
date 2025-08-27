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
from ql import *

def print_green(text):
    print(f'\033[92m{text}\033[0m')

def collect_rollouts(env, num_rollouts, max_steps, q_func, log_data=False):
    success = []
    transitions = []
    for i in range(num_rollouts):
        obs, info = env.reset()
        count = 0
        reward_total = None
        is_success = np.zeros(env.num_envs, dtype=bool)
        action = None  # will hold current action

        for _ in range(max_steps):
            next_obs, reward, done, info, action_diffusion = env.step_rand(q_func)
            action_diffusion = action_diffusion.reshape(-1, action_diffusion.shape[1] * action_diffusion.shape[2])

            # when we already have a previous action, we can now store it
            if action is not None:
                for k in range(env.num_envs):
                    if not is_success[k]:
                        transitions.append(
                            dict(
                                obs=prev_obs[k],
                                action=action[k],                 # action taken at t
                                reward=prev_reward[k] + 1,
                                next_obs=obs[k],                  # next state
                                next_action=action_diffusion[k],  # action at t+1
                                done=prev_done[k],
                            )
                        )

            # shift variables forward
            prev_obs = obs
            prev_reward = reward
            prev_done = done
            action = action_diffusion
            obs = next_obs

            is_success = is_success | (reward == 0)
            count += 1
            if reward_total is None:
                reward_total = reward
            else:
                reward_total += reward

        success.append(np.mean(reward_total > -max_steps))

    return np.mean(success), transitions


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

    success_rate, _ = collect_rollouts(env, num_eval_rollouts, MAX_STEPS, q_func=None)
    if args.use_wandb:
        wandb.log({'eval/base_success_rate': success_rate}, step=0)

    success_rate, transitions = collect_rollouts(env, num_initial_rollouts, MAX_STEPS, q_func=None)
    if args.use_wandb:
        wandb.log({'eval/rollout_success_rate': success_rate}, step=0)

    state_dim = args.state_dim
    action_dim = args.action_dim
    buffer_size = args.buffer_size
    discount = args.discount
    tau = args.tau
    max_timesteps = args.max_timesteps
    qf_lr = args.qf_lr
    batch_size = args.batch_size
    eval_period = args.eval_period

    replay_buffer = ReplayBuffer(state_dim=state_dim, action_dim=action_dim, buffer_size=buffer_size, device=cfg.device)
    replay_buffer.load(transitions)

    q_network = TwinQ(state_dim, action_dim).to(cfg.device)
    q_optimizer = torch.optim.Adam(q_network.parameters(), lr=qf_lr)
    kwargs = {
        "q_network": q_network,
        "q_optimizer": q_optimizer,
        "discount": discount,
        "tau": tau,
        "device": cfg.device,
    }
    trainer = QLearning(**kwargs)

    for step in range(max_timesteps):
        
        if step % eval_period == 0:
            success_rate, _ = collect_rollouts(env, num_eval_rollouts, MAX_STEPS, q_func=q_network)
            print(success_rate)
            if args.use_wandb:
                wandb.log({"eval/success_rate": success_rate}, step=step)

        batch = replay_buffer.sample(batch_size)
        batch = [b.to(cfg.device) for b in batch]
        log_dict = trainer.train(batch)
        print_green(log_dict)
        if args.use_wandb:
            wandb.log(log_dict, step=trainer.total_it)


    if args.use_wandb:
        wandb.finish()

def parse_args():
    parser = argparse.ArgumentParser(description="Libero Guidance Evaluation")
    parser.add_argument("--name", type=str, default="libero_guidance")
    parser.add_argument("--use_wandb", action="store_true")
    parser.add_argument("--wandb_project", type=str, default="libero-ql")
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
    
