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

sys.path.append("/global/home/users/r112358/dsrl/classifier")
from classifier import *
from buffer import *

def print_green(text):
    print(f'\033[92m{text}\033[0m')

def collect_rollouts(env, num_rollouts, max_steps, q_func=None, n_actions=8):
    success = []
    success_transitions = []
    failed_transitions = []
    all_transitions = []
    for i in range(num_rollouts):
        print(f"Rollout {i}")
        trajectory = [[] for _ in range(env.num_envs)]  
        obs, info = env.reset()
        reward_total = None
        is_success = np.zeros(env.num_envs, dtype=bool)
        for _ in range(max_steps):
            next_obs, reward, done, info, action_diffusion = env.step_rand(
                q_func=q_func
            )
            action_diffusion = action_diffusion.reshape(-1, action_diffusion.shape[1] * action_diffusion.shape[2])
            for k in range(env.num_envs):
                if not is_success[k]:
                    transition = dict(
                        obs=obs[k],
                        action=action_diffusion[k],
                        reward=reward[k] + 1,
                        next_obs=next_obs[k],
                        done=done[k],
                    )
                    trajectory[k].append(transition)
            is_success = is_success | (reward == 0)
            obs = next_obs
            if reward_total is None:
                reward_total = reward
            else:
                reward_total += reward
            if all(is_success):
                break
        success_flag = reward_total > -max_steps
        for k in range(env.num_envs):
            all_transitions.extend(trajectory[k])
            if success_flag[k]:
                success_transitions.extend(trajectory[k])
            else:
                failed_transitions.extend(trajectory[k])

        success.append(np.mean(success_flag))
    return (
        np.mean(success), 
        success_transitions, 
        failed_transitions, 
        all_transitions
    )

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
        task=task,
    )
    env.seed(args.seed + 1)
    print_green("loaded env")
    
    MAX_STEPS = int(300 / args.action_horizon)
    num_initial_rollouts = 3
    num_eval_rollouts = 10

    success_rate, _, _, _ = collect_rollouts(env, num_eval_rollouts, MAX_STEPS, q_func=None)
    if args.use_wandb:
        wandb.log({'eval/base_success_rate': success_rate}, step=0)

    success_rate, success_transitions, failed_transitions, transitions = collect_rollouts(env, num_initial_rollouts, MAX_STEPS, q_func=None)
    if args.use_wandb:
        wandb.log({'eval/rollout_success_rate': success_rate}, step=0)

    state_dim = args.state_dim
    action_dim = args.action_horizon * 7
    buffer_size = args.buffer_size
    discount = args.discount
    tau = args.tau
    beta = args.beta
    iql_tau = args.iql_tau
    max_timesteps = args.max_timesteps
    vf_lr = args.vf_lr
    qf_lr = args.qf_lr
    batch_size = args.batch_size
    eval_period = args.eval_period

    replay_buffer = ReplayBuffer(state_dim=state_dim, action_dim=action_dim, buffer_size=buffer_size, device=cfg.device)
    replay_buffer.load(transitions)

    q_network = TwinQ(state_dim, action_dim).to(cfg.device)
    v_network = ValueFunction(state_dim).to(cfg.device)
    v_optimizer = torch.optim.Adam(v_network.parameters(), lr=vf_lr)
    q_optimizer = torch.optim.Adam(q_network.parameters(), lr=qf_lr)
    kwargs = {
        "q_network": q_network,
        "q_optimizer": q_optimizer,
        "v_network": v_network,
        "v_optimizer": v_optimizer,
        "discount": discount,
        "tau": tau,
        "device": cfg.device,
        "beta": beta,
        "iql_tau": iql_tau,
    }
    trainer = ImplicitQLearning(**kwargs)

    classifier = Classifier(state_dim, action_dim).to(cfg.device)
    label_buffer = LabelBuffer()

    for data in success_transitions:
        obs = data['obs']
        action = data['action']
        action = action.reshape(-1)
        label_buffer.add(obs, action, 1)

    for data in failed_transitions:
        obs = data['obs']
        action = data['action']
        action = action.reshape(-1)
        label_buffer.add(obs, action, 0)

    success_rate, success_transitions, failed_transitions, transitions = collect_rollouts(env, 3, MAX_STEPS, q_func=None)
    for data in success_transitions:
        obs = data['obs']
        action = data['action']
        action = action.reshape(-1)
        label_buffer.add_val(obs, action, 1)

    for data in failed_transitions:
        obs = data['obs']
        action = data['action']
        action = action.reshape(-1)
        label_buffer.add_val(obs, action, 0)

    for step in range(args.classifier_timesteps):
        epoch_loss = 0
        for i in range(0, label_buffer.size, batch_size):
            end_idx = min(i+batch_size, label_buffer.size)
            obs, action, label = label_buffer.obs[i:end_idx], label_buffer.action[i:end_idx], label_buffer.label[i:end_idx]
            obs = torch.from_numpy(obs).to(cfg.device).float()
            action = torch.from_numpy(action).to(cfg.device).float()
            label = torch.from_numpy(label).to(cfg.device).float()
            epoch_loss += classifier.update(obs, action, label)
        if args.use_wandb:
            wandb.log({"classifier/train": epoch_loss / (label_buffer.size / batch_size)}, step=step)

        if step % 5 == 0:
            val_epoch_loss = 0
            for i in range(0, label_buffer.val_size, batch_size):
                end_idx = min(i+batch_size, label_buffer.val_size)
                obs, action, label = label_buffer.val_obs[i:end_idx], label_buffer.val_action[i:end_idx], label_buffer.val_label[i:end_idx]
                obs = torch.from_numpy(obs).to(cfg.device).float()
                action = torch.from_numpy(action).to(cfg.device).float()
                label = torch.from_numpy(label).to(cfg.device).float()
                val_epoch_loss += classifier.loss(obs, action, label)
            if args.use_wandb:
                wandb.log({"classifier/val": val_epoch_loss / (label_buffer.val_size / batch_size)}, step=step)


    for step in range(max_timesteps):
        
        if step % eval_period == 0:
            success_rate, _, _, _ = collect_rollouts(env, num_eval_rollouts, MAX_STEPS, q_func=q_network)
            if args.use_wandb:
                wandb.log({"eval/success_rate": success_rate})

        batch = replay_buffer.sample(batch_size)
        batch = [b.to(cfg.device) for b in batch]
        log_dict = trainer.train(batch, classifier=classifier, reward_scale=args.reward_scale)
        print_green(log_dict)
        if args.use_wandb:
            wandb.log(log_dict, step=trainer.total_it)


    if args.use_wandb:
        wandb.finish()

def parse_args():
    parser = argparse.ArgumentParser(description="Libero Guidance Evaluation")
    parser.add_argument("--name", type=str, default="libero_guidance")
    parser.add_argument("--use_wandb", action="store_true")
    parser.add_argument("--wandb_project", type=str, default="libero_cond_classifier_filtering")
    parser.add_argument("--wandb_group", type=str, default="guidance-eval")

    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--task_id", type=int, default=8)

    parser.add_argument("--noise_state", action="store_true")
    parser.add_argument("--standard_actions", action="store_true")
    parser.add_argument("--action_magnitude", type=int, default=2)
    parser.add_argument("--action_mode", type=str, default="standard")
    parser.add_argument("--action_horizon", type=int, default=4)

    parser.add_argument("--classifier_timesteps", type=int, default=30)    
    parser.add_argument("--state_dim", type=int, default=1024)
    parser.add_argument("--action_dim", type=int, default=7*10)
    parser.add_argument("--buffer_size", type=int, default=1000000)
    parser.add_argument("--discount", type=float, default=0.99)
    parser.add_argument("--tau", type=float, default=0.005)
    parser.add_argument("--beta", type=float, default=3.0)
    parser.add_argument("--iql_tau", type=float, default=0.9)
    parser.add_argument("--max_timesteps", type=int, default=200005)
    parser.add_argument("--vf_lr", type=float, default=3e-4)
    parser.add_argument("--qf_lr", type=float, default=3e-4)
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--eval_period", type=int, default=10000)
    parser.add_argument("--agent_path", type=str, default="")
    parser.add_argument("--reward_scale", type=float, default=0.05)
    return parser.parse_args()

if __name__ == "__main__":
    args = parse_args()
    main(args)
    
