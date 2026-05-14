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

sys.path.append("/global/home/users/r112358/dsrl/classifier")
from classifier import *
from buffer import *

def print_green(text):
    print(f'\033[92m{text}\033[0m')

def collect_rollouts(env, num_rollouts, max_steps):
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
            next_obs, reward, done, info, action_out = env.step_rand()
            action_out = action_out.reshape(-1, action_out.shape[1] * action_out.shape[2])
            for k in range(env.num_envs):
                if not is_success[k]:
                    transition = dict(
                        obs=obs[k],
                        action=action_out[k],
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
        all_transitions,
    )

def evaluate_with_classifier(env, classifier, num_rollouts, max_steps, num_actions_per_step=128):
    success = []
    for i in range(num_rollouts):
        print(f"Eval rollout {i}")
        obs, info = env.reset()
        reward_total = None
        is_success = np.zeros(env.num_envs, dtype=bool)
        for _ in range(max_steps):
            next_obs, reward, done, info, _ = env.step_rand_bon_sampling(
                classifier, num_actions_per_step=num_actions_per_step
            )
            is_success = is_success | (reward == 0)
            obs = next_obs
            if reward_total is None:
                reward_total = reward
            else:
                reward_total += reward
            if all(is_success):
                break
        success_flag = reward_total > -max_steps
        success.append(np.mean(success_flag))
    return np.mean(success)

@torch.no_grad()
def eval_on_transitions(classifier, success_transitions, failed_transitions, cfg):
    classifier.eval()

    obs_list, action_list, label_list = [], [], []

    for data in success_transitions:
        obs_list.append(data["obs"])
        action_list.append(data["action"].reshape(-1))
        label_list.append(1)

    for data in failed_transitions:
        obs_list.append(data["obs"])
        action_list.append(data["action"].reshape(-1))
        label_list.append(0)

    if len(label_list) == 0:
        classifier.train()
        return {}

    obs = torch.from_numpy(np.stack(obs_list)).to(cfg.device).float()
    action = torch.from_numpy(np.stack(action_list)).to(cfg.device).float()
    label = torch.tensor(label_list, device=cfg.device).float()

    logits = classifier(obs, action).reshape(-1)
    probs = torch.sigmoid(logits)
    pred = (probs > 0.5).float()

    tp = ((pred == 1) & (label == 1)).sum().item()
    fp = ((pred == 1) & (label == 0)).sum().item()
    tn = ((pred == 0) & (label == 0)).sum().item()
    fn = ((pred == 0) & (label == 1)).sum().item()

    metrics = {
        "acc": (pred == label).float().mean().item(),
        "success_acc": (pred[label == 1] == 1).float().mean().item() if (label == 1).any() else None,
        "failure_acc": (pred[label == 0] == 0).float().mean().item() if (label == 0).any() else None,
        "precision": tp / max(tp + fp, 1),
        "recall": tp / max(tp + fn, 1),
        "f1": 2 * tp / max(2 * tp + fp + fn, 1),
        "mean_success_prob": probs[label == 1].mean().item() if (label == 1).any() else None,
        "mean_failure_prob": probs[label == 0].mean().item() if (label == 0).any() else None,
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "num_success": int((label == 1).sum().item()),
        "num_failure": int((label == 0).sum().item()),
    }

    classifier.train()
    return metrics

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
        agent_path=args.agent_path
    )
    env.seed(args.seed + 1)
    print_green("loaded env")
    
    MAX_STEPS = 75
    num_initial_rollouts = args.num_initial_rollouts
    num_eval_rollouts = args.num_eval_rollouts
    
    success_rate, _, _, _ = collect_rollouts(env, num_eval_rollouts, MAX_STEPS)
    if args.use_wandb:
        wandb.log({'eval/base_success_rate': success_rate}, step=0)

    success_rate, success_transitions, failed_transitions, transitions = collect_rollouts(env, num_initial_rollouts, MAX_STEPS)
    if args.use_wandb:
        wandb.log({'eval/rollout_success_rate': success_rate}, step=0)

    state_dim = args.state_dim
    action_dim = 7 * args.action_horizon
    max_timesteps = args.max_timesteps
    batch_size = args.batch_size
    eval_period = args.eval_period
    classifier_timesteps = args.classifier_timesteps
    
    classifier = Classifier(state_dim, action_dim).to(cfg.device)
    label_buffer = LabelBuffer(obs_dim=state_dim, act_dim=action_dim, action_horizon=args.action_horizon)
    timestep = 0
    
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
    
    for step in range(classifier_timesteps):
        obs, action, label = label_buffer.sample(batch_size)
        obs = torch.from_numpy(obs).to(cfg.device).float()
        action = torch.from_numpy(action).to(cfg.device).float()
        label = torch.from_numpy(label).to(cfg.device).float()
        loss = classifier.update(obs, action, label)

    for train_step in range(max_timesteps):
        
        # Collect rollouts with pure random policy for new training data
        success_rate, success_transitions, failed_transitions, transitions = collect_rollouts(env, 1, MAX_STEPS)
        timestep += len(transitions)

        eval_info = eval_on_transitions(classifier, success_transitions, failed_transitions, cfg)
        wandb.log(eval_info, step=timestep)

        # Add data into classifier buffer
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

        # Update classifier
        for step in range(args.classifier_update_steps):
            obs, action, label = label_buffer.sample(batch_size)
            obs = torch.from_numpy(obs).to(cfg.device).float()
            action = torch.from_numpy(action).to(cfg.device).float()
            label = torch.from_numpy(label).to(cfg.device).float()
            loss = classifier.update(obs, action, label)
            
        # Save classifer weights
        #if train_step % args.classifier_save_period == 0:
        #    classifier_path = os.path.join(args.classifier_save_path, f"task{args.task_id}_classifier_{step}.pth")
        #    torch.save(classifier.state_dict(), classifier_path)

        # Evaluate using BoN sampling with the trained classifier
        success_rate = evaluate_with_classifier(env, classifier, num_eval_rollouts, MAX_STEPS, num_actions_per_step=args.num_actions_per_step)
        if args.use_wandb:
            wandb.log({"eval/success_rate": success_rate}, step=timestep)

    if args.use_wandb:
        wandb.finish()

def parse_args():
    parser = argparse.ArgumentParser(description="Libero Guidance Evaluation")
    parser.add_argument("--name", type=str, default="libero_guidance")
    parser.add_argument("--use_wandb", action="store_true")
    parser.add_argument("--wandb_project", type=str, default="libero-prvm-filter")
    parser.add_argument("--wandb_group", type=str, default="final-run")

    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--task_id", type=int, default=67)

    parser.add_argument("--agent_path", type=str, default="/global/scratch/users/r112358/libero90-seed1/libero90-kitchen1-3_25traj_base_act4_iter50k")
    parser.add_argument("--noise_state", action="store_true")
    parser.add_argument("--standard_actions", action="store_true")
    parser.add_argument("--action_magnitude", type=int, default=2)
    parser.add_argument("--action_mode", type=str, default="standard")
    parser.add_argument("--action_horizon", type=int, default=4)
    
    parser.add_argument("--state_dim", type=int, default=1024)
    parser.add_argument("--action_dim", type=int, default=28)
    parser.add_argument("--max_timesteps", type=int, default=10000)
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--eval_period", type=int, default=100)
    parser.add_argument("--classifier_timesteps", type=int, default=500)
    parser.add_argument("--classifier_update_steps", type=int, default=32)
    
    parser.add_argument("--num_initial_rollouts", type=int, default=20)
    parser.add_argument("--num_eval_rollouts", type=int, default=10)
    parser.add_argument("--num_actions_per_step", type=int, default=64)
    parser.add_argument("--classifier_save_period", type=int, default=10)
    
    parser.add_argument("--classifier_save_path", type=str, default="/global/scratch/users/r112358/classifier_filter_weights")
    return parser.parse_args()

if __name__ == "__main__":
    args = parse_args()
    main(args)
    
