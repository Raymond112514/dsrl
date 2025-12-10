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
import copy

import sys
sys.path.append("/global/home/users/r112358/dsrl/qfilter")
from iql import *
from utils import (get_run_dir, read_metadata, write_metadata, _get_rng_state, _get_current_wandb_step, _set_rng_state, save_checkpoint, load_checkpoint, print_green)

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
        for _ in range(max_steps):
            next_obs, reward, done, info, action_diffusion = env.step_rand(q_func)
            action_diffusion = action_diffusion.reshape(-1, action_diffusion.shape[1] * action_diffusion.shape[2])
            for k in range(env.num_envs):
                if not is_success[k]:
                    transitions.append(
                            dict(obs=obs[k], 
                        action=action_diffusion[k], 
                        reward=reward[k]+1, 
                        next_obs=next_obs[k], 
                        done=done[k])
                        )
            is_success = is_success | (reward == 0)
            obs = next_obs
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

    # Establish run directory and determine resume
    run_dir, run_hash = get_run_dir(args)
    os.makedirs(run_dir, exist_ok=True)
    resume_ckpt = load_checkpoint(run_dir)
    resuming = resume_ckpt is not None
    existing_meta = read_metadata(run_dir)
    has_logged_base_success_rate = bool(existing_meta.get("logged_base_success_rate", False))
    has_logged_initial_rollout_rate = bool(existing_meta.get("logged_initial_rollout_rate", False))
    wandb_run_id = existing_meta.get("wandb_run_id")
    prev_wandb_last_step = existing_meta.get("wandb_last_step")
    if resuming:
        print_green(f"Resuming from {run_dir}")
        _set_rng_state(resume_ckpt.get("rng_state"))

    if args.use_wandb:
        if resuming and wandb_run_id is not None:
            wandb.init(
                project=args.wandb_project,
                name=args.name,
                group=args.wandb_group,
                monitor_gym=True,
                save_code=True,
                config=vars(args),
                id=wandb_run_id,
                resume="must",
                dir="/global/scratch/users/r112358"
            )
        else:
            wandb.init(
                project=args.wandb_project,
                name=args.name,
                group=args.wandb_group,
                monitor_gym=True,
                save_code=True,
                config=vars(args),
                dir="/global/scratch/users/r112358"
            )
        try:
            current_id = wandb.run.id if wandb.run is not None else None
        except Exception:
            current_id = None
        if current_id is not None and current_id != wandb_run_id:
            write_metadata(run_dir, {"wandb_run_id": current_id})
        cur_step = _get_current_wandb_step(default_value=prev_wandb_last_step)
        if cur_step is not None:
            write_metadata(run_dir, {"wandb_last_step": int(cur_step)})
    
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
    
    MAX_STEPS = int(300 / args.action_horizon)
    num_initial_rollouts = 200
    num_eval_rollouts = 6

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

    if not resuming:
        success_rate, _ = collect_rollouts(env, num_eval_rollouts, MAX_STEPS, q_func=None)
        if args.use_wandb and not has_logged_base_success_rate:
            wandb.log({'eval/base_success_rate': success_rate})
            write_metadata(run_dir, {"logged_base_success_rate": True})
            has_logged_base_success_rate = True
    else:
        success_rate = None
    
    # Determine how many initial rollouts have been completed (from metadata or checkpoint)
    start_initial_rollouts = 0
    if resuming:
        meta_progress = existing_meta.get("start_initial_rollouts")
        ckpt_progress = resume_ckpt.get("start_initial_rollouts") if resume_ckpt is not None else None
        for _progress in (meta_progress, ckpt_progress):
            if _progress is not None:
                try:
                    start_initial_rollouts = int(_progress)
                    break
                except Exception:
                    pass
    # Restore replay buffer if present
    if resuming and "replay_buffer" in resume_ckpt and resume_ckpt["replay_buffer"] is not None:
        replay_buffer = resume_ckpt["replay_buffer"]
    
    # Load cached initial rollout success stats to be robust to preemption
    initial_success_sum = 0.0
    initial_success_count = 0
    try:
        meta_sum = existing_meta.get("initial_rollouts_success_sum", 0.0)
        if meta_sum is not None:
            initial_success_sum = float(meta_sum)
    except Exception:
        pass
    try:
        meta_cnt = existing_meta.get("initial_rollouts_success_count", 0)
        if meta_cnt is not None:
            initial_success_count = int(meta_cnt)
    except Exception:
        pass
    
    # Continue remaining initial rollouts if needed
    if start_initial_rollouts < num_initial_rollouts:
        for rollout_idx in range(start_initial_rollouts, num_initial_rollouts):
            success_rate, transitions = collect_rollouts(env, 1, MAX_STEPS, q_func=None)
            replay_buffer.load(transitions)

            if success_rate is not None:
                initial_success_sum += float(success_rate)
                initial_success_count += 1

            print_green(replay_buffer._size)
            print(f"Collected rollout {rollout_idx + 1} of {num_initial_rollouts}, curr success: {initial_success_sum}/{initial_success_count}")

            start_initial_rollouts = rollout_idx + 1

            write_metadata(run_dir, {
                "start_initial_rollouts": start_initial_rollouts,
                "initial_rollouts_success_sum": initial_success_sum,
                "initial_rollouts_success_count": initial_success_count,
            })

            save_checkpoint(run_dir, run_hash, 0, None, None, None, None, replay_buffer, None, args)

    # After initial rollouts are done (either this run or a previous one), log once if needed.
    if args.use_wandb and initial_success_count > 0 and not has_logged_initial_rollout_rate:
        avg_success_rate = initial_success_sum / initial_success_count
        wandb.log({'eval/rollout_success_rate': avg_success_rate})
        write_metadata(run_dir, {"logged_initial_rollout_rate": True})
        has_logged_initial_rollout_rate = True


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

    start_step = 0
    if resuming:
        if "q_network" in resume_ckpt and resume_ckpt["q_network"] is not None:
            print_green("Loading q_network")
            q_network.load_state_dict(resume_ckpt["q_network"])
            q_target_sd = resume_ckpt.get("q_target", None)
            if q_target_sd is not None:
                try:
                    trainer.q_target.load_state_dict(q_target_sd)
                except Exception:
                    try:
                        trainer.q_target = copy.deepcopy(q_network).requires_grad_(False).to(cfg.device)
                    except Exception:
                        trainer.q_target = copy.deepcopy(q_network)
            else:
                try:
                    trainer.q_target = copy.deepcopy(q_network).requires_grad_(False).to(cfg.device)
                except Exception:
                    trainer.q_target = copy.deepcopy(q_network)
        if "v_network" in resume_ckpt and resume_ckpt["v_network"] is not None:
            v_network.load_state_dict(resume_ckpt["v_network"])
        if "q_optimizer" in resume_ckpt and resume_ckpt["q_optimizer"] is not None:
            q_optimizer.load_state_dict(resume_ckpt["q_optimizer"])
        if "v_optimizer" in resume_ckpt and resume_ckpt["v_optimizer"] is not None:
            v_optimizer.load_state_dict(resume_ckpt["v_optimizer"])
        if "trainer_total_it" in resume_ckpt and resume_ckpt["trainer_total_it"] is not None:
            try:
                trainer.total_it = resume_ckpt["trainer_total_it"]
            except Exception:
                pass
        start_step = int(resume_ckpt.get("step", -1)) + 1
        start_step = max(0, min(start_step, max_timesteps - 1))

    log_info = []

    for step in range(start_step, max_timesteps):
        
        if step % eval_period == 0:
            save_checkpoint(run_dir, run_hash, step, q_network, v_network, q_optimizer, v_optimizer, replay_buffer, trainer, args)
            success_rate, _ = collect_rollouts(env, num_eval_rollouts, MAX_STEPS, q_func=q_network)
            if args.use_wandb:
                for log, train_step in log_info:
                    wandb.log(log, step=train_step)
                log_info = []
                log_step = getattr(trainer, "total_it", None)
                if log_step is None:
                    log_step = step
                wandb.log({"eval/success_rate": success_rate}, step=int(log_step))

        batch = replay_buffer.sample(batch_size)
        batch = [b.to(cfg.device) for b in batch]
        log_dict = trainer.train(batch)
        log_info.append((log_dict, trainer.total_it))

    save_checkpoint(run_dir, run_hash, max_timesteps - 1, q_network, v_network, q_optimizer, v_optimizer, replay_buffer, trainer, args)

    if args.use_wandb:
        wandb.finish()

def parse_args():
    parser = argparse.ArgumentParser(description="Libero Guidance Evaluation")
    parser.add_argument("--name", type=str, default="libero_guidance")
    parser.add_argument("--use_wandb", action="store_true")
    parser.add_argument("--wandb_project", type=str, default="post_iclr_libero90_filter_all")
    parser.add_argument("--wandb_group", type=str, default="90")
    parser.add_argument("--checkpoint_root", type=str, default="/global/scratch/users/r112358/checkpoints")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--task_id", type=int, default=8)

    parser.add_argument("--noise_state", action="store_true")
    parser.add_argument("--standard_actions", action="store_true")
    parser.add_argument("--action_magnitude", type=int, default=2)
    parser.add_argument("--action_mode", type=str, default="standard")
    parser.add_argument("--action_horizon", type=int, default=4)
    
    parser.add_argument("--state_dim", type=int, default=1024)
    parser.add_argument("--action_dim", type=int, default=7*10)
    parser.add_argument("--buffer_size", type=int, default=300000)
    parser.add_argument("--discount", type=float, default=0.99)
    parser.add_argument("--tau", type=float, default=0.005)
    parser.add_argument("--beta", type=float, default=3.0)
    parser.add_argument("--iql_tau", type=float, default=0.7)
    parser.add_argument("--max_timesteps", type=int, default=120100)
    parser.add_argument("--vf_lr", type=float, default=3e-4)
    parser.add_argument("--qf_lr", type=float, default=3e-4)
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--eval_period", type=int, default=5000)
    parser.add_argument("--agent_path", type=str, default="")
    return parser.parse_args()

if __name__ == "__main__":
    args = parse_args()
    main(args)
    
