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
from stable_baselines3 import SAC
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
sys.path.append('preference')
from reward_model import *
from buffer import *
from preference_model import *
from prompts import *

def print_green(text):
    print(f'\033[92m{text}\033[0m')

def collect_rollouts(model, env, num_rollouts, max_steps, q_func, log_data, reward_model=None):
    success = []
    reward_est_means = []
    for i in range(num_rollouts):
        all_obs = []
        all_rewards = []
        obs, info = env.reset()
        done = np.zeros(obs.shape[0], dtype=bool)
        count = 0
        reward_total = None
        for _ in range(max_steps):
            all_obs.append(obs)
            next_obs, reward, done, info, action_diffusion = env.step_rand(q_func)
            im_tokens = torch.stack([info[j]['im_tokens'] for j in range(len(info))]).detach().cpu()
            imgs_cam0 = torch.stack([info[j]['imgs']['cam0'][:, 0, :, :, :] for j in range(len(info))]).detach().cpu()
            imgs_cam1 = torch.stack([info[j]['imgs']['cam1'][:, 0, :, :, :] for j in range(len(info))]).detach().cpu()
            proprio = torch.stack([info[j]['proprio'] for j in range(len(info))]).detach().cpu()
            action_diffusion = action_diffusion.reshape(-1, action_diffusion.shape[1] * action_diffusion.shape[2])
            if log_data:
                model.replay_buffer.add(
                        obs=obs,
                        next_obs=next_obs,
                        action=action_diffusion,
                        reward=reward,
                        done=done,
                        infos=info,
                        im_tokens=im_tokens,
                        imgs_cam0=imgs_cam0,
                        imgs_cam1=imgs_cam1,
                        proprio=proprio,
                    )
            obs = next_obs
            count += 1
            all_rewards.append(reward)
            if reward_total is None:
                reward_total = reward
            else:
                reward_total += reward
        all_obs = torch.from_numpy(np.array(all_obs)) #(T, B, 1024)
        T, B = all_obs.shape[0], all_obs.shape[1]
        all_obs = all_obs.permute(1, 0, 2).reshape(-1, 1024) #(B, T, 1024) => (B*T, 1024)
        if reward_model:
            all_obs = all_obs.to(reward_model.device)
            rewards_est, _ = reward_model.get_rewards(all_obs)
            rewards_est = rewards_est.reshape(B, T)
            rewards_est += 5 * np.array(all_rewards).T
            weights = args.discount ** np.arange(T)
            reward_est_mean = (rewards_est * weights).mean(axis=1).mean()
            reward_est_means.append(reward_est_mean)
        success.append(np.mean(reward_total > -max_steps))
    if log_data:
        model.replay_buffer.final_offline_step()
    if reward_model:
        return np.mean(success), np.mean(reward_est_means)
    return np.mean(success)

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

    num_env = args.num_env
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

    print(f"Number of env: {num_env}")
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
    
    if args.activation == 'tanh':
        activation_fn = torch.nn.Tanh
    elif args.activation == 'relu':
        activation_fn = torch.nn.ReLU
    elif args.activation == 'silu':
        activation_fn = torch.nn.SiLU
    post_linear_modules = None
    if args.use_layer_norm > 0:
        post_linear_modules = []
        for _ in range(args.use_layer_norm):
            post_linear_modules.append(torch.nn.LayerNorm)

    # Define policy network architecture
    net_arch = []
    for _ in range(args.num_layers):
        net_arch.append(args.layer_size)
    policy_kwargs = dict(
        net_arch=dict(pi=net_arch, qf=net_arch),
        activation_fn=activation_fn,
        log_std_init=0.0,
        post_linear_modules=post_linear_modules,
        n_critics=args.n_critics,
        standard_gauss_init=args.standard_gauss_init,
    )
    replay_buffer_kwargs = dict(
        offline_mix_ratio=args.offline_mix_ratio,
    )
    if args.ep_train_freq:
        train_freq = (args.train_freq, "episode")
    else:
        train_freq = args.train_freq
    
    model = SAC(
        "MlpPolicy",
        env,
        learning_rate=args.actor_lr,
        buffer_size=100000,      
        learning_starts=1,    
        batch_size=args.batch_size,
        tau=args.tau,            
        gamma=args.discount,              
        train_freq=train_freq,          
        gradient_steps=args.utd,      
        action_noise=None,      
        optimize_memory_usage=False,
        ent_coef="auto" if args.ent_coef == -1 else args.ent_coef,         
        target_update_interval=1, 
        target_entropy="auto" if args.target_ent == -1 else args.target_ent,   
        use_sde=False,
        sde_sample_freq=-1,
        tensorboard_log=args.logdir,
        verbose=1,
        policy_kwargs=policy_kwargs,
        actor_gradient_steps=args.actor_gradient_steps,
        replay_buffer_kwargs=replay_buffer_kwargs,
        action_norm_regularization=args.action_norm_regularization,
    )
    critic = model.critic
    print(f"loaded agent")
      
    #Create evaluation environment
    num_env_eval = 5
    MAX_STEPS = int(300 / 10)
    eval_env = make_vec_env(make_env, n_envs=num_env_eval, vec_env_cls=SubprocVecEnv)
    eval_env = DiffusionPolicyEnvWrapper(eval_env, 
        cfg=cfg, 
        num_env=num_env_eval, 
        noise_state=args.noise_state, 
        standard_actions=args.standard_actions, 
        action_mag=args.action_magnitude,
        action_mode=args.action_mode,
        action_horizon=args.action_horizon,
        task=args.task_id,
    )
    eval_env.seed(args.seed + num_env + 1)
    print(f"loaded eval_env")

    #Initialize reward model
    reward_model = RewardModel()
    reward_model.load(f"/global/scratch/users/r112358/{args.task_id}_reward_model.pth")
    
    eval_num_rollouts = 50
    train_num_rollouts = 1
    success_rate = collect_rollouts(model, eval_env, eval_num_rollouts, MAX_STEPS, q_func=None, log_data=False)
    if args.use_wandb:
        wandb.log({'eval/base_success_rate': success_rate})

    ## Collect rollouts
    num_rollouts = 1
    MAX_STEPS = int(300 / 10)
    for step in range(10000):
        mode = args.mode
        print_green(mode)
        if mode == "normal":
            success_rate = collect_rollouts(model, env, train_num_rollouts, MAX_STEPS, q_func=None, log_data=True)
            critic_loss, target_q, predicted_q = model.update_critic(gradient_steps=args.critic_utd, batch_size=args.batch_size, mode=mode, reward_model=reward_model)
        else:
            success_rate = collect_rollouts(model, env, train_num_rollouts, MAX_STEPS, q_func=model.critic, log_data=True)
            critic_loss, target_q, predicted_q = model.update_critic(gradient_steps=args.critic_utd, batch_size=args.batch_size, mode=mode, q_func=model.critic, reward_model=reward_model)
        if args.use_wandb:
            wandb.log({
                "train/critic_loss": critic_loss,
                "train/target_q": target_q,
                "train/predicted_q": predicted_q,
                "step": step
            })
        
        if step % 10 == 0:
                success_rate, mean_reward = collect_rollouts(model, eval_env, eval_num_rollouts, MAX_STEPS, q_func=model.critic, log_data=False, reward_model=reward_model)
                if args.use_wandb:
                    wandb.log({f"eval/success_rate_guidance": success_rate, "step": step})
                    wandb.log({'eval/reward_mean': mean_reward})
    if args.use_wandb:
        wandb.finish()

def parse_args():
    parser = argparse.ArgumentParser(description="Libero Guidance Evaluation")
    parser.add_argument("--name", type=str, default="libero_guidance", help="Name of the run")
    parser.add_argument("--use_wandb", action="store_true", help="Use wandb for logging")
    parser.add_argument("--wandb_project", type=str, default="libero-guidance", help="Wandb project name")
    parser.add_argument("--wandb_group", type=str, default="guidance-eval", help="Wandb group name")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--task_id", type=int, default=67, help="Libero task index")
    parser.add_argument("--num_env", type=int, default=1, help="Number of environments")
    parser.add_argument("--max_episode_steps", type=int, default=300, help="Maximum episode steps")
    parser.add_argument("--act_play", type=int, default=20, help="Action play horizon")
    parser.add_argument("--noise_state", action="store_true", help="Add noise state to observations")
    parser.add_argument("--standard_actions", action="store_true", help="Use standard actions")
    parser.add_argument("--action_magnitude", type=int, default=2, help="Action magnitude")
    parser.add_argument("--action_mode", type=str, default="standard", help="Action mode")
    parser.add_argument("--action_horizon", type=int, default=-1, help="Action horizon")
    parser.add_argument("--activation", type=str, default='tanh', help="Activation function")
    parser.add_argument("--use_layer_norm", type=int, default=1, help="Number of layer norm modules")
    parser.add_argument("--num_layers", type=int, default=3, help="Number of layers")
    parser.add_argument("--layer_size", type=int, default=1024, help="Layer size")
    parser.add_argument("--n_critics", type=int, default=2, help="Number of critics")
    parser.add_argument("--standard_gauss_init", action="store_true", help="Standard gaussian initialization")
    parser.add_argument("--actor_lr", type=float, default=3e-4, help="Actor learning rate")
    parser.add_argument("--batch_size", type=int, default=256, help="Batch size")
    parser.add_argument("--tau", type=float, default=0.005, help="Target update rate")
    parser.add_argument("--discount", type=float, default=0.99, help="Discount factor")
    parser.add_argument("--train_freq", type=int, default=2, help="Training frequency")
    parser.add_argument("--ep_train_freq", action="store_true", help="Episode training frequency")
    parser.add_argument("--utd", type=int, default=20, help="Update to data ratio")
    parser.add_argument("--ent_coef", type=float, default=-1, help="Entropy coefficient")
    parser.add_argument("--target_ent", type=float, default=0, help="Target entropy")
    parser.add_argument("--actor_gradient_steps", type=int, default=-1, help="Actor gradient steps")
    parser.add_argument("--offline_mix_ratio", type=float, default=-1, help="Offline mix ratio")
    parser.add_argument("--action_norm_regularization", type=float, default=0.0, help="Action norm regularization")
    parser.add_argument("--logdir", type=str, default="./logs/libero_guidance/", help="Log directory")
    parser.add_argument("--critic_utd", type=int, default=1000)
    parser.add_argument("--use_guidance", type=bool, default=False)
    parser.add_argument("--mode", type=str, default="normal")
    args = parser.parse_args()
    return args

if __name__ == "__main__":
    args = parse_args()
    main(args)
    
