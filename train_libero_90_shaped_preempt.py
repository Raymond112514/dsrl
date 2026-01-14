import os
if 'SLURM_STEP_GPUS' in os.environ:
    os.environ['EGL_DEVICE_ID'] = os.environ['SLURM_STEP_GPUS']
    os.environ['MUJOCO_EGL_DEVICE_ID'] = "0"
import yaml
import hydra
import torch
import matplotlib.pyplot as plt
import argparse
import pdb
import pickle
import random

import gym
import gymnasium
import numpy as np
import imageio
import sys
sys.path.append('/global/home/users/r112358/dsrl/stable-baselines3')
from PIL import Image
from stable_baselines3 import PPO, SAC
from stable_baselines3.common.callbacks import CheckpointCallback
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import SubprocVecEnv, DummyVecEnv
import wandb
from wandb.integration.sb3 import WandbCallback
from gymnasium import spaces

from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.vec_env import VecEnvWrapper

from libero.lifelong.utils import torch_load_model
from libero.libero.benchmark import get_benchmark
import robomimic.utils.obs_utils as ObsUtils
from libero.libero.envs import OffScreenRenderEnv, SubprocVectorEnv
from libero.libero import get_libero_path

import robomimic.utils.tensor_utils as TensorUtils
from libero.lifelong.utils import *
import cv2
from libero_wrapper import LiberoGymEnvWrapper, DiffusionPolicyEnvWrapper
from wandb.integration.sb3 import WandbCallback

sys.path.append("/global/home/users/r112358/dsrl/reward_model")
sys.path.append("/global/home/users/r112358/dsrl/buffer")
from reward_model import RewardModel
from buffer import Buffer

from utils import plot_frame_with_ee_pose, plot_heatmap_helper, plot_frame_with_ee_pose_reward
sys.path.append('/global/home/users/r112358/dsrl/utils')
from dsrl_utils import (
    get_checkpoint_dir,
    save_checkpoint,
    atomic_save_pickle
)

MAX_STEPS = 300 / 4

class CustomWandbCallback(BaseCallback):
    def __init__(
        self,
        log_freq=1000,
        classifier=None,
        use_wandb=True,
        name=None,
        logging_env=None,
        plot_env=None,
        eval_interval=1e3,
        eval_episodes=10,
        verbose=0,
        max_steps=-1,
        checkpoint_dir=None,
        model=None,
        label_buffer=None,
    ):
        super().__init__(verbose)
        self.log_freq = log_freq
        self.episode_rewards = []
        self.episode_lengths = []
        self.current_episode_reward = 0
        self.use_wandb = use_wandb
        self.name = name
        self.logging_env = logging_env
        self.eval_episodes = 20  # eval_episodes
        self.eval_interval = 20000  # eval_interval
        self.success_rate = 0
        self.success_count = 0
        self.max_steps = max_steps
        self.initial_timesteps = 0
        self.timesteps = 0
        self.plot_env = plot_env
        self.classifier = classifier
        self.checkpoint_dir = checkpoint_dir
        self.model = model
        self.label_buffer = label_buffer

    def _on_step(self):
        # Accumulate rewards
        for info in self.locals['infos']:
            if 'episode' in info:
                # self.episode_rewards.append(info['episode']['r'])
                self.episode_lengths.append(info['episode']['l'])
        rew = self.locals['rewards'] + np.ones_like(self.locals['rewards'])
        self.episode_rewards.append(np.mean(rew))
        self.success_count += np.sum(self.locals['dones'])
        self.success_rate += np.logical_and(rew > 0, self.locals['dones']).sum()
        self.timesteps += 4
        # Log periodically
        if self.n_calls % self.log_freq == 0:
            if len(self.episode_rewards) > 0:
                if self.use_wandb:
                    wandb.log({
                        "train/ep_len_mean": np.mean(self.episode_lengths),
                        "train/success_rate": self.success_rate / self.success_count,
                        "train/ep_rew_mean": np.mean(self.episode_rewards),
                        "train/timesteps": self.num_timesteps,
                        "train/ent_coef": self.locals['self'].logger.name_to_value['train/ent_coef'],
                        "train/actor_loss": self.locals['self'].logger.name_to_value['train/actor_loss'],
                        "train/critic_loss": self.locals['self'].logger.name_to_value['train/critic_loss'],
                        "train/ent_coef_loss": self.locals['self'].logger.name_to_value['train/ent_coef_loss'],
                    }, step=self.timesteps)
                self.episode_rewards = []
                self.episode_lengths = []
                self.success_rate = 0
                self.success_count = 0

                if self.checkpoint_dir is not None:
                    save_checkpoint(
                        self.checkpoint_dir,
                        self.model,
                        self.classifier,
                        self.label_buffer,
                        self.use_wandb,
                    )
                    callback_state = {
                        "timesteps": self.timesteps,
                        "num_timesteps": self.num_timesteps,
                        "n_calls": self.n_calls,
                    }
                    atomic_save_pickle(
                        callback_state,
                        os.path.join(self.checkpoint_dir, "callback_state.pkl"),
                    )

        if self.timesteps % self.eval_interval == 0:
            self.evaluate(self.locals['self'], deterministic=False)
        return True

    def _on_init_train_step(self):
        if self.use_wandb:
            wandb.log({
                "pretrain/ent_coef": self.locals['self'].ent_coef,
                "pretrain/actor_loss": self.locals['self'].logger.name_to_value['train/actor_loss'],
                "pretrain/critic_loss": self.locals['self'].logger.name_to_value['train/critic_loss'],
                "pretrain/ent_coef_loss": self.locals['self'].logger.name_to_value['train/ent_coef_loss'],
            })

    def set_initial_timesteps(self, timesteps):
        self.timesteps = timesteps

    def evaluate(self, agent, deterministic=False):
        print('running eval')
        # self.plot(agent)
        if self.eval_episodes > 0:
            with torch.no_grad():
                success = []
                for i in range(self.eval_episodes):
                    obs = self.logging_env.reset()
                    success_i = np.zeros(obs.shape[0])

                    for t in range(self.max_steps):
                        action, _ = agent.predict(obs, deterministic=deterministic)
                        next_obs, reward, done, info = self.logging_env.step(action)
                        obs = next_obs
                        success_i[reward >= 0] = 1
                    success.extend(success_i)
                success_rate = np.mean(success)
                if self.use_wandb:
                    if deterministic:
                        wandb.log({
                            "eval/success_rate_deterministic": success_rate
                        }, step=self.timesteps)
                    else:
                        wandb.log({
                            "eval/success_rate": success_rate
                        }, step=self.timesteps)
                    if self.checkpoint_dir is not None:
                        save_checkpoint(
                            self.checkpoint_dir,
                            self.model,
                            self.classifier,
                            self.label_buffer,
                            self.use_wandb,
                        )
                        callback_state = {
                            "timesteps": self.timesteps,
                            "num_timesteps": self.num_timesteps,
                            "n_calls": self.n_calls,
                        }
                        atomic_save_pickle(
                            callback_state,
                            os.path.join(self.checkpoint_dir, "callback_state.pkl"),
                        )
        # self.plot_heatmap(agent)

    def plot_heatmap(self, agent):
        if agent.visited_size < 100:
            print(f"Returning size: {agent.visited_size}")
            return
        visited = agent.visited[:agent.visited_size]
        obs = self.plot_env.reset()
        init_frame = self.plot_env.get_attr('reset_frame', indices=0)[0]
        heatmap = plot_heatmap_helper(init_frame, visited)
        heatmap = Image.fromarray(heatmap)
        wandb.log({"eval/visited": wandb.Image(heatmap)}, step=self.timesteps)

    def plot(self, agent):
        obs = self.plot_env.reset()
        init_frame = self.plot_env.get_attr('reset_frame', indices=0)[0]
        with torch.no_grad():
            all_pixel_coords = []
            all_rewards = []
            for i in range(5):
                obs = self.plot_env.reset()
                success = False
                ee_pose = self.plot_env.get_attr('ee_pose', indices=0)[0]
                ep_ee_pose = [ee_pose]
                states = []
                actions = []

                for t in range(self.max_steps):
                    action, _ = agent.predict(obs, deterministic=False)
                    states.append(obs)
                    actions.append(action)
                    next_obs, reward, done, info = self.plot_env.step(action)
                    ee_pose = self.plot_env.get_attr('ee_pose', indices=0)[0]
                    ep_ee_pose.append(ee_pose)
                    obs = next_obs
                    success = (reward[0] >= 0) or success or done[0]

                    if success:
                        break
                pixel_coords = self.plot_env.env_method(
                    'project_world_points_to_pixels',
                    np.array(ep_ee_pose),
                    'agentview',
                    (128, 128),
                    indices=0
                )[0]
                all_pixel_coords.append(list(pixel_coords))
                states = torch.from_numpy(np.array(states)).to("cuda").float().squeeze(1)
                actions = torch.from_numpy(np.array(actions)).to("cuda").float().squeeze(1)
                reward = self.classifier.rewards(states, actions).detach().cpu().numpy()
                all_rewards.append(reward)

        frame, global_frame = plot_frame_with_ee_pose_reward(init_frame, all_pixel_coords, all_rewards)
        if self.use_wandb:
            wandb.log({"eval/normalized": wandb.Image(frame)}, step=self.timesteps)
            wandb.log({"eval/unnormalized": wandb.Image(global_frame)}, step=self.timesteps)

def collect_rollouts(model, env, num_rollouts, max_steps, log_data=False):
    success = []
    success_transitions = []
    failed_transitions = []
    for i in range(num_rollouts):
        print(f"Rollout {i}")
        obs = env.reset()
        done = np.zeros(obs.shape[0], dtype=bool)
        trajectory = [[] for _ in range(env.num_envs)]
        reward_total = None
        is_success = np.zeros(env.num_envs, dtype=bool)
        for _ in range(max_steps):
            next_obs, reward, done, info, action_diffusion = env.step_rand()
            action_diffusion = action_diffusion.reshape(
                -1, action_diffusion.shape[1] * action_diffusion.shape[2]
            )
            action_diffusion = model.policy.scale_action(action_diffusion)
            if log_data:
                model.replay_buffer.add(
                    obs=obs,
                    next_obs=next_obs,
                    action=action_diffusion,
                    reward=reward,
                    done=done,
                    infos=info,
                )
            for k in range(env.num_envs):
                if not is_success[k]:
                    transition = dict(
                        obs=obs[k],
                        action=action_diffusion[k],
                        reward=reward[k],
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
            if success_flag[k]:
                success_transitions.extend(trajectory[k])
            else:
                failed_transitions.extend(trajectory[k])
        success.append(np.mean(success_flag))
    if log_data:
        model.replay_buffer.final_offline_step()
    return np.mean(success), success_transitions, failed_transitions

def main(args):
    checkpoint_dir = os.path.join('/global/scratch/users/r112358/dsrl_run_cache', get_checkpoint_dir(args))
    checkpoint_path = os.path.join(checkpoint_dir, "sac_model.zip")
    resume_training = os.path.exists(checkpoint_path)

    wandb_run_id = None
    if resume_training:
        training_state_path = os.path.join(checkpoint_dir, "training_state.pkl")
        if os.path.exists(training_state_path):
            with open(training_state_path, "rb") as f:
                training_state = pickle.load(f)
                print(
                    f"\033[91m[LOADING] Training state: {training_state}\033[0m"
                )
                wandb_run_id = training_state.get("wandb_run_id", None)

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    if args.use_wandb:
        # Initialize wandb
        wandb.init(
            project="libero_final_new",
            name=args.name,
            monitor_gym=True,
            group="task13",
            save_code=True,
            config=vars(args),
            dir="/global/scratch/users/r112358",
            resume="allow" if resume_training and wandb_run_id is not None else None,
            id=wandb_run_id,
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
    # benchmark = get_benchmark('libero_object')(cfg.data.task_order_index)
    obs_modality = cfg.data.obs.modality
    ObsUtils.initialize_obs_utils_with_obs_specs({"obs": obs_modality})
    task = benchmark.get_task(args.task_id)
    env_arg = {
        "bddl_file_name": os.path.join(
            cfg.bddl_folder, task.problem_folder, task.bddl_file
        ),
        "camera_heights": cfg.data.img_h,
        "camera_widths": cfg.data.img_w,
        "render_gpu_device_id": 0,
    }
    init_states_path = os.path.join(
        cfg.init_states_folder, task.problem_folder, task.init_states_file
    )
    init_states = torch.load(init_states_path)
    init_states = None
    max_steps = int(MAX_STEPS)

    def make_env():
        env = OffScreenRenderEnv(**env_arg)
        wrapper = LiberoGymEnvWrapper(
            env, init_states=init_states, action_mag=args.action_magnitude
        )
        return wrapper

    obs_modality = cfg.data.obs.modality
    ObsUtils.initialize_obs_utils_with_obs_specs({"obs": obs_modality})

    env = make_vec_env(make_env, n_envs=num_env, vec_env_cls=SubprocVecEnv)
    env = DiffusionPolicyEnvWrapper(
        env,
        cfg=cfg,
        num_env=num_env,
        noise_state=args.noise_state,
        standard_actions=args.standard_actions,
        action_mag=args.action_magnitude,
        action_mode=args.action_mode,
        action_horizon=args.action_horizon,
        action_play_horizon=args.action_horizon,
        task=task,
        agent_path=args.agent_path,
    )
    env.seed(args.seed + 1)

    training_state = None
    callback_timesteps = 0
    if resume_training:
        model = SAC.load(checkpoint_path, env=env, device=cfg.device)
        model.load_replay_buffer(os.path.join(checkpoint_dir, "replay_buffer.pkl"))

        classifier = RewardModel(obs_dim=env.observation_space.shape[0], act_dim=28, shaping_type="classifier", function_type=args.function_type, device=cfg.device).to(cfg.device)
        label_buffer = Buffer(obs_dim=env.observation_space.shape[0], act_dim=28, shaping_type="classifier", balanced=args.balanced)
        classifier.load(os.path.join(checkpoint_dir, "classifier.pth"), device=cfg.device)
        label_buffer.load(os.path.join(checkpoint_dir, "label_buffer.npz"))
        model.classifier = classifier
        model.label_buffer = label_buffer
        
        training_state_path = os.path.join(checkpoint_dir, "training_state.pkl")
        if os.path.exists(training_state_path):
            with open(training_state_path, "rb") as f:
                training_state = pickle.load(f)
            model._n_updates = training_state.get("_n_updates", 0)
            model._episode_num = training_state.get("_episode_num", 0)
            model.start_time = training_state.get("start_time", 0.0)
            model._num_timesteps_at_start = training_state.get(
                "_num_timesteps_at_start", 0
            )

        callback_state_path = os.path.join(checkpoint_dir, "callback_state.pkl")
        if os.path.exists(callback_state_path):
            with open(callback_state_path, "rb") as f:
                callback_state = pickle.load(f)
                callback_timesteps = callback_state.get("timesteps", 0)
                saved_num_timesteps = callback_state.get("num_timesteps", 0)
                saved_n_calls = callback_state.get("n_calls", 0)
    else:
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

        classifier = RewardModel(obs_dim=env.observation_space.shape[0], act_dim=28, shaping_type="classifier", function_type=args.function_type, device=cfg.device).to(cfg.device)
        label_buffer = Buffer(obs_dim=env.observation_space.shape[0], act_dim=28, shaping_type="classifier", balanced=args.balanced)

        # Define policy network architecture
        policy_kwargs = dict(
            net_arch=dict(pi=args.net_arch, qf=args.net_arch),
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
            learning_rate=args.lr,
            buffer_size=4000000,      # Replay buffer size
            learning_starts=1,    # How many steps before learning starts (total steps for all env combined)
            batch_size=args.batch_size,
            tau=args.tau,                # Target network update rate
            gamma=args.discount,               # Discount factor
            train_freq=train_freq,             # Update the model every train_freq steps
            gradient_steps=args.utd,         # How many gradient steps to do at each update
            action_noise=None,        # No additional action noise
            optimize_memory_usage=False,
            ent_coef="auto" if args.ent_coef == -1 else args.ent_coef,          # Automatic entropy tuning
            target_update_interval=1, # Update target network every interval
            target_entropy="auto" if args.target_ent == -1 else args.target_ent,    # Automatic target entropy
            use_sde=False,
            sde_sample_freq=-1,
            tensorboard_log=f"/global/scratch/users/r112358/logs/sac_libero/",
            verbose=1,
            policy_kwargs=policy_kwargs,
            actor_gradient_steps=args.actor_gradient_steps,
            replay_buffer_kwargs=replay_buffer_kwargs,
            classifier=classifier,
            label_buffer=label_buffer,
            reward_type="classifier",
            scale=args.reward_scale,
        )

    # Set up checkpoint callback to save models periodically
    checkpoint_callback = CheckpointCallback(
        save_freq=100000000,
        save_path="/global/scratch/users/r112358/models/sac_libero/",
        name_prefix=args.name if len(args.name) > 0 else 'libero_policy',
        save_vecnormalize=True,
    )

    num_env_eval = 5
    eval_env = make_vec_env(make_env, n_envs=num_env_eval, vec_env_cls=SubprocVecEnv)
    eval_env = DiffusionPolicyEnvWrapper(
        eval_env,
        cfg=cfg,
        num_env=num_env_eval,
        noise_state=args.noise_state,
        standard_actions=args.standard_actions,
        action_mag=args.action_magnitude,
        action_mode=args.action_mode,
        action_horizon=args.action_horizon,
        action_play_horizon=args.action_horizon,
        task=task,
        agent_path=args.agent_path,
    )
    eval_env.seed(args.seed + 10)

    plot_env = make_vec_env(make_env, n_envs=1, vec_env_cls=SubprocVecEnv)
    plot_env = DiffusionPolicyEnvWrapper(
        plot_env,
        cfg=cfg,
        num_env=1,
        noise_state=args.noise_state,
        standard_actions=args.standard_actions,
        action_mag=args.action_magnitude,
        action_mode=args.action_mode,
        action_horizon=args.action_horizon,
        action_play_horizon=args.action_horizon,
        task=task,
        agent_path=args.agent_path,
    )
    plot_env.seed(args.seed + 20)

    logging_callback = CustomWandbCallback(
        log_freq=max_steps,
        classifier=classifier,
        plot_env=plot_env,
        use_wandb=args.use_wandb,
        name=args.name if len(args.name) > 0 else None,
        logging_env=eval_env,
        max_steps=max_steps,
        checkpoint_dir=checkpoint_dir,
        model=model,
        label_buffer=label_buffer,
    )
    if resume_training and callback_timesteps > 0:
        logging_callback.timesteps = callback_timesteps
    logging_callback.evaluate(model)

    if not resume_training:
        if args.init_rollouts > 0:
            _, success_transitions, failed_transitions = collect_rollouts(
                model, env, args.init_rollouts, max_steps, log_data=True
            )
            logging_callback.set_initial_timesteps(
                args.init_rollouts * max_steps * num_env * 4
            )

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

            classifier.update(label_buffer, batch_size=256, n_epochs=100)
        base_success_rate, _, _ = collect_rollouts(
            model, eval_env, 10, max_steps=max_steps, log_data=False
        )
        if args.use_wandb:
            wandb.log({
                "eval/base_success_rate": base_success_rate
            })

    callbacks = [checkpoint_callback, logging_callback]
    # Train the agent
    model.learn(
        total_timesteps=1000000,
        callback=callbacks,
        reset_num_timesteps=not resume_training
    )

    # Close environment and wandb
    env.close()
    if args.use_wandb:
        wandb.finish()

def parse_args():
    parser = argparse.ArgumentParser(description="Diffusion Noise Action Training")
    parser.add_argument("--name", type=str, default="", help="Name of the run")
    parser.add_argument("--use_wandb", action="store_true", help="Use wandb for logging")
    parser.add_argument("--standard_actions", action="store_true", help="If true, just runs normal RL (not RL through the diffusion policy)")
    parser.add_argument("--noise_state", action="store_true", help="If true, also gives the noise-space policy some random gaussian noise as input, so it can randomize its behavior")
    parser.add_argument("--task_id", type=int, default=0, help="Libero task index (the results I was showing are on task 67)")
    parser.add_argument("--num_env", type=int, default=1, help="Number of environments to run in parallel (trains faster with > 1, but have been mostly using 1 to simulate real-world conditions)")
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--tau", type=float, default=0.005, help="Target update rate")
    parser.add_argument("--train_freq", type=int, default=2, help="Update model after this many environment steps")
    parser.add_argument("--ep_train_freq", action="store_true", help="If true, train_freq is in episodes instead of environment steps")
    parser.add_argument("--utd", type=int, default=20, help="Number of gradient steps to take at each update")
    parser.add_argument("--activation", type=str, default='tanh', help="Activation function for policy network")
    parser.add_argument("--use_layer_norm", type=int, default=1, help="Number of layer norm modules to add to the policy network (typically just set to 1 if you want layernorm, -1 for no layer norm)")
    parser.add_argument("--net_arch", type=int, nargs='+', default=[1024, 1024, 1024])
    parser.add_argument("--discount", type=float, default=0.99)
    parser.add_argument("--ent_coef", type=float, default=-1)
    parser.add_argument("--target_ent", type=float, default=0)
    parser.add_argument("--init_rollouts", type=int, default=20, help="Number of rollouts of standard diffusion policy to collect for replay buffer before training starts")
    parser.add_argument("--init_train_steps", type=int, default=0, help="Number of training steps to take on the initial rollouts before full training starts")
    parser.add_argument("--actor_gradient_steps", type=int, default=-1, help="If > 0, at every update, this many gradient steps will be taken on the actor (otherwise takes utd many)")
    parser.add_argument("--offline_mix_ratio", type=float, default=-1, help="If > 0, this ratio of each batch will be sampled from the initial rollout data")
    parser.add_argument("--n_critics", type=int, default=2, help="Number of critic Q networks")
    parser.add_argument("--standard_gauss_init", action="store_true", help="If true, noise policy will initialize so that it produces a standard gaussian distribution")
    parser.add_argument("--action_magnitude", type=float, default=1.5, help="Maximum action magnitude in noise action space")
    parser.add_argument("--action_mode", type=str, default="standard", help="Supported types are: standard, repeat, interpolate")
    parser.add_argument("--action_horizon", type=int, default=4, help="Length of action chunk noise policy controls")
    parser.add_argument("--agent_path", type=str, default="/global/home/users/r112358/dsrl/libero90-kitchen1-3_25traj_base_act4_iter50k", help="Base diffusion policy path")
    parser.add_argument("--reward_scale", type=float, default=0.05)
    parser.add_argument("--function_type", type=str, default="default", help="Function type")
    parser.add_argument("--balanced", type=bool, default=False, help="")
    args = parser.parse_args()
    return args

if __name__ == "__main__":
    args = parse_args()
    main(args)

