import os
if 'SLURM_STEP_GPUS' in os.environ:
    os.environ['EGL_DEVICE_ID'] = os.environ['SLURM_STEP_GPUS']
    os.environ['MUJOCO_EGL_DEVICE_ID'] = "0"

import torch
import argparse
import pickle
import numpy as np
from stable_baselines3 import SAC
from stable_baselines3.common.callbacks import CheckpointCallback
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import SubprocVecEnv
import wandb
from stable_baselines3.common.callbacks import BaseCallback
from libero.libero.benchmark import get_benchmark
import robomimic.utils.obs_utils as ObsUtils
from libero.libero.envs import OffScreenRenderEnv
from libero.libero import get_libero_path
from libero_wrapper import LiberoGymEnvWrapper, DiffusionPolicyEnvWrapper

MAX_STEPS = 300/10

import sys
sys.path.append("/global/home/users/r112358/dsrl/classifier")
from classifier import *
from buffer import *

class CustomWandbCallback(BaseCallback):
    def __init__(self, log_freq=1000, use_wandb=True, name=None, logging_env=None, eval_interval=1000, eval_episodes=2, verbose=0, max_steps=-1):
        super().__init__(verbose)
        self.log_freq = log_freq
        self.episode_rewards = []
        self.episode_lengths = []
        self.current_episode_reward = 0
        self.use_wandb = use_wandb
        self.name = name
        self.logging_env = logging_env
        self.eval_episodes = eval_episodes
        self.eval_interval = eval_interval
        self.success_rate = 0
        self.success_count = 0
        self.max_steps = max_steps

    def _on_step(self):
        for info in self.locals['infos']:
            if 'episode' in info:
                self.episode_lengths.append(info['episode']['l'])
        rew = self.locals['rewards'] + np.ones_like(self.locals['rewards'])
        self.episode_rewards.append(np.mean(rew))
        self.success_count += np.sum(self.locals['dones'])
        self.success_rate += np.logical_and(rew > 0, self.locals['dones']).sum()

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
                    })
                self.episode_rewards = []
                self.episode_lengths = []
                self.success_rate = 0
                self.success_count = 0

        if self.n_calls % self.eval_interval == 0:
            self.evaluate(self.locals['self'], deterministic=False)
            self.evaluate(self.locals['self'], deterministic=True)

        return True
    
    def _on_init_train_step(self):
        if self.use_wandb:
            wandb.log({
                "pretrain/ent_coef": self.locals['self'].ent_coef,
                "pretrain/actor_loss": self.locals['self'].logger.name_to_value['train/actor_loss'],
                "pretrain/critic_loss": self.locals['self'].logger.name_to_value['train/critic_loss'],
                "pretrain/ent_coef_loss": self.locals['self'].logger.name_to_value['train/ent_coef_loss'],
            })

    def evaluate(self, agent, deterministic=False):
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
                        })
                    else:
                        wandb.log({
                            "eval/success_rate": success_rate
                        })

def collect_rollouts(model, env, num_rollouts, max_steps):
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
            action_diffusion = action_diffusion.reshape(-1, action_diffusion.shape[1] * action_diffusion.shape[2])
            action_diffusion = model.policy.scale_action(action_diffusion)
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
                    transition = dict(obs=obs[k], action=action_diffusion[k], reward=reward[k], next_obs=next_obs[k], done=done[k])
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
    model.replay_buffer.final_offline_step()
    return np.mean(success), success_transitions, failed_transitions


def main(args):
    if args.use_wandb:
        if args.sym:
            group_name = "classifier_sym"
        else:
            group_name = "policy_only_online"
        wandb.init(
            project="libero",
            name=args.name,
            monitor_gym=True,
            group=group_name,
            save_code=True,
            config=vars(args)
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
    init_states = None
    max_steps = int(MAX_STEPS)
    def make_env():
        env = OffScreenRenderEnv(**env_arg)
        wrapper = LiberoGymEnvWrapper(env, init_states=init_states, action_mag=args.action_magnitude)
        return wrapper
    
    obs_modality = cfg.data.obs.modality
    ObsUtils.initialize_obs_utils_with_obs_specs({"obs": obs_modality})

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

    if args.activation == 'tanh':
        activation_fn = torch.nn.Tanh
    elif args.activation == 'relu':
        activation_fn = torch.nn.ReLU
    elif args.activation == 'silu':
        activation_fn = torch.nn.SiLU
    post_linear_modules = None
    if args.use_layer_norm > 0:
        post_linear_modules = [torch.nn.LayerNorm for _ in range(args.use_layer_norm)]

    policy_kwargs = dict(
        net_arch=dict(pi=args.net_arch, qf=args.net_arch),
        activation_fn=activation_fn,
        log_std_init=0.0,
        post_linear_modules=post_linear_modules,
        n_critics=args.n_critics,
        standard_gauss_init=args.standard_gauss_init,
    )
    replay_buffer_kwargs = dict(
        offline_mix_ratio=args.offline_mix_ratio,)
    
    classifier = Classifier(1024, 70).to(cfg.device)
    label_buffer = LabelBuffer(sym=args.sym)

    print(MAX_STEPS, args.action_horizon)    
    if args.ep_train_freq:
        train_freq = (args.train_freq, "episode")
    else:
        train_freq = args.train_freq
    model = SAC(
        "MlpPolicy",
        env,
        learning_rate=args.lr,
        buffer_size=4000000,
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
        tensorboard_log=f"./logs/sac_libero/",
        verbose=1,
        policy_kwargs=policy_kwargs,
        actor_gradient_steps=args.actor_gradient_steps,
        replay_buffer_kwargs=replay_buffer_kwargs,
        classifier=classifier,
        label_buffer=label_buffer,
        reward_type="classifier",
        train_policy_only=True
    )

    checkpoint_callback = CheckpointCallback(
        save_freq=10000000,
        save_path="./models/sac_libero/",
        name_prefix=args.name if len(args.name) > 0 else 'libero_policy',
        save_vecnormalize=True,
    )

    num_env_eval = 4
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

    logging_callback = CustomWandbCallback(log_freq=max_steps, use_wandb=args.use_wandb, name=args.name if len(args.name) > 0 else None, logging_env=eval_env, max_steps=max_steps)

    if args.init_rollouts > 0:
        success_rate, success_transitions, failed_transitions = collect_rollouts(model, env, args.init_rollouts, int(MAX_STEPS))
        if args.use_wandb:
            wandb.log({"eval/initial_rollout_accuracy": success_rate})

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

    for step in range(100):
        obs, action, label = label_buffer.sample(256)
        obs = torch.from_numpy(obs).to(cfg.device).float()
        action = torch.from_numpy(action).to(cfg.device).float()
        label = torch.from_numpy(label).to(cfg.device).float()
        loss = classifier.update(obs, action, label)

    callbacks = [checkpoint_callback, logging_callback]
    model.learn(
        total_timesteps=200000,
        callback = callbacks
    ) 

    env.close()
    if args.use_wandb:
        wandb.finish()

def parse_args():
    parser = argparse.ArgumentParser(description="Diffusion Noise Action Training")
    parser.add_argument("--name", type=str, default="", help="Name of the run")
    parser.add_argument("--use_wandb", action="store_true", help="Use wandb for logging")
    parser.add_argument("--standard_actions", action="store_true", help="Run normal RL instead of RL through diffusion policy")
    parser.add_argument("--noise_state", action="store_true", help="Add gaussian noise to policy input")
    parser.add_argument("--task_id", type=int, default=67, help="Libero task index")
    parser.add_argument("--num_env", type=int, default=1, help="Number of parallel environments")
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--tau", type=float, default=0.005, help="Target update rate")
    parser.add_argument("--train_freq", type=int, default=2, help="Update frequency")
    parser.add_argument("--ep_train_freq", action="store_true", help="Train frequency in episodes")
    parser.add_argument("--utd", type=int, default=20, help="Gradient steps per update")
    parser.add_argument("--activation", type=str, default='tanh', help="Activation function")
    parser.add_argument("--use_layer_norm", type=int, default=1, help="Number of layer norm modules")
    parser.add_argument("--net_arch", type=int, nargs='+', default=[1024, 1024, 1024])
    parser.add_argument("--discount", type=float, default=0.99)
    parser.add_argument("--ent_coef", type=float, default=-1)
    parser.add_argument("--target_ent", type=float, default=0)
    parser.add_argument("--init_rollouts", type=int, default=20, help="Initial rollouts for replay buffer")
    parser.add_argument("--actor_gradient_steps", type=int, default=-1, help="Actor gradient steps per update")
    parser.add_argument("--offline_mix_ratio", type=float, default=-1, help="Offline data mix ratio")
    parser.add_argument("--n_critics", type=int, default=2, help="Number of critic networks")
    parser.add_argument("--standard_gauss_init", action="store_true", help="Standard gaussian initialization")
    parser.add_argument("--action_magnitude", type=int, default=2, help="Maximum action magnitude")
    parser.add_argument("--action_mode", type=str, default="standard", help="Action mode: standard, repeat, interpolate")
    parser.add_argument("--action_horizon", type=int, default=10, help="Action chunk length")
    parser.add_argument("--sym", type=bool, default=False)
    args = parser.parse_args()
    return args

if __name__ == "__main__":
    args = parse_args()
    main(args)

