import os
if 'SLURM_STEP_GPUS' in os.environ:
    os.environ['EGL_DEVICE_ID'] = os.environ['SLURM_STEP_GPUS']
    os.environ['MUJOCO_EGL_DEVICE_ID'] = "0"

import torch
import argparse
import pickle
import numpy as np

import sys
sys.path.insert(0, "/global/home/users/r112358/dsrl/stable_baselines3")
sys.path.insert(1, "/global/home/users/r112358/dsrl")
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
from residual_libero_wrapper import LiberoGymEnvWrapper, DiffusionPolicyEnvWrapper

MAX_STEPS = 300/4

sys.path.append("/global/home/users/r112358/dsrl/utils")
from training_utils import collect_rollouts, init_zero_residual_weights

class CustomWandbCallback(BaseCallback):
    def __init__(self, log_freq=1000, use_wandb=True, name=None, logging_env=None, eval_interval=10000, eval_episodes=2, verbose=0, max_steps=-1):
        super().__init__(verbose)
        self.log_freq = log_freq
        self.episode_rewards = []
        self.episode_lengths = []
        self.use_wandb = use_wandb
        self.name = name
        self.logging_env = logging_env
        self.eval_episodes = eval_episodes
        self.eval_interval = eval_interval
        self.success_rate = 0
        self.success_count = 0
        self.max_steps = max_steps
        self.timesteps = 0

    def _on_step(self):
        for info in self.locals['infos']:
            if 'episode' in info:
                self.episode_lengths.append(info['episode']['l'])
        rew = self.locals['rewards'] + np.ones_like(self.locals['rewards'])
        self.episode_rewards.append(np.mean(rew))
        self.success_count += np.sum(self.locals['dones'])
        self.success_rate += np.logical_and(rew > 0, self.locals['dones']).sum()
        self.timesteps += 4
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

        if self.timesteps % self.eval_interval == 0:
            self.evaluate(self.locals['self'], deterministic=False)
        return True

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
                        }, step=self.timesteps)
                    else:
                        wandb.log({
                            "eval/success_rate": success_rate
                        }, step=self.timesteps)

def main(args):
    if args.use_wandb:
        wandb.init(
            project="libero_residual",
            name=args.name,
            monitor_gym=True,
            group="libero-fixed",
            save_code=True,
            config=vars(args),
        )

    # Initialize env config
    num_env = args.num_env
    with open('libero_cfg', 'rb') as f:
        cfg = pickle.load(f)
    cfg.folder = get_libero_path("datasets")
    cfg.bddl_folder = get_libero_path("bddl_files")
    cfg.init_states_folder = get_libero_path("init_states")
    cfg.only_train_history = False
    cfg.device = 'cuda:0'
    benchmark = get_benchmark('libero_90')(cfg.data.task_order_index)
    obs_modality = cfg.data.obs.modality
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

    # Build training env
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
        agent_path=args.agent_path,
        residual_scale=args.residual_scale,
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
        log_std_init=-4.0,
        post_linear_modules=post_linear_modules,
        n_critics=args.n_critics,
        standard_gauss_init=args.standard_gauss_init,
    )
    replay_buffer_kwargs = dict(
        offline_mix_ratio=args.offline_mix_ratio,)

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
        tensorboard_log=f"/global/scratch/users/r112358/logs/sac_libero/",
        verbose=1,
        policy_kwargs=policy_kwargs,
        replay_buffer_kwargs=replay_buffer_kwargs,
    )
    model = init_zero_residual_weights(model)

    checkpoint_callback = CheckpointCallback(
        save_freq=10000000,
        save_path="/global/scratch/users/r112358/models/sac_libero/",
        name_prefix=args.name if len(args.name) > 0 else 'libero_policy',
        save_vecnormalize=True,
    )

    eval_env = make_vec_env(make_env, n_envs=5, vec_env_cls=SubprocVecEnv)
    eval_env = DiffusionPolicyEnvWrapper(eval_env,
        cfg=cfg,
        num_env=5,
        noise_state=args.noise_state,
        standard_actions=args.standard_actions,
        action_mag=args.action_magnitude,
        action_mode=args.action_mode,
        action_horizon=args.action_horizon,
        task=task,
        agent_path=args.agent_path,
        residual_scale=args.residual_scale,
    )

    logging_callback = CustomWandbCallback(
        log_freq=max_steps,
        use_wandb=args.use_wandb,
        name=args.name if len(args.name) > 0 else None,
        logging_env=eval_env,
        max_steps=max_steps,
    )

    collect_rollouts(model, env, args.init_rollouts, max_steps, log_data=True)
    base_success_rate, _, _ = collect_rollouts(model, eval_env, 10, max_steps=max_steps, log_data=False)
    if args.use_wandb:
        wandb.log({"eval/base_success_rate": base_success_rate})

    callbacks = [checkpoint_callback, logging_callback]
    model.learn(
        total_timesteps=1000000,
        callback=callbacks,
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
    parser.add_argument("--task_id", type=int, default=7, help="Deprecated: single task index (unused when scene_id is provided)")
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
    parser.add_argument("--offline_mix_ratio", type=float, default=-1, help="Offline data mix ratio")
    parser.add_argument("--n_critics", type=int, default=2, help="Number of critic networks")
    parser.add_argument("--standard_gauss_init", action="store_true", help="Standard gaussian initialization")
    parser.add_argument("--action_magnitude", type=int, default=20, help="Maximum action magnitude")
    parser.add_argument("--action_mode", type=str, default="standard", help="Action mode: standard, repeat, interpolate")
    parser.add_argument("--action_horizon", type=int, default=4, help="Action chunk length")
    parser.add_argument("--agent_path", type=str, default='/global/scratch/users/r112358/libero90_all_seed3/libero90_25traj_base_act4', help="Path to pretrained diffusion policy")
    parser.add_argument("--residual_scale", type=float, default=0.01, help="Scale factor for residual actions")
    args = parser.parse_args()
    return args

if __name__ == "__main__":
    args = parse_args()
    main(args)
