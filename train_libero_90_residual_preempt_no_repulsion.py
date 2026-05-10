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

sys.path.append("/global/home/users/r112358/dsrl/reward_model")
sys.path.append("/global/home/users/r112358/dsrl/buffer")
from reward_model import RewardModel
from buffer import Buffer

sys.path.append("/global/home/users/r112358/dsrl/utils")
from training_utils import (
    collect_rollouts, 
    collect_rollouts_with_trajectory,
    init_zero_residual_weights,
    get_checkpoint_dir,
    save_checkpoint,
    atomic_save_pickle
)

class CustomWandbCallback(BaseCallback):
    def __init__(self, log_freq=1000, use_wandb=True, name=None, logging_env=None, eval_interval=10000, eval_episodes=2, verbose=0, max_steps=-1, checkpoint_dir=None, model=None, classifier=None, label_buffer=None):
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
        self.checkpoint_dir = checkpoint_dir
        self.model = model
        self.classifier = classifier
        self.label_buffer = label_buffer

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
                
                if self.checkpoint_dir is not None and self.n_calls % 1 * self.log_freq:
                    print(f"\033[92m[SAVING] Callback state: timesteps={self.timesteps}, num_timesteps={self.num_timesteps}, n_calls={self.n_calls}\033[0m")
                    save_checkpoint(
                        self.checkpoint_dir, 
                        self.model, 
                        self.classifier, 
                        self.label_buffer, 
                        self.use_wandb
                    )
                    callback_state = {
                        "timesteps": self.timesteps,
                        "num_timesteps": self.num_timesteps,
                        "n_calls": self.n_calls
                    }
                    atomic_save_pickle(callback_state, os.path.join(self.checkpoint_dir, "callback_state.pkl"))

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
                    if self.checkpoint_dir is not None:
                        save_checkpoint(
                            self.checkpoint_dir, 
                            self.model, 
                            self.classifier, 
                            self.label_buffer, 
                            self.use_wandb
                        )
                        callback_state = {
                            "timesteps": self.timesteps,
                            "num_timesteps": self.num_timesteps,
                            "n_calls": self.n_calls
                        }
                        atomic_save_pickle(callback_state, os.path.join(self.checkpoint_dir, "callback_state.pkl"))

def main(args):
    checkpoint_dir = os.path.join('/global/scratch/users/r112358/run_cache', get_checkpoint_dir(args))
    checkpoint_path = os.path.join(checkpoint_dir, "sac_model.zip")
    resume_training = os.path.exists(checkpoint_path)
    
    wandb_run_id = None
    if resume_training:
        training_state_path = os.path.join(checkpoint_dir, "training_state.pkl")
        if os.path.exists(training_state_path):
            with open(training_state_path, "rb") as f:
                training_state = pickle.load(f)
                wandb_run_id = training_state.get("wandb_run_id", None)
    
    if args.use_wandb:
        wandb.init(
            project="libero_residual_shaped",
            name=args.name,
            monitor_gym=True,
            group="libero-fixed",
            save_code=True,
            config=vars(args),
            resume="allow" if resume_training and wandb_run_id is not None else None,
            id=wandb_run_id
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

    training_state = None
    callback_timesteps = 0
    reward_model = None
    buffer = None

    if resume_training:
        model = SAC.load(checkpoint_path, env=env, device=cfg.device)
        model.load_replay_buffer(os.path.join(checkpoint_dir, "replay_buffer.pkl"))
        
        if args.shaping_type:
            reward_model = RewardModel(obs_dim=env.observation_space.shape[0], act_dim=28, shaping_type=args.shaping_type, function_type=args.function_type, device=cfg.device, retention_rate=args.retention_rate, kde_bandwidth=args.kde_bandwidth).to(cfg.device)
            buffer = Buffer(obs_dim=env.observation_space.shape[0], act_dim=28, shaping_type=args.shaping_type, retention_rate=args.retention_rate, balanced=True)
            reward_model.load(os.path.join(checkpoint_dir, "classifier.pth"), device=cfg.device)
            buffer.load(os.path.join(checkpoint_dir, "label_buffer.npz"))
            model.classifier = reward_model
            model.label_buffer = buffer

        training_state_path = os.path.join(checkpoint_dir, "training_state.pkl")
        if os.path.exists(training_state_path):
            with open(training_state_path, "rb") as f:
                training_state = pickle.load(f)
            model._n_updates = training_state.get("_n_updates", 0)
            model._episode_num = training_state.get("_episode_num", 0)
            model.start_time = training_state.get("start_time", 0.0)
            model._num_timesteps_at_start = training_state.get("_num_timesteps_at_start", 0)
        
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

        if args.shaping_type:
            reward_model = RewardModel(obs_dim=env.observation_space.shape[0], act_dim=28, shaping_type=args.shaping_type, function_type=args.function_type, device=cfg.device, retention_rate=args.retention_rate, kde_bandwidth=args.kde_bandwidth).to(cfg.device)
            buffer = Buffer(obs_dim=env.observation_space.shape[0], act_dim=28, shaping_type=args.shaping_type, retention_rate=args.retention_rate, balanced=True)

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
            classifier=reward_model,
            label_buffer=buffer,
            reward_type=args.shaping_type,
            scale=args.reward_scale,
            no_repulsion=True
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
        checkpoint_dir=checkpoint_dir,
        model=model,
        classifier=reward_model,
        label_buffer=buffer
    )

    if resume_training and callback_timesteps > 0:
        logging_callback.timesteps = callback_timesteps

    if not resume_training:
        
        if args.shaping_type:
            if args.shaping_type in ["classifier", "gail", "rnd_bonus"]:
                rollout_success_rate, success_transitions, failed_transitions = collect_rollouts(model, env, args.init_rollouts, max_steps, log_data=True)
                for data in success_transitions:
                    obs = data['obs']
                    action = data['action'].reshape(-1)
                    buffer.add(obs, action, 1)
                    buffer.add(obs, action, 0)
                for data in failed_transitions:
                    obs = data['obs']
                    action = data['action'].reshape(-1)
                    buffer.add(obs, action, 0)
                reward_model.update(buffer, batch_size=256, n_epochs=100)
            if args.shaping_type in ["sars"]:
                rollout_success_rate, success_transitions, failed_transitions = collect_rollouts(model, env, args.init_rollouts, max_steps, log_data=True)
                buffer.add(success_transitions, 1)
                buffer.add(failed_transitions, 0)
                reward_model.update(buffer, batch_size=256, n_epochs=100)
            elif args.shaping_type in ["sors"]:
                rollout_success_rate, trajectories = collect_rollouts_with_trajectory(model, env, args.init_rollouts, max_steps, log_data=True)
                for trajectory in trajectories:
                    buffer.add(trajectory)
                print(f"Len: {len(buffer)}")
                reward_model.update(buffer, batch_size=16, n_epochs=16)
            if args.use_wandb:
                wandb.log({'eval/rollout_success_rate': rollout_success_rate}) 
        
        base_success_rate, _, _ = collect_rollouts(model, eval_env, 10, max_steps=max_steps, log_data=False)
        if args.use_wandb:
            wandb.log({"eval/base_success_rate": base_success_rate})

    callbacks = [checkpoint_callback, logging_callback]
    model.learn(
        total_timesteps=1000000,
        callback=callbacks,
        reset_num_timesteps=not resume_training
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
    parser.add_argument("--reward_scale", type=float, default=0.01, help="Reward scale") 
    parser.add_argument("--shaping_type", type=str, default="classifier", help="Use classifier")
    parser.add_argument("--function_type", type=str, default="default", help="Function type")

    parser.add_argument("--retention_rate", type=float, default=0.1, help="")
    parser.add_argument("--kde_bandwidth", type=float, default=0.2, help="")
    args = parser.parse_args()
    return args

if __name__ == "__main__":
    args = parse_args()
    main(args)
