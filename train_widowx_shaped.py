import os
if 'SLURM_STEP_GPUS' in os.environ:
    os.environ['EGL_DEVICE_ID'] = os.environ['SLURM_STEP_GPUS']
    os.environ['MUJOCO_EGL_DEVICE_ID'] = os.environ['SLURM_STEP_GPUS']

import yaml
import torch
import matplotlib.pyplot as plt
import argparse

import gymnasium
import numpy as np
from stable_baselines3 import PPO, SAC
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import SubprocVecEnv, DummyVecEnv
import wandb
from wandb.integration.sb3 import WandbCallback
from gymnasium import spaces

from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.vec_env import VecEnvWrapper
import cv2

from manipulator_gym.interfaces.base_interface import ManipulatorInterface
from manipulator_gym.interfaces.interface_service import ActionClientInterface
from manipulator_gym.manipulator_env import ManipulatorEnv, StateEncoding
from manipulator_gym.utils.gym_wrappers import (
    CheckAndRebootJoints,
    ClipActionBoxBoundary,
    ConvertState2Proprio,
    LimitMotorMaxEffort,
    ResizeObsImageWrapper,
    TrackTorqueStatus,
)

import sys
sys.path.append('/home/raymond/dsrl/classifier')
from classifier import Classifier
from buffer import LabelBuffer

from widowx_train_utils import (
	ClassifierCheckpointCallback,
	PolicyCheckpointCallback,
	set_traj_phase,
	setup_run_dirs,
)

class CustomWandbCallback(BaseCallback):
	def __init__(self, log_freq=1000, use_wandb=True, name=None, logging_env=None, eval_interval=1000, eval_episodes=2, verbose=0):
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

	def _on_step(self):
		# Accumulate rewards
		for info in self.locals['infos']:
			if 'episode' in info:
				self.episode_lengths.append(info['episode']['l'])
		rew = self.locals['rewards']
		self.episode_rewards.append(np.mean(rew))
		self.success_count += np.sum(self.locals['dones'])
		self.success_rate += np.logical_and(rew >= 0, self.locals['dones']).sum()

		# Log periodically
		if self.locals['dones']:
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
						"train/classifier_loss": self.locals['self'].logger.name_to_value['train/classifier_loss'],
						"train/classifier_rewards": self.locals['self'].logger.name_to_value['train/classifier_rewards'],
						"train/classifier_rewards_min": self.locals['self'].logger.name_to_value['train/classifier_rewards_min'],
						"train/classifier_rewards_max": self.locals['self'].logger.name_to_value['train/classifier_rewards_max'],
						"train/classifier_n_updates": self.locals['self'].logger.name_to_value['train/classifier_n_updates'],
					})
				self.episode_rewards = []
				self.episode_lengths = []
				self.success_rate = 0
				self.success_count = 0
		return True

def collect_rollouts(model, env, num_rollouts, scale_actions):
	obs = env.reset()
	success_count = 0
	success_transitions = []
	failed_transitions = []
	for i in range(num_rollouts):
		is_success = False
		trajectory = []
		done = np.zeros(obs.shape[0], dtype=bool)
		count = 0
		while not done.any():
			next_obs, reward, done, info, action_diffusion = env.step_rand()
			if scale_actions:
				action_diffusion = model.policy.scale_action(action_diffusion)
			model.replay_buffer.add(
					obs=obs,
					next_obs=next_obs,
					action=action_diffusion,
					reward=reward,
					done=done,
					infos=info,
				)
			trajectory.append((obs, action_diffusion))
			obs = next_obs
			count += 1
			if reward.max() >= 0:
				success_count += 1
				is_success = True
				print('success')
		print(count)
		print(f'trial {i+1}/{num_rollouts} done')
		if is_success:
			success_transitions.append(list(trajectory))
		else:
			failed_transitions.append(list(trajectory))
	print(f'success count = {success_count}')
	model.replay_buffer.final_offline_step()
	return success_transitions, failed_transitions
	
def main(args):
	if args.use_wandb:
		wandb.init(
			project="widowx",
			name=args.name,
			group="widowx",
			monitor_gym=True,
			save_code=True,
			config=vars(args),
		)
		wandb.run.log_code(
			".",  # Root directory 
			include_fn=lambda path: path.endswith(".py") or "widowx_wrapper.py" in path
		)

	if args.model == 'octo':
		from octo_wrapper import WidowXGymEnvWrapper
		from octo_wrapper import OctoEnvWrapper as PolicyWrapper
	else:
		from widowx_wrapper import WidowXGymEnvWrapper
		from widowx_wrapper import DiffusionPolicyEnvWrapper as PolicyWrapper

	run_dirs = setup_run_dirs(args.name, include_classifier=True)
	traj_root = run_dirs["trajectory"]

	def make_env():
		env = _create_env(args)
		wrapper = WidowXGymEnvWrapper(
			env,
			action_mag=args.action_magnitude,
			save_trajs=True,
			traj_root=traj_root,
			traj_phase="initial_rollouts",
			classifier_ckpt=None,
		)
		return wrapper
	env = make_vec_env(make_env, n_envs=1, vec_env_cls=DummyVecEnv)
	env = PolicyWrapper(env, 
		num_env=1, 
		noise_state=args.noise_state, 
		standard_actions=args.standard_actions, 
		manual_gripper=args.manual_gripper, 
		action_magnitude=args.action_magnitude,
		proprio_obs=args.proprio_obs,
		resnet_obs=args.resnet_obs,
		hist_len=args.history_len,
		noise_critic=args.noise_critic,
		agent_path='/home/raymond/dsrl/base_policy_checkpoint/wandb_bc_arch7_task-resnet_ac1_fullbridge_bridge_resnet_gn_film_2025-04-07_14-27-46'
	)
 
	# Define policy network architecture
	policy_kwargs = dict(
		net_arch=dict(pi=args.net_arch, qf=args.net_arch),
		activation_fn=torch.nn.Tanh if args.activation == 'tanh' else torch.nn.ReLU,
		log_std_init=0.0,
		post_linear_modules=[torch.nn.LayerNorm] if args.use_layer_norm else None,
		n_critics=2,
	)

	classifier = Classifier(obs_dim=env.observation_space.shape[0], action_dim=env.action_space.shape[0])
	buffer = LabelBuffer(obs_shape=env.observation_space.shape[0], action_shape=env.action_space.shape[0])
 
	if args.ep_train_freq:
		train_freq = (args.train_freq, "episode")
	else:
		train_freq = args.train_freq
	replay_buffer_kwargs = dict(
		offline_mix_ratio=args.offline_mix_ratio,
	)
	if args.noise_critic:
		diffusion_policy, chunk_len, act_dim = env.get_diffusion_policy()
		model = SACDiffusionNoise(
			"MlpPolicy",
			env,
			learning_rate=args.lr,
			buffer_size=200000,
			learning_starts=1,
			batch_size=args.batch_size,
			tau=args.tau,
			gamma=args.discount,
			train_freq=train_freq,
			gradient_steps=args.utd,
			action_noise=None,
			optimize_memory_usage=False,
			ent_coef="auto",
			target_update_interval=1,
			target_entropy="auto" if args.target_ent == -1 else args.target_ent,
			use_sde=False,
			sde_sample_freq=-1,
			tensorboard_log=run_dirs["base"],
			verbose=1,
			policy_kwargs=policy_kwargs,
			diffusion_policy=diffusion_policy,
			diffusion_act_dim=(chunk_len, act_dim),
			diffusion_critic_grad_steps=args.noise_critic_grad_steps,
			noise_critic_intersperse=False
		)
	else:
		model = SAC(
			"MlpPolicy",
			env,
			learning_rate=args.lr,
			buffer_size=25000,
			learning_starts=1,
			batch_size=args.batch_size,
			tau=args.tau,
			gamma=args.discount,
			train_freq=train_freq,
			gradient_steps=args.utd,
			action_noise=None,
			optimize_memory_usage=False,
			ent_coef="auto",
			target_update_interval=1,
			target_entropy="auto" if args.target_ent == -1 else args.target_ent,
			use_sde=False,
			sde_sample_freq=-1,
			tensorboard_log=run_dirs["base"],
			verbose=1,
			actor_gradient_steps=args.actor_gradient_steps,
			policy_kwargs=policy_kwargs,
			replay_buffer_kwargs=replay_buffer_kwargs,
			classifier=classifier,
			label_buffer=buffer,
		)

	policy_checkpoint_callback = PolicyCheckpointCallback(
		save_freq=args.checkpoint_freq,
		save_path=run_dirs["policy"],
		verbose=1,
	)
	classifier_checkpoint_callback = ClassifierCheckpointCallback(
		classifier=classifier,
		save_freq=args.checkpoint_freq,
		save_path=run_dirs["classifier"],
		verbose=1,
	)

	set_traj_phase(env, "initial_rollouts")
	success_transitions, failed_transitions = collect_rollouts(
		model, env, args.initial_rollouts, not args.standard_actions and not args.noise_critic
	)
	set_traj_phase(env, "training_rollouts")

	for transition in success_transitions:
		for obs, action in transition:
			buffer.add(obs, action, 1)
	for transition in failed_transitions:
		for obs, action in transition:
			buffer.add(obs, action, 0)
	print(f"Finished collecting rollouts, buffer size: {len(buffer)}")
 
	for _ in range(8):
		loss = model.update_classifier()
		print(f"Classifier loss: {loss}")
	torch.save(classifier.state_dict(), os.path.join(run_dirs["classifier"], "classifier_checkpoint0.pt"))

	logging_callback = CustomWandbCallback(log_freq=int(70/args.exec_len), use_wandb=args.use_wandb, name=args.name if len(args.name) > 0 else None)

	model.learn(
		total_timesteps=250000,
		callback=[
			policy_checkpoint_callback,
			classifier_checkpoint_callback,
			logging_callback,
		],
	)

	if len(args.name) > 0:
		model.save(os.path.join(run_dirs["policy"], "policy_checkpoint_final.zip"))
		torch.save(classifier.state_dict(), os.path.join(run_dirs["classifier"], "classifier_checkpoint_final.pt"))
  
	# Close environment and wandb
	env.close()
	if args.use_wandb:
		wandb.finish()

def parse_args():
	parser = argparse.ArgumentParser(description="Diffusion Noise Action Training")
	parser.add_argument("--name", type=str, default="")
	parser.add_argument("--use_wandb", action="store_true")
	parser.add_argument("--standard_actions", action="store_true")
	parser.add_argument("--noise_state", action="store_true")
	parser.add_argument("--task_id", type=int, default=-1)
	parser.add_argument("--num_env", type=int, default=4)

	parser.add_argument("--ip", type=str, default="128.32.175.217")
	parser.add_argument("--port", type=int, default=5556)
	parser.add_argument("--goal_dir", type=str, default="/home/lydia/repos/manipulator_gym/traj_logs/goals")
	parser.add_argument("--goal_pkl", type=str)

	parser.add_argument("--lr", type=float, default=3e-4)
	parser.add_argument("--batch_size", type=int, default=256)
	parser.add_argument("--tau", type=float, default=0.005)
	parser.add_argument("--train_freq", type=int, default=2)
	parser.add_argument("--ep_train_freq", action="store_true")
	parser.add_argument("--utd", type=int, default=30)
	parser.add_argument("--activation", type=str, default='tanh')
	parser.add_argument("--use_layer_norm", action="store_true")
	parser.add_argument("--net_arch", type=int, nargs='+', default=[1024, 1024, 1024])
	parser.add_argument("--discount", type=float, default=0.97)
	parser.add_argument("--manual_gripper", action="store_true")
	parser.add_argument("--action_magnitude", type=float, default=2, help="Maximum action magnitude in noise action space")
	parser.add_argument("--model", type=str, default="dit") # also supports: octo
	parser.add_argument("--history_len", type=int, default=2)
	parser.add_argument("--exec_len", type=int, default=4)
	parser.add_argument("--proprio_obs", action="store_true")
	parser.add_argument("--resnet_obs", action="store_true")
	parser.add_argument("--target_ent", type=float, default=0)
	parser.add_argument("--noise_critic", action="store_true")
	parser.add_argument("--noise_critic_grad_steps", type=int, default=10)
	parser.add_argument("--actor_gradient_steps", type=int, default=-1)
	parser.add_argument("--offline_mix_ratio", type=float, default=0.)
	parser.add_argument("--initial_rollouts", type=int, default=20)
	parser.add_argument("--checkpoint_freq", type=int, default=500)
	args = parser.parse_args()
	return args

def _create_env(args):
	# manipulator_interface = ActionClientInterface(host='0.0.0.0')
	manipulator_interface = ActionClientInterface(host=args.ip, port=args.port)

	env = ManipulatorEnv(
		manipulator_interface=manipulator_interface,
		state_encoding=StateEncoding.POS_EULER,
		use_wrist_cam=False,
	)
	# work space boundary
	x_bounds = [-np.inf, np.inf]
	y_bounds = [-np.inf, np.inf]
	z_bounds = [-np.inf, np.inf]
	env = ClipActionBoxBoundary(
		env, workspace_boundary=list(zip(*[x_bounds, y_bounds, z_bounds]))
	)
	env = ConvertState2Proprio(env)
	# env = ResizeObsImageWrapper(
		# env, resize_size={"image_primary": (256, 256), "image_wrist": (128, 128)}
	# )
	env = TrackTorqueStatus(env)
	env = CheckAndRebootJoints(
		env,
		force_reboot_per_episode=False,
	)
	env = LimitMotorMaxEffort(
		env,
		max_effort_limit=1300,
	)
	if args.model == "octo":
		from octo.utils.gym_wrappers import HistoryWrapper, RHCWrapper
		env = HistoryWrapper(env, horizon=args.history_len)
		env = RHCWrapper(env, exec_horizon=args.exec_len)

	return env

if __name__ == "__main__":
	args = parse_args()
	main(args)
 
 
"""
Run 1:
X X X X X X X X X X O X O X X O X X X X
"""