import os
# if 'SLURM_STEP_GPUS' in os.environ:
	# os.environ['EGL_DEVICE_ID'] = os.environ['SLURM_STEP_GPUS']
	# os.environ['MUJOCO_EGL_DEVICE_ID'] = os.environ['SLURM_STEP_GPUS']
os.environ["D4RL_SUPPRESS_IMPORT_ERROR"] = "1"
import warnings
warnings.filterwarnings("ignore")

import sys
sys.path.append('../../exploratory_bc/dppo_modified')

import yaml
import math
import torch
import pickle
import random

import gym, d4rl
import numpy as np
from stable_baselines3 import SAC
from stable_baselines3.common.callbacks import CheckpointCallback
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import SubprocVecEnv, DummyVecEnv
import wandb

from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.vec_env import VecEnvWrapper

from utils import create_unique_job_id, save_wandb_metadata, load_wandb_metadata

from libero.lifelong.utils import torch_load_model
from libero.libero.benchmark import get_benchmark
import robomimic.utils.obs_utils as ObsUtils
from libero.libero.envs import OffScreenRenderEnv, SubprocVectorEnv
from libero.libero import get_libero_path

from libero.lifelong.utils import *
import cv2
from libero_wrapper import LiberoGymEnvWrapper, DiffusionPolicyEnvWrapper


import hydra
from omegaconf import OmegaConf
# allows arbitrary python code execution in configs using the ${eval:''} resolver
OmegaConf.register_new_resolver("eval", eval, replace=True)
OmegaConf.register_new_resolver("round_up", math.ceil)
OmegaConf.register_new_resolver("round_down", math.floor)

base_path = os.path.dirname(os.path.abspath(__file__))




class CustomWandbCallback(BaseCallback):
	def __init__(self, 
		action_chunk=4, 
		log_freq=1000,
		use_wandb=True, 
		name=None, 
		logging_env=None, 
		eval_interval=70, 
		eval_episodes=20, 
		verbose=0, 
		rew_offset=0, 
		train_env=1,
		critic_type='standard',
		max_steps=-1,
		utd=1,
		deterministic_eval=False,
	):
		super().__init__(verbose)
		self.action_chunk = action_chunk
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
		self.log_count = 0
		self.total_reward = 0
		self.rew_offset = rew_offset
		self.total_timesteps = 0
		self.train_env = train_env
		self.episode_success = np.zeros(self.train_env)
		self.episode_completed = np.zeros(self.train_env)
		self.critic_type = critic_type
		self.max_steps = max_steps
		self.init_grad_steps = 0
		self.utd = utd
		self.deterministic_eval = deterministic_eval

	def _on_step(self):
		# Accumulate rewards
		for info in self.locals['infos']:
			if 'episode' in info:
				self.episode_rewards.append(info['episode']['r'])
				self.episode_lengths.append(info['episode']['l'])
		rew = self.locals['rewards']
		self.total_reward += np.mean(rew)
		self.episode_success[rew > -self.rew_offset] = 1
		self.episode_completed[self.locals['dones']] = 1
		# self.success_count += np.sum(self.locals['dones'])
		# self.success_rate += np.logical_and(rew > self.rew_offset, self.locals['dones']).sum()
		# self.model.num_timesteps += self.action_chunk * self.model.n_envs
		self.total_timesteps += self.action_chunk * self.model.n_envs
		# Log periodically

		if self.n_calls % self.log_freq == 0 and self.use_wandb:
			self.log_count += 1
			if len(self.episode_rewards) > 0:
				wandb.log({
					"train/ep_len_mean": np.mean(self.episode_lengths),
					"train/ep_rew_mean": np.mean(self.episode_rewards),
					"train/rew_mean": np.mean(self.total_reward),
					"train/timesteps": self.total_timesteps,
				}, step=self.total_timesteps)
				if np.sum(self.episode_completed) > 0:
					wandb.log({
						"train/success_rate": np.sum(self.episode_success) / np.sum(self.episode_completed),
					}, step=self.total_timesteps)
				self.episode_rewards = []
				self.episode_lengths = []
				self.success_rate = 0
				self.success_count = 0
				self.total_reward = 0
				self.episode_success = np.zeros(self.train_env)
				self.episode_completed = np.zeros(self.train_env)
			wandb.log({
				f"train/ent_coef": self.locals['self'].logger.name_to_value[f'train/ent_coef'],
				f"train/actor_loss": self.locals['self'].logger.name_to_value[f'train/actor_loss'],
				f"train/critic_loss": self.locals['self'].logger.name_to_value[f'train/critic_loss'],
				f"train/ent_coef_loss": self.locals['self'].logger.name_to_value[f'train/ent_coef_loss'],
				f"train/bc_loss": self.locals['self'].logger.name_to_value[f'train/bc_loss'],
			}, step=self.total_timesteps)
			if self.critic_type == 'diffusion_noise':
				wandb.log({
					f"train/noise_critic_loss": self.locals['self'].logger.name_to_value[f'train/noise_critic_loss'],
				}, step=self.total_timesteps)
				
		if self.total_timesteps % self.eval_interval == 0:
			self.evaluate(self.locals['self'], deterministic=False)
			if self.deterministic_eval:
				self.evaluate(self.locals['self'], deterministic=True)
		return True
	
	def _on_init_train_step(self):
		if self.use_wandb:
			wandb.log({
				"pretrain/ent_coef": self.locals['self'].ent_coef,
				"pretrain/ent_coef": self.locals['self'].logger.name_to_value['train/ent_coef'],
				"pretrain/actor_loss": self.locals['self'].logger.name_to_value['train/actor_loss'],
				"pretrain/critic_loss": self.locals['self'].logger.name_to_value['train/critic_loss'],
				"pretrain/ent_coef_loss": self.locals['self'].logger.name_to_value['train/ent_coef_loss'],
				"pretrain/bc_loss": self.locals['self'].logger.name_to_value['train/bc_loss'],
				"pretrain/gradient_steps": self.init_grad_steps,
			})
			if self.critic_type == 'diffusion_noise':
				wandb.log({
					"pretrain/noise_critic_loss": self.locals['self'].logger.name_to_value['train/noise_critic_loss'],
				})
			self.log_count += 1
			self.init_grad_steps += self.utd
			if self.init_grad_steps % self.eval_interval == 0:
				self.evaluate(self.locals['self'], deterministic=False, pretrain=True)
				# self.evaluate(self.locals['self'], deterministic=False, sample_noise=True, pretrain=True)

	def evaluate(self, agent, deterministic=False, pretrain=False, sample_noise=False):
		if self.eval_episodes > 0:
			env = self.logging_env
			with torch.no_grad():
				success, rews = [], []
				for i in range(self.eval_episodes):
					obs = env.reset()
					success_i = np.zeros(obs.shape[0])
					r = []
					done = False
					for _ in range(self.max_steps):
						if self.critic_type == 'standard':
							action, _ = agent.predict(obs, deterministic=deterministic)
						elif self.critic_type == 'diffusion_noise':
							action, _ = agent.predict_diffused(obs, deterministic=deterministic, sample_noise=sample_noise)

						next_obs, reward, done, info = env.step(action)
						obs = next_obs
						success_i[reward > -self.rew_offset] = 1
						r.append(reward)
					success.append(success_i.mean())
					rews.append(np.mean(np.array(r)))
					print(f'eval episode {i} at timestep {self.total_timesteps}')
				success_rate = np.mean(success)
				if self.use_wandb:
					if pretrain:
						name = 'pretrain'
					else:
						name = 'eval'
					if sample_noise:
						wandb.log({
							f"{name}/success_rate_noise": success_rate,
						}, step=self.total_timesteps)
					else:
						if pretrain:
							if deterministic:
								wandb.log({
									f"{name}/success_rate_deterministic": success_rate,
								})
							else:
								wandb.log({
									f"{name}/success_rate": success_rate,
									f"{name}/timesteps": self.total_timesteps,
								})
						else:
							if deterministic:
								wandb.log({
									f"{name}/success_rate_deterministic": success_rate,
								}, step=self.total_timesteps)
							else:
								wandb.log({
									f"{name}/success_rate": success_rate,
									f"{name}/timesteps": self.total_timesteps,
								}, step=self.total_timesteps)
				return success_rate

	def set_timesteps(self, timesteps):
		self.total_timesteps = timesteps


def collect_rollouts(model, env, num_rollouts, max_steps, noise_critic, log_data=True):
	success = []
	act_chunk = None
	obs = env.reset()
	for i in range(num_rollouts):
		done = np.zeros(obs.shape[0], dtype=bool)
		count = 0
		reward_total = None

		# while not done.any():
		for _ in range(max_steps):
			next_obs, reward, done, info, action_diffusion = env.step_rand()
			if act_chunk is None:
				act_chunk = action_diffusion.shape[1]
			action_diffusion = action_diffusion.reshape(-1, action_diffusion.shape[1] * action_diffusion.shape[2])
			if not noise_critic:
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
			obs = next_obs
			count += 1
			if reward_total is None:
				reward_total = reward
			else:
				reward_total += reward
		print(reward_total, np.mean(reward_total > -max_steps))
		success.append(np.mean(reward_total > -max_steps))
	print(f'success rate = {np.mean(success)}')
	if log_data:
		model.replay_buffer.final_offline_step()
	return np.mean(success)




@hydra.main(
	config_path=os.path.join(base_path, "cfg/libero"), config_name="dsrl_online_example", version_base=None
)
def main(cfg: OmegaConf):
	# resolve immediately so all the ${now:} resolvers will use the same time.
	OmegaConf.resolve(cfg)

	unique_job_id = create_unique_job_id(cfg)
	path = os.path.join(cfg.logdir, unique_job_id)
	cfg.logdir = path
	cfg.slurm_job_id = os.environ.get('SLURM_JOB_ID', 'local')
	cfg.job_id = unique_job_id
	if not os.path.exists(path):
		os.makedirs(path)
		resume_job = False
		# save cfg to file
		with open(os.path.join(path, 'config.yaml'), 'w') as f:
			yaml.dump(OmegaConf.to_container(cfg, resolve=True), f, default_flow_style=False)
		print('Created new job directory:', path)
		wandb_metadata = None
	else:
		resume_job = True
		# load cfg from file
		with open(os.path.join(path, 'config.yaml'), 'r') as f:
			saved_cfg = yaml.safe_load(f)
			# Merge saved config with current config (current config takes precedence for non-critical params)
			cfg = OmegaConf.merge(OmegaConf.create(saved_cfg), cfg)
		print('Resuming job from directory:', path)
		
		# Load Wandb metadata
		wandb_metadata = load_wandb_metadata(path)

	random.seed(cfg.seed)
	np.random.seed(cfg.seed)
	torch.manual_seed(cfg.seed)

	if cfg.use_wandb:
		if resume_job and wandb_metadata:
			# Resume existing Wandb run
			print(f"Resuming Wandb run: {wandb_metadata['run_name']} (ID: {wandb_metadata['run_id']})")
			wandb.init(
				project=wandb_metadata['project'],
				id=wandb_metadata['run_id'],  # Use existing run ID
				resume="allow",  # Allow resuming
				name=wandb_metadata['run_name'],  # Keep same name
				group=cfg.wandb.wandb_group,
				monitor_gym=True,
				save_code=True,
				config=OmegaConf.to_container(cfg, resolve=True),
			)
		else:
			# Start new Wandb run
			print("Starting new Wandb run")
			wandb.init(
				project=cfg.wandb.project,
				name=cfg.name,
				group=cfg.wandb.wandb_group,
				monitor_gym=True,
				save_code=True,
				config=OmegaConf.to_container(cfg, resolve=True),
			)
			# Save the metadata for future resumption
			save_wandb_metadata(cfg, path)

	MAX_STEPS = int(cfg.env.max_episode_steps / cfg.act_play)

	num_env = cfg.env.n_envs
	with open('libero_cfg', 'rb') as f:
		cfg_env = pickle.load(f)
	cfg_env.folder = get_libero_path("datasets")
	cfg_env.bddl_folder = get_libero_path("bddl_files")
	cfg_env.init_states_folder = get_libero_path("init_states")
	cfg_env.only_train_history = False
	cfg_env.device = cfg.device
	benchmark = get_benchmark(cfg.env.libero_suite)(cfg_env.data.task_order_index)
	obs_modality=cfg_env.data.obs.modality
	ObsUtils.initialize_obs_utils_with_obs_specs({"obs": obs_modality})
	task = benchmark.get_task(cfg.env.task_id)
	env_arg = {
				"bddl_file_name": os.path.join(
					cfg_env.bddl_folder, task.problem_folder, task.bddl_file
				),
				"camera_heights": cfg_env.data.img_h,
				"camera_widths": cfg_env.data.img_w,
				"render_gpu_device_id": 0
			}
	init_states_path = os.path.join(
				cfg_env.init_states_folder, task.problem_folder, task.init_states_file
			)
	init_states = torch.load(init_states_path)
	init_states = None
	def make_env():
		env = OffScreenRenderEnv(**env_arg)
		wrapper = LiberoGymEnvWrapper(env, init_states=init_states, action_mag=cfg.train.action_magnitude, max_steps=cfg.env.max_episode_steps)
		return wrapper
	
	obs_modality = cfg_env.data.obs.modality
	ObsUtils.initialize_obs_utils_with_obs_specs({"obs": obs_modality})

	env = make_vec_env(make_env, n_envs=num_env, vec_env_cls=SubprocVecEnv)
	agent_path = cfg.base_policy_path
	env = DiffusionPolicyEnvWrapper(env, 
		cfg=cfg_env, 
		num_env=num_env, 
		noise_state=False, 
		standard_actions=(cfg.critic_type == 'diffusion_noise'), 
		action_mag=cfg.train.action_magnitude,
		action_mode="standard",
		action_horizon=cfg.horizon_steps,
		task=task,
		agent_path=agent_path,
		proprio_obs=cfg.use_proprio_obs,
		action_play_horizon=cfg.horizon_steps
		)
	env.seed(cfg.seed+1)

	if cfg.train.activation == 'tanh':
		activation_fn = torch.nn.Tanh
	elif cfg.train.activation == 'relu':
		activation_fn = torch.nn.ReLU
	elif cfg.train.activation == 'silu':
		activation_fn = torch.nn.SiLU
	post_linear_modules = None
	if cfg.train.use_layer_norm > 0:
		post_linear_modules = []
		for _ in range(cfg.train.use_layer_norm):
			post_linear_modules.append(torch.nn.LayerNorm)

	# Define policy network architecture
	net_arch = []
	for _ in range(cfg.train.num_layers):
		net_arch.append(cfg.train.layer_size)
	policy_kwargs = dict(
		net_arch=dict(pi=net_arch, qf=net_arch),
		activation_fn=activation_fn,
		log_std_init=0.0,
		post_linear_modules=post_linear_modules,
		n_critics=cfg.train.n_critics,
		standard_gauss_init=cfg.train.standard_gauss_init,
	)
	replay_buffer_kwargs = dict(
		offline_mix_ratio=cfg.train.offline_mix_ratio,
	)
	if cfg.train.ep_train_freq:
		train_freq = (cfg.train.train_freq, "episode")
	else:
		train_freq = cfg.train.train_freq
	if cfg.critic_type == 'standard':
		model = SAC(
			"MlpPolicy",
			env,
			learning_rate=cfg.train.actor_lr,
			buffer_size=cfg.total_timesteps,      # Replay buffer size
			learning_starts=1,    # How many steps before learning starts (total steps for all env combined)
			batch_size=cfg.train.batch_size,
			tau=cfg.train.tau,                # Target network update rate
			gamma=cfg.train.discount,               # Discount factor
			train_freq=train_freq,             # Update the model every train_freq steps
			gradient_steps=cfg.train.utd,         # How many gradient steps to do at each update
			action_noise=None,        # No additional action noise
			optimize_memory_usage=False,
			ent_coef="auto" if cfg.train.ent_coef == -1 else cfg.train.ent_coef,          # Automatic entropy tuning
			target_update_interval=1, # Update target network every interval
			target_entropy="auto" if cfg.train.target_ent == -1 else cfg.train.target_ent,    # Automatic target entropy
			use_sde=False,
			sde_sample_freq=-1,
			tensorboard_log=cfg.logdir,
			verbose=1,
			policy_kwargs=policy_kwargs,
			#init_train_steps=cfg.train.init_train_steps,
			actor_gradient_steps=cfg.train.actor_gradient_steps,
			replay_buffer_kwargs=replay_buffer_kwargs,
			action_norm_regularization=cfg.train.action_norm_regularization,
		)
	elif cfg.critic_type == 'diffusion_noise':
		diffusion_policy, chunk_len, act_dim = env.get_diffusion_policy()
		from stable_baselines3 import SACDiffusionNoise
		model = SACDiffusionNoise(
			"MlpPolicy",
			env,
			learning_rate=cfg.train.actor_lr,
			buffer_size=cfg.total_timesteps,      # Replay buffer size
			learning_starts=1,    # How many steps before learning starts (total steps for all env combined)
			batch_size=cfg.train.batch_size,
			tau=cfg.train.tau,                # Target network update rate
			gamma=cfg.train.discount,               # Discount factor
			train_freq=train_freq,             # Update the model every train_freq steps
			gradient_steps=cfg.train.utd,         # How many gradient steps to do at each update
			action_noise=None,        # No additional action noise
			optimize_memory_usage=False,
			ent_coef="auto" if cfg.train.ent_coef == -1 else cfg.train.ent_coef,          # Automatic entropy tuning
			target_update_interval=1, # Update target network every interval
			target_entropy="auto" if cfg.train.target_ent == -1 else cfg.train.target_ent,    # Automatic target entropy
			use_sde=False,
			sde_sample_freq=-1,
			tensorboard_log=cfg.logdir,
			verbose=1,
			policy_kwargs=policy_kwargs,
			init_train_steps=cfg.train.init_train_steps,
			actor_gradient_steps=cfg.train.actor_gradient_steps,
			replay_buffer_kwargs=replay_buffer_kwargs,
			diffusion_policy=diffusion_policy,
			diffusion_act_dim=(chunk_len, act_dim),
			diffusion_critic_grad_steps=cfg.train.noise_critic_grad_steps,
			critic_distill_policy_noise=cfg.train.critic_distill_policy_noise,
			noise_critic_intersperse=cfg.train.noise_critic_intersperse,
			critic_backup_combine_type=cfg.train.critic_backup_combine_type,
			critic_target_ema=cfg.train.critic_target_ema,
		)
	
	# Set up checkpoint callback to save models periodically
	checkpoint_callback = CheckpointCallback(
		save_freq=cfg.save_model_interval, #cfg.eval_interval
		save_path=cfg.logdir+'/checkpoint/',
		name_prefix='ft_policy',
		save_replay_buffer=cfg.save_replay_buffer, #True,
		save_vecnormalize=True,
	)

	num_env_eval = cfg.env.n_eval_envs
	eval_env = make_vec_env(make_env, n_envs=num_env_eval, vec_env_cls=SubprocVecEnv)
	eval_env = DiffusionPolicyEnvWrapper(
		eval_env, 
		cfg=cfg_env, 
		num_env=num_env, 
		noise_state=False, 
		standard_actions=(cfg.critic_type == 'diffusion_noise'), 
		action_mag=cfg.train.action_magnitude,
		action_mode="standard",
		action_horizon=cfg.horizon_steps,
		task=task,
		agent_path=agent_path,
		proprio_obs=cfg.use_proprio_obs,
		action_play_horizon=cfg.horizon_steps
	)
	eval_env.seed(cfg.seed + num_env + 1) 

	logging_callback = CustomWandbCallback(
		action_chunk = cfg.horizon_steps, 
		eval_episodes = int(cfg.num_evals / num_env_eval), 
		log_freq=16, #MAX_STEPS, 
		use_wandb=cfg.use_wandb, 
		name=cfg.name if len(cfg.name) > 0 else None, 
		logging_env=eval_env, 
		eval_interval=cfg.eval_interval,
		train_env=num_env,
		rew_offset=1,
		critic_type=cfg.critic_type,
		max_steps=MAX_STEPS,
		utd=cfg.train.utd,
		deterministic_eval=cfg.deterministic_eval,
	)
	
	 # If resuming, you may want to restore the logging callback state too
	checkpoint_files = []
	if resume_job:
		# Try to find the latest checkpoint to determine training progress
		if os.path.exists(os.path.join(path, 'checkpoint')):
			checkpoint_files = [f for f in os.listdir(os.path.join(path, 'checkpoint')) 
							  if f.startswith('ft_policy_') and f.endswith('_steps.zip')]
		
		if checkpoint_files:
			# Extract step numbers and find the latest
			step_numbers = [int(f.split('_')[-2]) for f in checkpoint_files]
			latest_step = max(step_numbers)
			latest_checkpoint = f"ft_policy_{latest_step}_steps"
			checkpoint_path = os.path.join(path, 'checkpoint', latest_checkpoint)
			replay_buffer = f"ft_policy_replay_buffer_{latest_step}_steps.pkl"
			replay_buffer_path = os.path.join(path, 'checkpoint', replay_buffer)
			
			print(f"Found latest checkpoint: {latest_checkpoint} (step {latest_step})")
			from stable_baselines3.common.save_util import load_from_zip_file, recursive_getattr, recursive_setattr, save_to_zip_file
			# unzip the latest checkpoint
			data, params, pytorch_variables = load_from_zip_file(
				checkpoint_path,
				device=cfg.device,
			)
			# remove _last_obs from data
			if '_last_obs' in data:
				del data['_last_obs']
			if '_last_original_obs' in data:
				del data['_last_original_obs']
			model.__dict__.update(data)
			model._setup_model()
			model.set_parameters(params, exact_match=True, device=cfg.device)
			if pytorch_variables is not None:
				for name in pytorch_variables:
					if pytorch_variables[name] is None:
						continue
					recursive_setattr(model, f"{name}.data", pytorch_variables[name].data)
			model.load_replay_buffer(replay_buffer_path)
			# model.num_timesteps = latest_step
			# import pdb; pdb.set_trace()
			
			# Set the logging callback's timestep counter
			logging_callback.set_timesteps(latest_step * cfg.act_steps + cfg.train.init_rollouts * cfg.env.max_episode_steps * num_env)
			logging_callback.log_count = latest_step // cfg.eval_interval  # Approximate log count
			
			print(f"Successfully loaded model from step {latest_step}")

	if not resume_job or not checkpoint_files:
		if cfg.use_wandb:
			success_rate = collect_rollouts(model, eval_env, int(cfg.num_evals/num_env_eval), MAX_STEPS, cfg.critic_type=='diffusion_noise', log_data=False)
			wandb.log({"eval/success_rate_base_policy": success_rate}, step=0)
		if cfg.train.init_rollouts > 0:
			collect_rollouts(model, env, cfg.train.init_rollouts, MAX_STEPS, cfg.critic_type=='diffusion_noise')	
			logging_callback.set_timesteps(cfg.train.init_rollouts * cfg.env.max_episode_steps * num_env)

	callbacks = [checkpoint_callback, logging_callback]
	model.learn(
		total_timesteps=cfg.total_timesteps,
		callback = callbacks,
		reset_num_timesteps=not resume_job,  # Reset if not resuming
	)

	logging_callback.evaluate(model, deterministic=False)

	# Save the final model
	if len(cfg.name) > 0:
		model.save(cfg.logdir+"/checkpoint/final")

	# Close environment and wandb
	env.close()
	if cfg.use_wandb:
		wandb.finish()


if __name__ == "__main__":
	main()
