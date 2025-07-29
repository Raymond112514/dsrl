import os
if 'SLURM_STEP_GPUS' in os.environ:
	os.environ['EGL_DEVICE_ID'] = os.environ['SLURM_STEP_GPUS']
	os.environ['MUJOCO_EGL_DEVICE_ID'] = os.environ['SLURM_STEP_GPUS']
os.environ["D4RL_SUPPRESS_IMPORT_ERROR"] = "1"
import warnings
warnings.filterwarnings("ignore")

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
from wandb.integration.sb3 import WandbCallback

from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.vec_env import VecEnvWrapper


import cv2
from robomimic_wrapper import RobomimicGymEnvWrapper, DPPODiffusionPolicyEnvWrapper, MujocodppoWrapper, make_robomimic_env
from wandb.integration.sb3 import WandbCallback
import torch.autograd.functional as F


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
		eval_episodes=2, 
		verbose=0, 
		render_env=None, 
		render_interval=1000, 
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
		self.render_env = render_env
		self.render_interval = render_interval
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
		if self.n_calls % self.log_freq == 0:
			if len(self.episode_rewards) > 0:
				if self.use_wandb:
					self.log_count += 1
					wandb.log({
						"train/ep_len_mean": np.mean(self.episode_lengths),
						"train/success_rate": np.sum(self.episode_success) / np.sum(self.episode_completed),
						"train/ep_rew_mean": np.mean(self.episode_rewards),
						"train/rew_mean": np.mean(self.total_reward),
						"train/timesteps": self.total_timesteps,
						"train/ent_coef": self.locals['self'].logger.name_to_value['train/ent_coef'],
						"train/actor_loss": self.locals['self'].logger.name_to_value['train/actor_loss'],
						"train/critic_loss": self.locals['self'].logger.name_to_value['train/critic_loss'],
						"train/ent_coef_loss": self.locals['self'].logger.name_to_value['train/ent_coef_loss'],
					}, step=self.log_count)
					if np.sum(self.episode_completed) > 0:
						wandb.log({
							"train/success_rate": np.sum(self.episode_success) / np.sum(self.episode_completed),
						}, step=self.log_count)
					if self.critic_type == 'diffusion_noise':
						wandb.log({
							"train/noise_critic_loss": self.locals['self'].logger.name_to_value['train/noise_critic_loss'],
						}, step=self.log_count)
				self.episode_rewards = []
				self.episode_lengths = []
				self.success_rate = 0
				self.success_count = 0
				self.total_reward = 0
				self.episode_success = np.zeros(self.train_env)
				self.episode_completed = np.zeros(self.train_env)

		if self.total_timesteps % self.eval_interval == 0:
			self.evaluate(self.locals['self'], deterministic=False)
			if self.deterministic_eval:
				self.evaluate(self.locals['self'], deterministic=True)
			# collect_rollouts(self.locals['self'], self.logging_env, 1)
		if self.n_calls % self.render_interval == 0:
			if self.render_env is not None:
				self.evaluate(self.locals['self'], deterministic=False, render=True)
		return True
	
	def _on_init_train_step(self):
		if self.use_wandb:
			wandb.log({
				"pretrain/ent_coef": self.locals['self'].ent_coef,
				"pretrain/ent_coef": self.locals['self'].logger.name_to_value['train/ent_coef'],
				"pretrain/actor_loss": self.locals['self'].logger.name_to_value['train/actor_loss'],
				"pretrain/critic_loss": self.locals['self'].logger.name_to_value['train/critic_loss'],
				"pretrain/ent_coef_loss": self.locals['self'].logger.name_to_value['train/ent_coef_loss'],
				"pretrain/gradient_steps": self.init_grad_steps,
			}, step=self.log_count)
			if self.critic_type == 'diffusion_noise':
				wandb.log({
					"pretrain/noise_critic_loss": self.locals['self'].logger.name_to_value['train/noise_critic_loss'],
				}, step=self.log_count)
			self.log_count += 1
			self.init_grad_steps += self.utd
			if self.init_grad_steps % 1000 == 0:
				self.evaluate(self.locals['self'], deterministic=False, pretrain=True)

	def evaluate(self, agent, deterministic=False, render=False, pretrain=False):
		if self.eval_episodes > 0:
			if render:
				env = self.render_env
				im_all = []
			else:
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
							action, _ = agent.predict_diffused(obs, deterministic=deterministic)
						# action = np.random.randn(action.shape[0], action.shape[1])
						# action = np.random.randn(10, 7)
						# action = np.repeat(action, 4, axis=1)
						next_obs, reward, done, info = env.step(action)
						obs = next_obs
						success_i[reward > -self.rew_offset] = 1
						r.append(reward)
						if render:
							im = env.get_images()
							im_all.append(im)
					# print(sum(r))
					success.append(success_i.mean())
					rews.append(np.mean(np.array(r)))
					print(f'eval episode {i} at timestep {self.total_timesteps}')
				success_rate = np.mean(success)
				if self.use_wandb and not render:
					if pretrain:
						name = 'pretrain'
					else:
						name = 'eval'
					if deterministic:
						wandb.log({
							f"{name}/success_rate_deterministic": success_rate,
							# "eval/rewards": sum(rews)/len(rews),
							# "eval/timesteps": self.num_timesteps,
						}, step=self.log_count)
					else:
						wandb.log({
							f"{name}/success_rate": success_rate,
							f"{name}/timesteps": self.total_timesteps,
							# "eval/timesteps": self.num_timesteps,
						}, step=self.log_count)
			if render:
				fps = 25
				if not os.path.exists(f'./videos/{self.name}/logcount{self.log_count}'):
					os.makedirs(f'./videos/{self.name}/logcount{self.log_count}')
				for i in range(len(im_all[0])):
					out = cv2.VideoWriter(f'./videos/{self.name}/logcount{self.log_count}/video{i}.mp4', cv2.VideoWriter_fourcc(*'mp4v'), fps, (im_all[0][0].shape[1], im_all[0][0].shape[0]), True)
					for j in range(len(im_all)):
						frame = im_all[j][i]
						frame = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
						out.write(frame)
					out.release()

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
				if 'window_transitions' in info[0].keys() and noise_critic:
					for k in range(len(info[0]['window_transitions'])):
						window_obs = np.zeros((len(info), info[0]['window_transitions'][k]['obs'].shape[0]))
						window_next_obs = np.zeros((len(info), info[0]['window_transitions'][k]['obs'].shape[0]))
						window_act = np.zeros((len(info), info[0]['window_transitions'][k]['action'].shape[0]))
						window_rew = np.zeros(len(info))
						window_done = np.zeros(len(info)).astype(int)
						for j in range(len(info)):
							window_obs[j] = info[j]['window_transitions'][k]['obs']
							window_next_obs[j] = info[j]['window_transitions'][k]['next_obs']
							window_act[j] = info[j]['window_transitions'][k]['action']
							window_done[j] = info[j]['window_transitions'][k]['done']
							window_rew[j] = info[j]['window_transitions'][k]['rew']
						if not np.max(window_done):
							model.replay_buffer.add(
								obs=window_obs,
								next_obs=window_next_obs,
								action=window_act,
								reward=window_rew,
								done=window_done,
								infos=[{}] * len(info),
							)

			obs = next_obs
			count += 1
			if reward_total is None:
				reward_total = reward
			else:
				reward_total += reward
		# print(reward_total, np.mean(reward_total > -max_steps*act_chunk))
		success.append(np.mean(reward_total > -max_steps*act_chunk))
	# print(f'success rate = {np.mean(success)}')
	if log_data:
		model.replay_buffer.final_offline_step()
	return np.mean(success)


def load_offline_data(model, offline_data_path, n_env):
	offline_data = np.load(offline_data_path)
	obs = offline_data['states']
	next_obs = offline_data['states_next']
	actions = offline_data['actions']
	rewards = offline_data['rewards']
	terminals = offline_data['terminals']
	for i in range(int(obs.shape[0]/n_env)):
		model.replay_buffer.add(
					obs=obs[n_env*i:n_env*i+n_env],
					next_obs=next_obs[n_env*i:n_env*i+n_env],
					action=actions[n_env*i:n_env*i+n_env],
					reward=rewards[n_env*i:n_env*i+n_env],
					done=terminals[n_env*i:n_env*i+n_env],
					infos=[{}] * n_env,
				)
	model.replay_buffer.final_offline_step()



class QGuidance:
	def __init__(self, critic):
		self.critic = critic

	def _forward_grad(self, obs, action):
		action_grad = torch.tensor(action.clone().detach(), requires_grad=True)
		q_val = torch.mean(torch.cat(self.critic(obs, action_grad), dim=1), dim=1)
		return q_val, action_grad
	

	def get_grad2(self, obs, action):
		def q_function(act):
			q_val = torch.mean(torch.cat(self.critic(obs, act), dim=1), dim=1)
			return q_val
		
		# Compute Jacobian: each row i contains gradient of q_val[i] w.r.t. action[i, :]
		jacobian = F.jacobian(q_function, action)
		
		# Extract diagonal blocks to get n x m matrix
		n, m = action.shape
		act_grad = torch.zeros_like(action)
		for i in range(n):
			act_grad[i] = jacobian[i, i]
		
		return act_grad.detach()
	
	def get_grad(self, obs, action):
		# n = q_val.shape[0]
		n = action.shape[0]
    
		# Compute gradients for all elements at once
		# grad_outputs = torch.eye(n, device=q_val.device, dtype=q_val.dtype)
		
		# act_grad = torch.autograd.grad(
		# 	outputs=q_val,
		# 	inputs=action_grad,
		# 	grad_outputs=torch.zeros_like(action_grad),
		# 	retain_graph=False,
		# 	create_graph=False
		# )[0]
		act_grad = torch.zeros_like(action)
		for i in range(n):
			q_val, action_grad = self._forward_grad(obs[i][None], action[i][None])
			act_grad[i] = torch.autograd.grad(outputs=q_val, inputs=action_grad)[0]
		
		# act_grad2 = self.get_grad2(obs, action)
		# print(torch.linalg.norm(act_grad - act_grad2) / torch.linalg.norm(act_grad))
		return act_grad.detach()

@hydra.main(
	config_path=os.path.join(base_path, "cfg/robomimic"), config_name="ft_sac_diffusion.yaml", version_base=None
)
def main(cfg: OmegaConf):
	# resolve immediately so all the ${now:} resolvers will use the same time.
	OmegaConf.resolve(cfg)

	random.seed(cfg.seed)
	np.random.seed(cfg.seed)
	torch.manual_seed(cfg.seed)

	if cfg.use_wandb:
		# Initialize wandb
		wandb.init(
			project=cfg.wandb.project,
			name=cfg.name,
			group=cfg.wandb_group,
			monitor_gym=True,
			save_code=True,
			config=OmegaConf.to_container(cfg, resolve=True),
		)

	MAX_STEPS = int(cfg.env.max_episode_steps / cfg.act_play)

	num_env = cfg.env.n_envs
	def make_env():
		env = make_robomimic_env(max_episode_steps=cfg.env.max_episode_steps, env=cfg.env_name, normalization_path=cfg.normalization_path, low_dim_keys=cfg.env.wrappers.robomimic_lowdim.low_dim_keys)
		env = MujocodppoWrapper(env, cfg.normalization_path, reward_offset=cfg.env.reward_offset)
		wrapper = RobomimicGymEnvWrapper(env, action_mag=cfg.train.action_magnitude, max_episode_steps=cfg.env.max_episode_steps, sliding_window_len=cfg.horizon_steps)
		return wrapper
	
	def make_render_env():
		env = make_robomimic_env(max_episode_steps=cfg.env.max_episode_steps, render=True, env=cfg.env_name, normalization_path=cfg.normalization_path, low_dim_keys=cfg.env.wrappers.robomimic_lowdim.low_dim_keys)
		env = MujocodppoWrapper(env, cfg.normalization_path, reward_offset=cfg.env.reward_offset)
		wrapper = RobomimicGymEnvWrapper(env, action_mag=cfg.train.action_magnitude, max_episode_steps=cfg.env.max_episode_steps)
		return wrapper

	env = make_vec_env(make_env, n_envs=num_env, vec_env_cls=SubprocVecEnv)
	# env = make_vec_env(make_env, n_envs=num_env, vec_env_cls=DummyVecEnv)
	env = DPPODiffusionPolicyEnvWrapper(env, cfg=cfg, num_env=num_env, noise_state=cfg.train.noise_state, standard_actions=cfg.env.standard_actions, action_mag=cfg.train.action_magnitude)
	env.seed(cfg.seed + 1)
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
			buffer_size=10000000,      # Replay buffer size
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
			action_norm_regularization=cfg.train.action_norm_regularization,
		)
	elif cfg.critic_type == 'diffusion_noise':
		diffusion_policy, chunk_len, act_dim = env.get_diffusion_policy()
		if cfg.noise_critic_type == 'optimized':
			from stable_baselines3 import SACDiffusionNoiseOptimized as SACDiffusionNoise
		else:
			from stable_baselines3 import SACDiffusionNoise
		model = SACDiffusionNoise(
			"MlpPolicy",
			env,
			learning_rate=cfg.train.actor_lr,
			buffer_size=20000000,      # Replay buffer size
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
		)

	critic = model.critic
	# load_path = '/home/ajwagen/research/exploratory_bc/diffusion_rl/logs/robomimic-finetune-rebuttal/robomimic_lift_diffusion_noise_critic_final/2025-06-26_11-01-02_59/checkpoint/policy.pth'
	load_path = '/home/ajwagen/research/exploratory_bc/diffusion_rl/logs/robomimic-finetune-rebuttal/can_brc5/policy.pth'
	checkpoint = torch.load(load_path, map_location='cpu')
	if isinstance(checkpoint, dict) and 'state_dict' in checkpoint:
		full_state_dict = checkpoint['state_dict']
	elif isinstance(checkpoint, dict) and 'policy' in checkpoint:
		full_state_dict = checkpoint['policy']
	else:
		full_state_dict = checkpoint

	critic_state_dict = critic.state_dict()

	# Filter the loaded state dict to only include critic parameters
	critic_filtered_state_dict = {}
	for name, param in full_state_dict.items():
		# Check if this parameter name exists in the critic
		if name in critic_state_dict:
			critic_filtered_state_dict[name] = param
		# Alternative: filter by parameter name prefix if critic params have a specific prefix
		elif name.startswith('critic.'):
			# Remove the 'critic.' prefix if needed
			critic_param_name = name.replace('critic.', '')
			if critic_param_name in critic_state_dict:
				critic_filtered_state_dict[critic_param_name] = param

	# Load only the critic parameters
	critic.load_state_dict(critic_filtered_state_dict, strict=False)

	obs = torch.randn(5, 23).to(device='cuda', dtype=torch.float32)
	act = torch.randn(5, 28).to(device='cuda', dtype=torch.float32)
	# q_vals = critic(obs, act)
	q_guidance = QGuidance(critic)
	grad = q_guidance.get_grad(obs, act)
	env.add_diffusion_guidance(q_guidance, 0.05)
	model = SACDiffusionNoise(
			"MlpPolicy",
			env,
			learning_rate=cfg.train.actor_lr,
			buffer_size=20000000,      # Replay buffer size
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
		)

	# Set up checkpoint callback to save models periodically
	checkpoint_callback = CheckpointCallback(
		save_freq=cfg.save_model_interval, #cfg.eval_interval
		save_path=cfg.logdir+'/checkpoint/',
		name_prefix='ft_policy',
		save_replay_buffer=cfg.save_replay_buffer, #True,
		save_vecnormalize=True,
	)

	num_env_eval = 50
	eval_env = make_vec_env(make_env, n_envs=num_env_eval, vec_env_cls=SubprocVecEnv)
	eval_env = DPPODiffusionPolicyEnvWrapper(eval_env, cfg=cfg, num_env=num_env_eval, noise_state=cfg.train.noise_state, standard_actions=cfg.env.standard_actions, action_mag=cfg.train.action_magnitude)
	eval_env.seed(cfg.seed + num_env + 1) 

	guidance_weight = [0.1, 0.05, 0.01]
	performance = []
	for i in range(len(guidance_weight)):
		w = guidance_weight[i]
		# w = 0
		eval_env.add_diffusion_guidance(q_guidance, w)
		render_env = None
		num_rollouts = 4
		success_rate = collect_rollouts(model, eval_env, num_rollouts, MAX_STEPS, cfg.critic_type=='diffusion_noise', log_data=False)
		performance.append(success_rate)
		print(f'guidance weight {w}, success rate {success_rate}')

	'''
	guidance weight 1, success rate 0.11
	guidance weight 0.75, success rate 0.14
	guidance weight 0.5, success rate 0.25
	guidance weight 0.25, success rate 0.4
	guidance weight 0.1, success rate 0.44999999999999996
	guidance weight 0.05, success rate 0.53
	guidance weight 0.01, success rate 0.44


	CHECKPOINT 1:
	guidance weight 1, success rate 0.025
	guidance weight 0.5, success rate 0.12
	guidance weight 0.1, success rate 0.53
	guidance weight 0.05, success rate 0.53
	guidance weight 0.01, success rate 0.475

	CHECKPOINT 2:
	guidance weight 0.15, success rate 0.46499999999999997                                                                                                                                     
	guidance weight 0.1, success rate 0.54
	guidance weight 0.05, success rate 0.555
	guidance weight 0.01, success rate 0.525

	CHECKPOINT 3:
	guidance weight 0.1, success rate 0.49
	guidance weight 0.05, success rate 0.525
	guidance weight 0.01, success rate 0.475

	CHECKPOINT 4:
	guidance weight 0.1, success rate 0.46499999999999997
	guidance weight 0.05, success rate 0.5
	guidance weight 0.01, success rate 0.43

	CHECKPOINT 5:
	guidance weight 0.1, success rate 0.47
	guidance weight 0.05, success rate 0.52
	guidance weight 0.01, success rate 0.45

	500 trials, guidance 0.05 - success rate 0.48
	500 trials, no guidance - 0.456
	'''

	# render_env = make_vec_env(make_render_env, n_envs=num_env_eval, vec_env_cls=DummyVecEnv)
	# render_env.render_mode = "rgb_array"
	# render_env = DPPODiffusionPolicyEnvWrapper(render_env, cfg=cfg, num_env=num_env_eval, noise_state=cfg.train.noise_state, standard_actions=cfg.env.standard_actions, action_mag=cfg.train.action_magnitude)
	
	# print('success rate before training', success_rate)
	import pdb; pdb.set_trace()

if __name__ == "__main__":
	main()

