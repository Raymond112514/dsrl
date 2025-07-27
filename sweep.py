import os
import warnings
warnings.filterwarnings("ignore")
import math
import torch
import random
import wandb
import numpy as np
import hydra
from hydra import initialize, compose
from omegaconf import OmegaConf
import moviepy
import imageio
import sys
from stable_baselines3 import SAC, SACDiffusionNoise
from stable_baselines3.common.callbacks import CheckpointCallback, BaseCallback
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import SubprocVecEnv, DummyVecEnv
from robomimic_wrapper import DiffusionPolicyEnvWrapper, ObservationWrapper, ActionChunkWrapper, make_robomimic_env, make_robomimic_env_image, ImageObservationWrapper
from functools import partial

OmegaConf.register_new_resolver("eval", eval, replace=True)
OmegaConf.register_new_resolver("round_up", math.ceil)
OmegaConf.register_new_resolver("round_down", math.floor)

base_path = os.path.dirname(os.path.abspath(__file__))

OBS_DIMS = {"lift": 19, "can": 23, "square": 23}

class CustomWandbCallback(BaseCallback):
	def __init__(self, 
		action_chunk=4, 
		log_freq=1000,
		use_wandb=True, 
		eval_env=None, 
		eval_interval=70, 
		eval_episodes=2, 
		verbose=0, 
		rew_offset=0, 
		num_train_env=1,
		critic_type='dsrl_sac',
		max_steps=-1,
		deterministic_eval=False,
	):
		super().__init__(verbose)
		self.action_chunk = action_chunk
		self.log_freq = log_freq
		self.episode_rewards = []
		self.episode_lengths = []
		self.use_wandb = use_wandb
		self.eval_env = eval_env
		self.eval_episodes = eval_episodes
		self.eval_interval = eval_interval
		self.log_count = 0
		self.total_reward = 0
		self.rew_offset = rew_offset
		self.total_timesteps = 0
		self.num_train_env = num_train_env
		self.episode_success = np.zeros(self.num_train_env)
		self.episode_completed = np.zeros(self.num_train_env)
		self.critic_type = critic_type
		self.max_steps = max_steps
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
		self.total_timesteps += self.action_chunk * self.model.n_envs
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
					if self.critic_type == 'dsrl_na':
						wandb.log({
							"train/noise_critic_loss": self.locals['self'].logger.name_to_value['train/noise_critic_loss'],
						}, step=self.log_count)
				self.episode_rewards = []
				self.episode_lengths = []
				self.total_reward = 0
				self.episode_success = np.zeros(self.num_train_env)
				self.episode_completed = np.zeros(self.num_train_env)

		if self.total_timesteps % self.eval_interval == 0:
			self.evaluate(self.locals['self'], deterministic=False)
			if self.deterministic_eval:
				self.evaluate(self.locals['self'], deterministic=True)
		return True
	
	def evaluate(self, agent, deterministic=False, pretrain=False):
		if self.eval_episodes > 0:
			env = self.eval_env
			with torch.no_grad():
				success, rews = [], []
				frames = []
				for i in range(self.eval_episodes):
					obs, info = env.reset()
					success_i = np.zeros(obs.shape[0])
					r = []
					for _ in range(self.max_steps):
						#imageio.imsave("image.png", info[0]['image'])
						if i < 5:
							frames.append(info[0]['image'])
						if self.critic_type == 'dsrl_sac':
							action, _ = agent.predict(obs, deterministic=deterministic)
						elif self.critic_type == 'dsrl_na':
							action, _ = agent.predict_diffused(obs, deterministic=deterministic)
						next_obs, reward, done, info = env.step(action)
						obs = next_obs
						success_i[reward > -self.rew_offset] = 1
						r.append(reward)
					success.append(success_i.mean())
					rews.append(np.mean(np.array(r)))
					print(f'eval episode {i} at timestep {self.total_timesteps}')
				success_rate = np.mean(success)
				if self.use_wandb:
					frames = np.array(frames)
					front = frames[:, :128, :, :]
					wrist = frames[:, 128:, :, :]
					frames = np.concatenate([front, wrist], axis=2)
					frames = frames.transpose(0, 3, 1, 2)
					wandb.log({"eval/video": wandb.Video(frames, fps=30, format="mp4")}, step=self.log_count)
					if pretrain:
						name = 'pretrain'
					else:
						name = 'eval'
					if deterministic:
						wandb.log({
							f"{name}/success_rate_deterministic": success_rate,
						}, step=self.log_count)
					else:
						wandb.log({
							f"{name}/success_rate": success_rate,
							f"{name}/timesteps": self.total_timesteps,
						}, step=self.log_count)

	def set_timesteps(self, timesteps):
		self.total_timesteps = timesteps

def collect_rollouts(model, env, num_rollouts, max_steps, noise_critic, log_data=True):
	success = []
	act_chunk = None
	obs, _ = env.reset()
	for i in range(num_rollouts):
		done = np.zeros(obs.shape[0], dtype=bool)
		count = 0
		reward_total = None

		# while not done.any():
		for _ in range(max_steps):
			next_obs, reward, done, info, action_diffusion = env.step_rand()
			#print(f"Reward: {reward}")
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
		success.append(np.mean(reward_total > -max_steps*act_chunk))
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

def main():
	config_name = sys.argv[1] if len(sys.argv) > 1 else None
	if config_name is None:
		raise ValueError("Usage: python script.py <config_name_without_yaml_extension>")

	config_path = "cfg/sweep"
	with initialize(version_base=None, config_path=config_path):
		cfg = compose(config_name=f"{config_name}.yaml")
	print(f"Running config: {config_name}")

	OmegaConf.resolve(cfg)

	#config_name = sys.argv[1] if len(sys.argv) > 1 else None
	label_type = sys.argv[2] if len(sys.argv) > 2 else None
	reward_model_update_freq = int(sys.argv[3]) if len(sys.argv) > 3 else None
	exploration_model_update_freq = int(sys.argv[4]) if len(sys.argv) > 4 else None
	seed = int(sys.argv[5]) if len(sys.argv) > 5 else 0
	utd = int(sys.argv[6]) if len(sys.argv) > 6 else cfg.train.utd
	noise_critic_steps = int(sys.argv[7]) if len(sys.argv) > 7 else cfg.train.noise_critic_grad_steps
	action_magnitude = int(sys.argv[8]) if len(sys.argv) > 8 else cfg.train.action_magnitude
	print(f"Running with utd: {utd}, noise_critic_steps: {noise_critic_steps}, action_magnitude: {action_magnitude}")

	random.seed(seed)
	np.random.seed(seed)
	torch.manual_seed(seed)

	if cfg.use_wandb:
		# Initialize wandb
		wandb.init(
			project=cfg.wandb.project,
			name=cfg.name,
			group=cfg.wandb.group,
			monitor_gym=True,
			save_code=True,
			config=OmegaConf.to_container(cfg, resolve=True),
		)

	MAX_STEPS = int(cfg.env.max_episode_steps / cfg.act_steps)
	wandb.config.label_type = label_type
	wandb.config.reward_model_update_freq = reward_model_update_freq
	wandb.config.exploration_model_update_freq = exploration_model_update_freq
	wandb.config.actual_utd = utd
	wandb.config.actual_noise_critic_step = noise_critic_steps
	wandb.config.actual_action_magnitude = action_magnitude

	num_env = cfg.env.n_envs
	def make_env(shaped_rewards):
		env = make_robomimic_env_image(env=cfg.env_name, normalization_path=cfg.normalization_path, low_dim_keys=cfg.env.wrappers.robomimic_lowdim.low_dim_keys, dppo_path=cfg.dppo_path, shaped_rewards=shaped_rewards, obs_dim=OBS_DIMS[cfg.env_name])
		env = ObservationWrapper(env, reward_offset=cfg.env.reward_offset)
		wrapper = ActionChunkWrapper(env, action_mag=action_magnitude, max_episode_steps=cfg.env.max_episode_steps)
		return wrapper

	env = make_vec_env(partial(make_env, shaped_rewards=False), n_envs=num_env, vec_env_cls=SubprocVecEnv) #(4, 256, 128, 3), (4, 23)
	env = ImageObservationWrapper(env)
	env = DiffusionPolicyEnvWrapper(env, cfg=cfg, num_env=num_env)
 
	env.seed(seed + 1)
	if cfg.train.activation == 'tanh':
		activation_fn = torch.nn.Tanh
	elif cfg.train.activation == 'relu':
		activation_fn = torch.nn.ReLU
	elif cfg.train.activation == 'silu':
		activation_fn = torch.nn.SiLU
	post_linear_modules = None
	if cfg.train.use_layer_norm:
		post_linear_modules = [torch.nn.LayerNorm]

	# Define policy network architecture
	net_arch = [cfg.train.layer_size for _ in range(cfg.train.num_layers)]
	policy_kwargs = dict(
		net_arch=dict(pi=net_arch, qf=net_arch),
		activation_fn=activation_fn,
		log_std_init=0.0,
		post_linear_modules=post_linear_modules,
		n_critics=cfg.train.n_critics,
	)
	replay_buffer_kwargs = dict(
		offline_mix_ratio=cfg.train.offline_mix_ratio,
	)
	if cfg.critic_type == 'dsrl_sac':
		model = SAC(
			"MlpPolicy",
			env,
			learning_rate=cfg.train.actor_lr,
			buffer_size=100000,  # Replay buffer size
			learning_starts=1,  # How many steps before learning starts (total steps for all env combined)
			batch_size=cfg.train.batch_size,
			tau=cfg.train.tau,  # Target network update rate
			gamma=cfg.train.discount,  # Discount factor
			train_freq=cfg.train.train_freq,  # Update the model every train_freq steps
			gradient_steps=cfg.train.utd,  # How many gradient steps to do at each update
			action_noise=None,  # No additional action noise
			optimize_memory_usage=False,
			ent_coef="auto" if cfg.train.ent_coef == -1 else cfg.train.ent_coef,  # Automatic entropy tuning
			target_update_interval=1,  # Update target network every interval
			target_entropy="auto" if cfg.train.target_ent == -1 else cfg.train.target_ent,  # Automatic target entropy
			use_sde=False,
			sde_sample_freq=-1,
			tensorboard_log=cfg.logdir,
			verbose=1,
			policy_kwargs=policy_kwargs,
			actor_gradient_steps=cfg.train.actor_gradient_steps,
			replay_buffer_kwargs=replay_buffer_kwargs,
			env_name=cfg.env_name,
			label_type=label_type,
			reward_model_update_freq=reward_model_update_freq,
			exploration_model_update_freq=exploration_model_update_freq
		)
	elif cfg.critic_type == 'dsrl_na':
		diffusion_policy, chunk_len, act_dim = env.get_diffusion_policy()
		model = SACDiffusionNoise(
			"MlpPolicy",
			env,
			learning_rate=cfg.train.actor_lr,
			buffer_size=20000000,  # Replay buffer size
			learning_starts=1,  # How many steps before learning starts (total steps for all env combined)
			batch_size=cfg.train.batch_size,
			tau=cfg.train.tau,  # Target network update rate
			gamma=cfg.train.discount,  # Discount factor
			train_freq=cfg.train.train_freq,  # Update the model every train_freq steps
			gradient_steps=utd,  # How many gradient steps to do at each update
			action_noise=None,  # No additional action noise
			optimize_memory_usage=False,
			ent_coef="auto" if cfg.train.ent_coef == -1 else cfg.train.ent_coef,  # Automatic entropy tuning
			target_update_interval=1,  # Update target network every interval
			target_entropy="auto" if cfg.train.target_ent == -1 else cfg.train.target_ent,  # Automatic target entropy
			use_sde=False,
			sde_sample_freq=-1,
			tensorboard_log=cfg.logdir,
			verbose=1,
			policy_kwargs=policy_kwargs,
			actor_gradient_steps=cfg.train.actor_gradient_steps,
			replay_buffer_kwargs=replay_buffer_kwargs,
			diffusion_policy=diffusion_policy,
			diffusion_act_dim=(chunk_len, act_dim),
			diffusion_critic_grad_steps=noise_critic_steps,
			critic_backup_combine_type=cfg.train.critic_backup_combine_type,
			env_name=cfg.env_name,
			label_type=label_type,
			reward_model_update_freq=reward_model_update_freq,
			exploration_model_update_freq=exploration_model_update_freq
		)

	# Set up checkpoint callback to save models periodically
	checkpoint_callback = CheckpointCallback(
		save_freq=cfg.save_model_interval,  # cfg.eval_interval
		save_path=cfg.logdir + '/checkpoint/',
		name_prefix='ft_policy',
		save_replay_buffer=cfg.save_replay_buffer,  # True,
		save_vecnormalize=True,
	)
 
	num_env_eval = 25
	eval_env = make_vec_env(partial(make_env, shaped_rewards=False), n_envs=num_env_eval, vec_env_cls=SubprocVecEnv)
	eval_env = ImageObservationWrapper(eval_env)
	eval_env = DiffusionPolicyEnvWrapper(eval_env, cfg=cfg, num_env=num_env_eval)
	eval_env.seed(seed + num_env + 1) 

	if cfg.use_wandb:
		success_rate = collect_rollouts(model, eval_env, 8, MAX_STEPS, cfg.critic_type=='dsrl_na', log_data=False)
		wandb.log({"eval/success_rate_base_policy": success_rate}, step=0)

	logging_callback = CustomWandbCallback(action_chunk = cfg.act_steps, 
										eval_episodes = int(cfg.num_evals / num_env_eval), 
										log_freq=MAX_STEPS, 
										use_wandb=cfg.use_wandb, 
										eval_env=eval_env, 
										eval_interval=cfg.eval_interval,
										num_train_env=num_env,
										rew_offset=cfg.env.reward_offset,
										critic_type=cfg.critic_type,
										max_steps=MAX_STEPS,
										deterministic_eval=cfg.deterministic_eval,
										)

	logging_callback.evaluate(model, deterministic=False)
	if cfg.deterministic_eval:
		logging_callback.evaluate(model, deterministic=True)
	logging_callback.log_count += 1

	if cfg.load_offline_data:
		load_offline_data(model, cfg.offline_data_path, num_env)
	if cfg.train.init_rollouts > 0:
		collect_rollouts(model, env, cfg.train.init_rollouts, MAX_STEPS, cfg.critic_type=='dsrl_na')	
		logging_callback.set_timesteps(cfg.train.init_rollouts * cfg.env.max_episode_steps * num_env)
		if label_type in ["vlm_rewards", "gated_rnd_bonus"]:
			for i in range(5):
				model.sample_preference(100)

	callbacks = [checkpoint_callback, logging_callback]
	# Train the agent
	model.learn(
		total_timesteps=20000000,
		callback = callbacks
	)

	# Save the final model
	if len(cfg.name) > 0:
		model.save(cfg.logdir+"/checkpoint/final")

	# Close environment and wandb
	env.close()
	if cfg.use_wandb:
		wandb.finish()

if __name__ == "__main__":
	main()
