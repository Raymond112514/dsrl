import os
import numpy as np
from omegaconf import OmegaConf
import torch
import hydra
import sys
import gym
import gymnasium
from gymnasium import spaces
from stable_baselines3.common.vec_env import VecEnvWrapper
# sys.path.append('../dppo_modified')
import json

def print_green(text):
	print(f"\033[92m{text}\033[0m")

from env.gym_utils.wrapper import wrapper_dict
import robomimic.utils.env_utils as EnvUtils
import robomimic.utils.obs_utils as ObsUtils

def make_robomimic_env(render=False, env='square', normalization_path=None, low_dim_keys=None, dppo_path=None, eval=False):
	wrappers = OmegaConf.create({
		'robomimic_lowdim': {
			'normalization_path': normalization_path,
			'low_dim_keys': low_dim_keys,
		},
	})
	obs_modality_dict = {
		"low_dim": (
			wrappers.robomimic_image.low_dim_keys
			if "robomimic_image" in wrappers
			else wrappers.robomimic_lowdim.low_dim_keys
		),
		"rgb": (
			wrappers.robomimic_image.image_keys
			if "robomimic_image" in wrappers
			else None
		),
	}
	if obs_modality_dict["rgb"] is None:
		obs_modality_dict.pop("rgb")
	ObsUtils.initialize_obs_modality_mapping_from_dict(obs_modality_dict)
	robomimic_env_cfg_path = f'{dppo_path}/cfg/robomimic/env_meta/{env}.json'
	with open(robomimic_env_cfg_path, "r") as f:
		env_meta = json.load(f)
	env_meta["reward_shaping"] = False
	env = EnvUtils.create_env_from_metadata(
		env_meta=env_meta,
		render=False,
		render_offscreen=render,
		use_image_obs=False,
	)
	env.env.hard_reset = False
	for wrapper, args in wrappers.items():
		env = wrapper_dict[wrapper](env, **args)
	return env

def make_robomimic_env_image(env='square', normalization_path=None, low_dim_keys=None, dppo_path=None, shaped_rewards=False, obs_dim=23):
  shape_meta = {
    "obs": {
        "agentview_image": {
            "shape": (3, 128, 128),
            "type": "rgb"
        },
        "robot0_eye_in_hand_image": {
            "shape": (3, 128, 128),
            "type": "rgb"
        },
        "robot0_eef_pos": {
            "shape": (3,)
        },
        "robot0_eef_quat": {
            "shape": (4,)
        },
        "robot0_gripper_qpos": {
            "shape": (2,)
        }
    },
    "action": {
        "shape": (7,)
    }
}
  wrappers = OmegaConf.create({
		'robomimic_image': {
			'normalization_path': normalization_path,
			'low_dim_keys': low_dim_keys,
			'image_keys': ['agentview_image', 'robot0_eye_in_hand_image'],
			'shape_meta': shape_meta,
			'render_camera_name': ['agentview', 'robot0_eye_in_hand'],
                        'obs_dim': obs_dim
		},
	})
  obs_modality_dict = {
		"low_dim": (
			wrappers.robomimic_image.low_dim_keys
			if "robomimic_image" in wrappers
			else wrappers.robomimic_lowdim.low_dim_keys
		),
		"rgb": (
			wrappers.robomimic_image.image_keys
			if "robomimic_image" in wrappers
			else None
		),
	}
  ObsUtils.initialize_obs_modality_mapping_from_dict(obs_modality_dict)
  robomimic_env_cfg_path = f'{dppo_path}/cfg/robomimic/env_meta/{env}-img.json'
  with open(robomimic_env_cfg_path, "r") as f:
      env_meta = json.load(f)
  del env_meta['env_kwargs']['camera_names']
  env_meta['env_kwargs']['camera_heights'] = 128
  env_meta['env_kwargs']['camera_widths'] = 128
  env_meta['env_kwargs']['camera_names'] = ['agentview', 'robot0_eye_in_hand']
  env_meta['env_kwargs']['reward_shaping'] = shaped_rewards
  env = EnvUtils.create_env_from_metadata(
      env_meta=env_meta,
      render=False,
      render_offscreen=True,
      use_image_obs=True,
      )
  env.env.hard_reset = False
  for wrapper, args in wrappers.items():
      env = wrapper_dict[wrapper](env, **args)
  obs = env.reset()
  #import imageio
  #print(obs)
  #imageio.imsave("im2.png", obs['rgb'])
  return env

class ObservationWrapper(gym.Env):
	def __init__(
		self,
		env,
		reward_offset=1,
	):
		self.env = env
		self.action_space = env.action_space
		self.observation_space = env.observation_space
		self.reward_offset = reward_offset

	def seed(self, seed=None):
		if seed is not None:
			np.random.seed(seed=seed)
		else:
			np.random.seed()

	def reset(self, **kwargs):
		"""Ignore passed-in arguments like seed"""
		options = kwargs.get("options", {})
		new_seed = options.get("seed", None)
		if new_seed is not None:
			self.seed(seed=new_seed)
		obs = self.env.reset()
		return obs

	def step(self, action):
		obs, reward, done, info = self.env.step(action)
		reward = (reward - self.reward_offset)
		return obs, reward, done, info

	def render(self, **kwargs):
		return self.env.render()

class ActionChunkWrapper(gymnasium.Env):
	def __init__(self, env, action_mag=3, max_episode_steps=300):
		self.max_episode_steps = max_episode_steps
		self.env = env
		self.count = 0
		self.render_mode = None
		act_dim = self.env.action_space.shape[0]
		action_space = spaces.Box(
			low=-action_mag*np.ones(act_dim),
			high=action_mag*np.ones(act_dim),
			dtype=np.float32
		)
		self.action_space = action_space
		self.act_dim = act_dim
		obs_dim = self.env.observation_space['state'].shape[0]
		# observation_space = spaces.Box(
		# 	low=-np.ones(obs_dim),
		# 	high=np.ones(obs_dim),
		# 	dtype=np.float32
		# )
		self.observation_space = self.env.observation_space
		self.obs_dim = obs_dim
		# self.observation_space = observation_space

	def reset(self, seed=0):
		obs = self.env.reset()
		self.count = 0
		return obs, {}
	
	def step(self, action):
		if len(action.shape) > 1:
			obs_ = []
			reward_ = []
			done_ = []
			info_ = []
			done_i = False
			for i in range(action.shape[0]):
				self.count += 1
				obs_i, reward_i, done_i, info_i = self.env.step(action[i])
				obs_.append(obs_i)
				reward_.append(reward_i)
				done_.append(done_i)
				info_.append(info_i)

			obs = obs_[-1]
			reward = sum(reward_)
			done = np.max(done_)
			info = info_[-1]
		else:
			obs, reward, done, info = self.env.step(action)
			self.count += 1
		if self.count >= self.max_episode_steps:
			done = True
		if done:
			info['terminal_observation'] = obs
		return obs, reward, done, False, info

	def render(self):
		return self.env.render()
	
	def close(self):
		return

class DiffusionPolicyEnvWrapper(VecEnvWrapper):
	def __init__(self, env, cfg=None, num_env=1):
		super().__init__(env)
		self.obs = None
		self.num_env = num_env
		self.cfg = cfg
		self.critic_type = cfg.critic_type
		self.action_horizon = cfg.act_steps
		self.action_mag = cfg.train.action_magnitude
		self.action_dim = env.action_space.shape[0]
		action_space = spaces.Box(
			low=-cfg.train.action_magnitude*np.ones(self.action_dim*self.action_horizon),
			high=cfg.train.action_magnitude*np.ones(self.action_dim*self.action_horizon),
			dtype=np.float32
		)
		self.action_space = action_space
		self.obs_dim = env.observation_space.shape[0]
		observation_space = spaces.Box(
			low=-np.ones(self.obs_dim),
			high=np.ones(self.obs_dim),
			dtype=np.float32
		)
		self.observation_space = observation_space
		self.env = env
		self.device = cfg.model.device
		self.load_diffusion_policy()

	def load_diffusion_policy(self):
		self.agent = hydra.utils.instantiate(self.cfg.model)
		self.agent = self.agent.eval()

	def get_diffusion_policy(self):
		return self.agent, self.action_horizon, self.action_dim
	
	def step_async(self, actions):
		if self.critic_type == 'dsrl_sac':
			actions = torch.tensor(actions, device=self.device, dtype=torch.float32)
			actions = actions.view(-1, self.action_horizon, self.action_dim)

			with torch.no_grad():
				cond = {
					"state": self.obs,
					"noise_action": actions,
				}
				samples = self.agent(cond=cond, deterministic=True)

				diffused_actions = (
					samples.trajectories.cpu().numpy()
				)  # n_env x horizon x act
			self.venv.step_async(diffused_actions)
		else:
			if self.critic_type == 'dsrl_na':
				actions = actions.reshape(-1, self.action_horizon, self.action_dim)
			self.venv.step_async(actions)

	def step_wait(self):
		obs, rewards, dones, infos = self.venv.step_wait()
		self.obs = torch.tensor(obs, device=self.device, dtype=torch.float32)
		obs_out = self.obs
		return obs_out.detach().cpu().numpy(), rewards, dones, infos

	def step_rand(self):
		action = torch.randn(self.num_env, self.action_horizon, self.action_dim).to(device=self.device)
		action_out = action.detach().cpu().numpy()
		if self.critic_type != 'dsrl_na':
			action[action < -self.action_mag] = -self.action_mag
			action[action > self.action_mag] = self.action_mag
		with torch.no_grad():
			cond = {
				"state": self.obs,
				"noise_action": action,
			}
			samples = self.agent(cond=cond, deterministic=True)
			action_diffusion = (
				samples.trajectories.cpu().numpy()
			)  # n_env x horizon x act

		self.venv.step_async(action_diffusion)
		obs, reward, done, info = self.venv.step_wait()
		self.obs = torch.tensor(obs, device=self.device, dtype=torch.float32)
		obs_out = self.obs
		if self.critic_type == 'dsrl_na':
			action_out = action_diffusion
		return obs_out.detach().cpu().numpy(), reward, done, info, action_out

	def reset(self):
		obs, info = self.venv.reset()
		self.obs = torch.tensor(obs, device=self.device, dtype=torch.float32)
		obs_out = self.obs
		return obs_out.detach().cpu().numpy(), info

class ImageObservationWrapper(VecEnvWrapper):
	def __init__(self, venv):
		super().__init__(venv)
		self.num_envs = venv.num_envs
		state_space = venv.observation_space['state']
		self.observation_space = state_space
		self.action_space = venv.action_space

	def reset(self):
		obs = self.venv.reset()
		state = obs['state']
		image = obs['image'] if 'image' in obs else obs.get('rgb', None)
		#import imageio
		#imageio.imsave("im.png", image[0])
		info = [ {'image': image[i]} for i in range(self.num_envs) ]
		return state, info

	def step_async(self, actions):
		self.venv.step_async(actions)

	def step_wait(self):
		obs, reward, done, info = self.venv.step_wait()
		state = obs['state']
		image = obs['image'] if 'image' in obs else obs.get('rgb', None)
		if image is not None:
			for i in range(self.num_envs):
				if isinstance(info[i], dict):
					info[i]['image'] = image[i]
				else:
					info[i] = {'image': image[i]}
		return state, reward, done, info

