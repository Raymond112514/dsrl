import os
import pickle
import yaml
import hydra
import torch
import gymnasium
from gymnasium import spaces
import numpy as np
import cv2

import robomimic.utils.obs_utils as ObsUtils
import robomimic.utils.tensor_utils as TensorUtils
from stable_baselines3.common.vec_env import VecEnvWrapper
from torchvision import transforms
from libero.lifelong.utils import *

def raw_obs_to_tensor_obs(obs, cfg):
	data = {"obs": {}}
	all_obs_keys = []
	for modality_name, modality_list in cfg.data.obs.modality.items():
		for obs_name in modality_list:
			data["obs"][obs_name] = []
		all_obs_keys += modality_list
	for obs_name in all_obs_keys:
		data["obs"][obs_name] = ObsUtils.process_obs(
				torch.from_numpy(obs[cfg.data.obs_key_mapping[obs_name]]),
				obs_key=obs_name,
			).float()
	data = TensorUtils.map_tensor(data, lambda x: safe_device(x, device='cuda:0'))
	return data

class LiberoGymEnvWrapper(gymnasium.Env):
	"""
	A wrapper for the Libero gym environment that flattens the observation dictionary into a single numpy array.
	"""

	OBS_KEYS = ['agentview_image', 'robot0_eye_in_hand_image', 'robot0_gripper_qpos', 'robot0_joint_pos']

	def __init__(self, env, action_mag=3, max_steps=300):
		super(LiberoGymEnvWrapper, self).__init__() 
		self.env = env
		# The observation space includes both image views (agentview and robot0_eye_in_hand) with size 128X128X3 and the gripper state (robot0_gripper_qpos) and joint positions (robot0_joint_pos)
		obs_dim = 9 + 2*3*128*128
		action_dim = 7
		observation_space = spaces.Box(
			low=-np.inf*np.ones(obs_dim),
			high=np.inf*np.ones(obs_dim),
			dtype=np.float32
		)
		action_space = spaces.Box(
			low=-action_mag*np.ones(action_dim),
			high=action_mag*np.ones(action_dim),
			dtype=np.float32
		)
		self.observation_space = observation_space
		self.action_space = action_space
		self.max_steps = max_steps
		self.count = 0

	# Flattens the observation dictionary into a single numpy array
	def _flatten_obs(self, obs):
		return np.concatenate([obs[k].flatten() for k in self.OBS_KEYS])

	def reset(self, seed=0):
		obs = self.env.reset()
		self.count = 0
		return self._flatten_obs(obs), {}

	def step(self, action):
		# The step function accepts either a single action or an action chunk
		if len(action.shape) > 1:
			obs, reward, done, info = None, 0, False, {}
			for i in range(action.shape[0]):
				obs_i, reward_i, done_i, info_i = self.env.step(action[i])
				self.count += 1
				if reward_i > 0 or done_i:
					obs, reward, done, info = obs_i, reward_i, done_i, info_i
			if obs is None:
				obs, reward, done, info = obs_i, reward_i, done_i, info_i
		else:
			obs, reward, done, info = self.env.step(action)
			self.count += 1
		if self.count >= self.max_steps:
			done = True
		return self._flatten_obs(obs), reward, done, False, info
	
	def render(self):
		return
	
	def close(self):
		return

class DiffusionPolicyEnvWrapper(VecEnvWrapper):
	"""
	A vectorized libero gym environment wrapper that wraps around the diffusion policy.
	Actions are in the noise action space and are denoised through the diffusion policy to produce actual actions.
	"""

	def __init__(self, 
			  env, 
			  cfg=None, 
			  num_env=1, 
			  action_mag=3, 
			  action_horizon=4, 
			  task=-1,
			  diffusion_policy_path=None,
			  task_embeddings_path=None,
			  use_proprio=False,
	):
		super().__init__(env)
		if diffusion_policy_path is None:
			raise ValueError("diffusion_policy_path must be provided.")
		if task_embeddings_path is None:
			raise ValueError("task_embeddings_path must be provided.")

		# Config
		self.env = env
		self.cfg = cfg
		self.device = 0
		self.task = task
		self.num_env = num_env
		self.action_horizon = action_horizon
		self.use_proprio = use_proprio
		self.diffusion_policy_path = diffusion_policy_path
		self.task_embeddings_path = task_embeddings_path

		# The observation space is the image features from the diffusion policy and the proprioceptive state (if used)
		obs_dim = 512*2 + (9 if use_proprio else 0)
		self.observation_space = spaces.Box(low=-np.inf, high=np.inf, shape=(obs_dim,), dtype=np.float32)
		self.action_space = spaces.Box(
			low=-action_mag*np.ones(7*self.action_horizon),
			high=action_mag*np.ones(7*self.action_horizon),
			dtype=np.float32
		)

		# Image processing
		self.img_keys = ['cam0', 'cam1']
		self.transform = transforms.Compose([
			transforms.Resize((128, 128), antialias=False),
			transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
		])

		# Load diffusion policy and task embedding
		self.load_diffusion_policy()

	def _imfeat_to_numpy(self, imfeat):
		return imfeat.detach().cpu().numpy().astype(np.float32)

	def reset(self):
		obs = self.env.reset()
		imfeat, self.im_tokens = self.process_obs(obs)
		return self._imfeat_to_numpy(imfeat)

	def step_async(self, actions):
		actions = torch.tensor(actions, device=self.device, dtype=torch.float32)
		if actions.dim() == 1:
			actions = actions.unsqueeze(0)
		actions = actions.view(-1, self.action_horizon, 7)
		diffused_actions = self.agent.diffuse_noise(
			actions, None, self.proprio, imfeat=self.im_tokens, task=self.task_embed,
		).detach().cpu().numpy()
		if self.action_horizon == 1:
			diffused_actions = diffused_actions[:, 0]
		self.venv.step_async(diffused_actions)

	def step_wait(self):
		obs, rewards, dones, infos = self.venv.step_wait()
		imfeat, self.im_tokens = self.process_obs(obs)
		rewards = rewards - np.ones_like(rewards)
		for i in range(len(infos)):
			if 'terminal_observation' in infos[i].keys():
				# Dont update the proprio state here, this prevents overwriting self.proprio with the terminal state,
				# which would corrupt the proprio already set for the new episode after auto-reset.
				term_obs, _ = self.process_obs(infos[i]['terminal_observation'][None], update_state=False)
				infos[i]['terminal_observation'] = term_obs.flatten().detach().cpu().numpy()
		return self._imfeat_to_numpy(imfeat), rewards, dones, infos

	def step_rand(self):
		action = torch.randn(self.num_env, self.action_horizon, 7).to(device=self.device)
		action_out = action.detach().cpu().numpy()
		action_diffusion = self.agent.diffuse_noise(action, self.imgs, self.proprio, imfeat=self.im_tokens, task=self.task_embed).detach().cpu().numpy()
		if self.action_horizon == 1:
			action_diffusion = action_diffusion[:, 0]
		self.venv.step_async(action_diffusion)
		obs, reward, done, info = self.venv.step_wait()
		imfeat, self.im_tokens = self.process_obs(obs)
		return self._imfeat_to_numpy(imfeat), reward - 1, done, info, action_out
	
	# Unflattens the observation and returns the image features and the proprio state
	def process_obs(self, obs, update_state=True):
		new_obs = {}
		new_obs['agentview_image'] = obs[:,:128*128*3].reshape(-1, 128, 128, 3).astype('uint8')
		new_obs['robot0_eye_in_hand_image'] = obs[:,128*128*3:2*128*128*3].reshape(-1, 128, 128, 3).astype('uint8')
		new_obs['robot0_gripper_qpos'] = obs[:,2*128*128*3:2*128*128*3+2]
		new_obs['robot0_joint_pos'] = obs[:,2*128*128*3+2:]
		data = raw_obs_to_tensor_obs(new_obs, self.cfg)
		new_obs = {'cam0': data['obs']['agentview_rgb'] * 255, 'cam1': data['obs']['eye_in_hand_rgb'] * 255}
		imgs = self._proc_images(new_obs)
		self.imgs = imgs
		if update_state:
			self.proprio = torch.cat((data['obs']['gripper_states'], data['obs']['joint_states']), dim=1).to(device=self.device)
		im_tokens = self.agent.get_imfeat(imgs)
		imfeat = im_tokens.view(im_tokens.size(0), -1)
		if self.use_proprio:
			imfeat = torch.cat((imfeat, self.proprio), dim=1)
		return imfeat, im_tokens

	def _proc_images(self, img_dict, size=(128, 128)):
		torch_imgs = dict()
		for i, k in enumerate(self.img_keys):
			torch_imgs[f"cam{i}"] = None
			for j in range(len(img_dict[k])):
				bgr_img = torch.permute(img_dict[k][j], [1, 2, 0]).detach().cpu().numpy()
				bgr_img = cv2.resize(bgr_img, size, interpolation=cv2.INTER_AREA)
				rgb_img = bgr_img[:, :, ::-1].copy()
				rgb_img = torch.from_numpy(rgb_img).float().permute((2, 0, 1)) / 255
				rgb_img = self.transform(rgb_img)[None].to(device=self.device)
				if torch_imgs[f"cam{i}"] is None:
					torch_imgs[f"cam{i}"] = rgb_img[None]
				else:
					torch_imgs[f"cam{i}"] = torch.cat((torch_imgs[f"cam{i}"], rgb_img[None]), 0)                 
		return torch_imgs

	# Loads the diffusion policy from the path, the path should contain the agent_config.yaml and model.ckpt files
	def load_diffusion_policy(self):
		with open(self.diffusion_policy_path + "/agent_config.yaml", "r") as f:
			config_yaml = f.read()
			agent_config = yaml.safe_load(config_yaml)
		agent = hydra.utils.instantiate(agent_config)
		agent = agent.to(device=self.device)
		save_dict = torch.load(self.diffusion_policy_path + '/model.ckpt', map_location=f'cuda:{self.device}')
		agent.load_state_dict(save_dict["model"], strict=False)
		self.agent = agent.eval()
		with open(self.task_embeddings_path, 'rb') as f:
			all_embeddings = pickle.load(f)
		task_embed = all_embeddings[self.task.language.encode('utf-8')]
		self.task_embed = torch.tensor(task_embed, dtype=torch.float32, device=self.device)[None].repeat(self.num_env, 1)