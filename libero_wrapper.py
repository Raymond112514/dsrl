import os
import yaml
import hydra
import torch
import matplotlib.pyplot as plt
import argparse
import pdb

import gymnasium
from gymnasium import spaces
import numpy as np
import cv2

import robomimic.utils.obs_utils as ObsUtils
import robomimic.utils.tensor_utils as TensorUtils
from stable_baselines3.common.vec_env import VecEnvWrapper
from torchvision import transforms
from libero.lifelong.utils import *
from libero_utils import task_to_scene_task




def raw_obs_to_tensor_obs(obs, cfg):
	"""
	Prepare the tensor observations as input for the algorithm.
	"""

	data = {
		"obs": {},
		# "task_emb": task_emb.repeat(env_num, 1),
	}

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

	# for key in data["obs"]:
		# data["obs"][key] = torch.stack(data["obs"][key])

	data = TensorUtils.map_tensor(data, lambda x: safe_device(x, device='cuda:0'))
	return data


class LiberoGymEnvWrapper(gymnasium.Env):
	def __init__(self, env, init_states=None, action_mag=3):
		super(LiberoGymEnvWrapper, self).__init__() 
		self.env = env
		action_space = spaces.Box(
			low=-action_mag*np.ones(7),
			high=action_mag*np.ones(7),
			dtype=np.float32
		)
		self.action_space = action_space
		obs_dim = 9 + 2*3*128*128 #512*2
		observation_space = spaces.Box(
			low=-np.inf*np.ones(obs_dim),
			high=np.inf*np.ones(obs_dim),
			dtype=np.float32
		)
		self.observation_space = observation_space
		self.num_envs = 1
		self.count = 0
		self.init_states = init_states
		self.max_steps = 300
		self.render_mode = None
	def reset(self, seed=0):
		obs = self.env.reset()
		if self.init_states is not None:
			init_state_idx = np.random.randint(0, self.init_states.shape[0])
			obs = self.env.set_init_state(self.init_states[init_state_idx])
		obs_out = None
		keys = ['agentview_image', 'robot0_eye_in_hand_image', 'robot0_gripper_qpos', 'robot0_joint_pos']
		for k in keys:
			if obs_out is None:
				obs_out = obs[k].flatten()
			else:
				obs_out = np.concatenate((obs_out, obs[k].flatten()), axis=0)
		self.count = 0
		return obs_out, {}
	
	def step(self, action):
		if len(action.shape) > 1:
			obs = None
			reward = 0
			done = False
			info = {}
			for i in range(action.shape[0]):
				obs_i, reward_i, done_i, info_i = self.env.step(action[i])
				self.count += 1
				if reward_i > 0 or done_i:
					obs = obs_i
					reward = reward_i
					done = done_i
					info = info_i
			if obs is None:
				obs = obs_i
				reward = reward_i
				done = done_i
				info = info_i
		else:
			obs, reward, done, info = self.env.step(action)
			self.count += 1
		if self.count >= self.max_steps:
			done = True
		obs_out = None
		keys = ['agentview_image', 'robot0_eye_in_hand_image', 'robot0_gripper_qpos', 'robot0_joint_pos']
		for k in keys:
			if obs_out is None:
				obs_out = obs[k].flatten()
			else:
				obs_out = np.concatenate((obs_out, obs[k].flatten()), axis=0)
		return obs_out, reward, done, False, info
		# return np.zeros(1024).astype(np.float32), 0, False, False, {}
	
	def render(self):
		return
	
	def close(self):
		return

class DiffusionPolicyEnvWrapper(VecEnvWrapper):
	def __init__(self, 
			  env, 
			  cfg=None, 
			  num_env=1, 
			  noise_state=False, 
			  standard_actions=False, 
			  action_mag=3, 
			  action_mode='standard', 
			  action_horizon=10, 
			  task=-1,
			  agent_path=""
	):
		super().__init__(env)
		self.agent_path = agent_path
		self.policy_ac_chunk = action_horizon
		self.num_env = num_env
		self.action_mode = action_mode
		if self.action_mode == 'standard':
			if action_horizon < 0:
				self.action_horizon = self.policy_ac_chunk
			else:
				self.action_horizon = action_horizon
			action_len = self.action_horizon
		elif self.action_mode == 'repeat':
			if action_horizon < 0:
				self.action_horizon = 1
				action_len = 1
			else:
				self.action_horizon = action_horizon
				action_len = action_horizon + 1
		elif self.action_mode == 'interpolate':
			if action_horizon < 0:
				self.action_horizon = self.policy_ac_chunk
				action_len = 1
			else:
				self.action_horizon = action_horizon
				action_len = action_horizon 
		elif self.action_mode == 'repeat_constant':
			self.action_horizon = 1
			action_len = 1
		if standard_actions:
			action_mag = 1
		action_len = action_horizon
		action_space = spaces.Box(
			low=-action_mag*np.ones(7*action_len),
			high=action_mag*np.ones(7*action_len),
			dtype=np.float32
		)
		self.action_space = action_space

		obs_dim = 512*2
		if noise_state:
			obs_dim += 7*self.action_horizon
		observation_space = spaces.Box(
			low=-np.inf*np.ones(obs_dim),
			high=np.inf*np.ones(obs_dim),
			dtype=np.float32
		)
		self.observation_space = observation_space
		self.env = env
		self.device = 0
		self.task = task
		self.load_diffusion_policy()
		self.obs = None
		self.num_env = num_env
		self.noise_state = noise_state
		self.standard_actions = standard_actions
		self.cfg = cfg
		self.img_keys = ['cam0', 'cam1']
		self.transform = transforms.Compose(
			[
				transforms.Resize((128, 128), antialias=False),
				transforms.Normalize(
					mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]
				),
			]
		)
		self.count = 0
		self.frames = []
		self.render_mode = None
		self.q_guidance = None
		self.guidance_weight = 0.0
		self.num_env = num_env

	def load_diffusion_policy(self):
		path = self.agent_path
		with open(path + "/agent_config.yaml", "r") as f:
			config_yaml = f.read()
			agent_config = yaml.safe_load(config_yaml)
		with open(path + "/exp_config.yaml", "r") as f:
			config_yaml = f.read()
			obs_config = yaml.safe_load(config_yaml)
		if type(agent_config['scene_task']) is bool:
			if agent_config['scene_task']:
				agent_config['scene_task'] = 0
			else:
				agent_config['scene_task'] = 1
		agent = hydra.utils.instantiate(agent_config)
		agent = agent.to(device=self.device)
		save_dict = torch.load(path + '/model.ckpt', map_location=f'cuda:{self.device}')
		agent.load_state_dict(save_dict["model"], strict=False)
		self.agent = agent.eval()
		with open('/global/home/users/r112358/dsrl/libero_commands_bert_embeddings.pkl', 'rb') as f:
			import pickle
			all_embeddings = pickle.load(f)
		print(all_embeddings)
		task = all_embeddings[self.task.language.encode('utf-8')]
		self.task_embed = torch.tensor(task).to(dtype=torch.float32, device=self.device)
		self.task_embed = self.task_embed[None]
		self.task_embed = self.task_embed.repeat(self.num_env, 1)

	def add_diffusion_guidance(self, q_guidance, w):
		self.q_guidance = q_guidance
		self.guidance_weight = w

	def step_async(self, actions):
		if not self.standard_actions:
			actions = torch.tensor(actions, device=self.device, dtype=torch.float32)
			if self.action_mode == 'standard':
				if self.action_horizon > 1:
					actions = actions.view(-1, self.action_horizon, 7)
					if self.action_horizon < self.policy_ac_chunk:
						uncontrolled_actions = torch.randn(actions.shape[0], self.policy_ac_chunk - self.action_horizon, 7).to(device=self.device)
						actions = torch.cat((actions, uncontrolled_actions), dim=1)
				else:
					if len(actions.shape) == 1:
						actions = actions.unsqueeze(0)
					actions = actions[:,None] 
			elif 'repeat' in self.action_mode:
				if self.action_horizon > 1:
					actions = actions.view(-1, self.action_horizon+1, 7)
					actions_repeat = actions[:, -1]
					actions_repeat = actions_repeat[:, None].repeat((1, self.policy_ac_chunk - self.action_horizon - 1, 1))
					actions = torch.cat((actions, actions_repeat), dim=1)
				else:
					actions = actions[:,None].repeat((1, self.policy_ac_chunk, 1))
			elif self.action_mode == 'interpolate':
				actions = actions.view(-1, self.action_horizon, 7)
				if self.action_horizon > 1:
					actions = self._interpolate(actions, self.policy_ac_chunk)
				else:
					actions = actions[:,None].repeat((1, self.policy_ac_chunk, 1))
				
			# Apply the diffusion model to modify actions
			if not self.standard_actions:
				diffused_actions = self.agent.diffuse_noise(
					actions,
					None, 
					self.proprio,
					imfeat=self.im_tokens,
					task=self.task_embed,
				).detach().cpu().numpy()
				if self.action_mode == 'standard':
					if self.action_horizon == 1:
						diffused_actions = diffused_actions[:,0]
				elif self.action_mode == 'repeat':
					if self.action_horizon > 1:
						diffused_actions = diffused_actions[:, :self.action_horizon]
					else:
						diffused_actions = diffused_actions[:,:1]
			else:
				diffused_actions = actions
			self.venv.step_async(diffused_actions)
		else:
			self.venv.step_async(actions)

	def step_wait(self):
		# Get results from the underlying VecEnv
		obs, rewards, dones, infos = self.venv.step_wait()
		obs, im_tokens = self.process_obs(obs)
		rewards = rewards - np.ones_like(rewards)
		
		# Update the stored observations
		self.obs = torch.tensor(obs, device=self.device, dtype=torch.float32)
		self.im_tokens = im_tokens
		self.noise = torch.randn(self.obs.shape[0], 7*self.action_horizon, device=self.device, dtype=torch.float32)
		if self.noise_state:
			obs_out = torch.cat((self.obs, self.noise), dim=1)
		else:
			obs_out = self.obs

		for i in range(len(infos)):
			if 'terminal_observation' in infos[i].keys():
				term_obs, _ = self.process_obs(infos[i]['terminal_observation'][None])
				infos[i]['terminal_observation'] = term_obs.flatten().detach().cpu().numpy()
				if self.noise_state:
					new_noise = np.random.randn(7*self.action_horizon)
					infos[i]['terminal_observation'] = np.concatenate((infos[i]['terminal_observation'], new_noise), axis=0)
		self.count += 1
		return obs_out.detach().cpu().numpy(), rewards, dones, infos

## Noise action: action
## imgs: self.imgs
## obs: self.proprio
## imfeat: self.im_tokens
## task: self.task_embed

	def step_rand(self, q_func=None, n_actions=8):
		n = self.num_env * n_actions if q_func is not None else self.num_env
		noise = torch.randn(n, self.policy_ac_chunk, 7).to(device=self.device)
		initial_noise = noise.clone()

		im_tokens_in = torch.repeat_interleave(self.im_tokens, n_actions, dim=0) if q_func is not None else self.im_tokens
		proprio_in   = torch.repeat_interleave(self.proprio,   n_actions, dim=0) if q_func is not None else self.proprio
		task_in      = torch.repeat_interleave(self.task_embed, n_actions, dim=0) if q_func is not None else self.task_embed

		denoised = self.agent.diffuse_noise(noise, None, proprio_in, imfeat=im_tokens_in, task=task_in).detach()

		if q_func is not None:
			scores = q_func.rewards(
				im_tokens_in.reshape(n, -1),
				initial_noise.reshape(n, -1),
			).reshape(self.num_env, n_actions)
			best_idx = torch.argmax(scores, dim=1)
			idx = torch.arange(self.num_env)
			denoised      = denoised.reshape(self.num_env, n_actions, self.policy_ac_chunk, 7)[idx, best_idx]
			initial_noise = initial_noise.reshape(self.num_env, n_actions, self.policy_ac_chunk, 7)[idx, best_idx]

		action_diffusion = denoised.cpu().numpy()
		action_out       = initial_noise.cpu().numpy()   # noise-space: used for label buffer

		if self.action_mode == 'standard':
			if self.action_horizon == 1:
				action_diffusion = action_diffusion[:, 0]
				action_out       = action_out[:, 0:1]
		elif self.action_mode == 'repeat':
			action_diffusion = action_diffusion[:, :max(1, self.action_horizon)]
			action_out       = action_out[:, :max(1, self.action_horizon)]

		self.venv.step_async(action_diffusion)
		obs, reward, done, info = self.venv.step_wait()
		obs, im_tokens, imgs, proprio = self.process_obs(obs)
		self.im_tokens = im_tokens
		reward = reward - 1
		self.obs = torch.tensor(obs, device=self.device, dtype=torch.float32)
		obs_out = self.obs
		self.count += 1
		for i in range(len(info)):
			info[i]['im_tokens'] = im_tokens[i]
			info[i]['imgs'] = {'cam0': imgs['cam0'][i][None, ...], 'cam1': imgs['cam1'][i][None, ...]}
			info[i]['proprio'] = proprio[i]
		return obs_out.detach().cpu().numpy(), reward, done, info, action_out
            
	def step_rand_bon_sampling(self, classifier, num_actions_per_step=128):
		K = num_actions_per_step
		n = K * self.num_env

		# Sample K noise candidates per environment: (K, num_env, policy_ac_chunk, 7)
		candidate_noise = torch.randn(K, self.num_env, self.policy_ac_chunk, 7, device=self.device)

		# Score each candidate using self.obs (1024-dim latent) as observation
		obs_rep   = self.obs.unsqueeze(0).expand(K, -1, -1)   
		obs_flat  = obs_rep.reshape(n, -1)                   
		acts_flat = candidate_noise.reshape(n, -1)       

		classifier.eval()
		with torch.no_grad():
			scores = classifier.rewards(obs_flat, acts_flat)  

		# Pick best noise action per environment
		scores    = scores.reshape(K, self.num_env)
		best_idx  = scores.argmax(dim=0)                   
		best_noise = candidate_noise[best_idx, torch.arange(self.num_env, device=self.device)]

		# Diffuse only the winning noise action per environment
		denoised = self.agent.diffuse_noise(
			best_noise, None, self.proprio, imfeat=self.im_tokens, task=self.task_embed
		).detach()

		action_out       = best_noise.cpu().numpy()
		action_diffusion = denoised.cpu().numpy()

		if self.action_mode == 'standard':
			if self.action_horizon == 1:
				action_diffusion = action_diffusion[:, 0]
				action_out       = action_out[:, 0:1]
		elif self.action_mode == 'repeat':
			action_diffusion = action_diffusion[:, :max(1, self.action_horizon)]
			action_out       = action_out[:, :max(1, self.action_horizon)]

		self.venv.step_async(action_diffusion)
		obs, reward, done, info = self.venv.step_wait()
		obs, im_tokens, imgs, proprio = self.process_obs(obs)
		self.im_tokens = im_tokens
		reward = reward - 1
		self.obs = torch.tensor(obs, device=self.device, dtype=torch.float32)
		self.count += 1
		for i in range(len(info)):
			info[i]['im_tokens'] = im_tokens[i]
			info[i]['imgs'] = {'cam0': imgs['cam0'][i][None, ...], 'cam1': imgs['cam1'][i][None, ...]}
			info[i]['proprio'] = proprio[i]
		return self.obs.detach().cpu().numpy(), reward, done, info, action_out

	def sample_actions(self, imgs, proprio, im_tokens, q_func=None):
		if q_func is not None:
			action_diffusion, _ = self.agent.get_actions_with_filter(imgs=imgs, obs=proprio, imfeat=im_tokens, task=self.task_embed, q_func=q_func, n_samples_per_action=8)
			action_diffusion = action_diffusion.detach().cpu().numpy()
		else:
			action_diffusion = self.agent.get_actions(imgs=imgs, obs=proprio, imfeat=im_tokens, task=self.task_embed).detach().cpu().numpy()
		return action_diffusion

	def reset(self):
		obs = self.env.reset()
		self.frames = []
		obs, im_tokens, imgs, proprio = self.process_obs(obs)
		self.obs = torch.tensor(obs, device=self.device, dtype=torch.float32)
		self.im_tokens = im_tokens
		self.noise = torch.randn(self.obs.shape[0], 7*self.action_horizon, device=self.device, dtype=torch.float32)
		info = [{} for i in range(len(obs))]
		for i in range(len(info)):
			info[i]['im_tokens'] = im_tokens[i]
			info[i]['imgs'] = {'cam0': imgs['cam0'][i][None, ...], 'cam1': imgs['cam1'][i][None, ...]}
			info[i]['proprio'] = proprio[i]
		if self.noise_state:
			obs_out = torch.cat((self.obs, self.noise), dim=1)
		else:
			obs_out = self.obs
		self.count = 0
		return obs_out.detach().cpu().numpy(), info
	
	def process_obs(self, obs):
		new_obs = {}
		new_obs['agentview_image'] = obs[:,:128*128*3].reshape(-1, 128, 128, 3).astype('uint8')
		new_obs['robot0_eye_in_hand_image'] = obs[:,128*128*3:2*128*128*3].reshape(-1, 128, 128, 3).astype('uint8')
		new_obs['robot0_gripper_qpos'] = obs[:,2*128*128*3:2*128*128*3+2]
		new_obs['robot0_joint_pos'] = obs[:,2*128*128*3+2:]
		data = raw_obs_to_tensor_obs(new_obs, self.cfg)
		new_obs = {'cam0': data['obs']['agentview_rgb'] * 255, 'cam1': data['obs']['eye_in_hand_rgb'] * 255}
		cam0, cam1 = new_obs['cam0'][0].permute(1, 2, 0).detach().cpu().numpy(), new_obs['cam1'][0].permute(1, 2, 0).detach().cpu().numpy()
		cam0 = np.flip(cam0, axis=0)
		frame = np.concatenate((cam0, cam1), axis=1)
		self.frames.append(frame)
		imgs = self._proc_images(new_obs)
		self.imgs = imgs
		proprio = torch.cat((data['obs']['gripper_states'], data['obs']['joint_states']), dim=1).to(device=self.device)
		self.proprio = proprio
		im_tokens = self.agent.get_imfeat(imgs)
		imfeat = im_tokens.view(im_tokens.size(0), -1)
		return imfeat, im_tokens, imgs, proprio

	def _proc_images(self, img_dict, size=(128, 128)):
		torch_imgs = dict()
		for i, k in enumerate(self.img_keys):
			# bgr_img = img_dict[k][:, :, :3]
			torch_imgs[f"cam{i}"] = None
			for j in range(len(img_dict[k])):
				bgr_img = torch.permute(img_dict[k][j], [1, 2, 0]).detach().cpu().numpy()
				bgr_img = cv2.resize(bgr_img, size, interpolation=cv2.INTER_AREA)
				rgb_img = bgr_img[:, :, ::-1].copy()
				rgb_img = torch.from_numpy(rgb_img).float().permute((2, 0, 1)) / 255
				rgb_img = self.transform(rgb_img)[None].to(device=self.device) #cuda()
				rgb_img = rgb_img.to(device=self.device)
				if torch_imgs[f"cam{i}"] is None:
					torch_imgs[f"cam{i}"] = rgb_img[None]
				else:
					torch_imgs[f"cam{i}"] = torch.cat((torch_imgs[f"cam{i}"], rgb_img[None]), 0)                 
		return torch_imgs
	
	def _interpolate(self, input_tensor, T):
		"""
		Interpolate a tensor of shape (m, n, d) to shape (m, T, d).
		
		The original elements are evenly spaced in the output tensor,
		with linear interpolation for values between them.
		
		Args:
			input_tensor: torch.Tensor of shape (m, n, d)
			T: Target length (must be >= n)
			
		Returns:
			torch.Tensor of shape (m, T, d)
		"""
		m, n, d = input_tensor.shape
		
		if T < n:
			raise ValueError(f"Target length T ({T}) must be >= input length n ({n})")
		
		if T == n:
			return input_tensor
		
		# Create output tensor
		device = input_tensor.device
		dtype = input_tensor.dtype
		output_tensor = torch.zeros((m, T, d), dtype=dtype, device=device)
		
		# Calculate indices where original elements will be placed
		indices = torch.linspace(0, T-1, n).round().long().to(device)
		
		# Place original elements in the output tensor
		for i in range(n):
			output_tensor[:, indices[i], :] = input_tensor[:, i, :]
		# Perform linear interpolation between placed elements
		for i in range(n-1):
			start_idx = indices[i]
			end_idx = indices[i+1]
			
			if end_idx - start_idx <= 1:
				continue
			
			# Get positions to interpolate
			positions = torch.arange(start_idx+1, end_idx, device=device)
			
			# Calculate interpolation weights
			weights = (positions - start_idx).float() / (end_idx - start_idx)
			weights = weights.view(1, -1, 1)  # Shape for broadcasting
			
			# Get values at the endpoints
			start_vals = input_tensor[:, i, :].unsqueeze(1)
			end_vals = input_tensor[:, i+1, :].unsqueeze(1)
			
			# Linear interpolation
			output_tensor[:, start_idx+1:end_idx, :] = (1 - weights) * start_vals + weights * end_vals
		return output_tensor
