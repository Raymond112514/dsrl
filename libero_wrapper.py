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
		# super().__init__()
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
		# self.observation_space = env.observation_space
		# self.action_space = env.action_space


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
			#   action_play_horizon=-1, 
			  action_mode='standard', 
			  action_horizon=-1, 
			  task=-1
	):
		super().__init__(env)
		# self.agent_path = '../diffusion-policy-libero/bc_finetune/FINAL_bc_ac1_resnet18_onlyimcond_iter150k_seed20347'
		# self.agent_path = '../diffusion-policy-libero/bc_finetune/FINAL_bc_ac4_resnet18_onlyimcond_iter150k_seed20355'
		self.agent_path = '/global/home/users/r112358/dsrl/checkpoints/FINAL_bc_ac10_resnet18_onlyimcond_iter150k_seed20346' #'../diffusion-policy-libero/bc_finetune/FINAL_bc_ac20_resnet18_onlyimcond_iter150k_seed20355'
		self.policy_ac_chunk = 10
		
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


	def load_diffusion_policy(self):
		path = self.agent_path + "/" + os.listdir(self.agent_path)[0]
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
		task_embed = torch.zeros(100)
		task_embed[self.task] = 1
		self.task_embed = task_to_scene_task(task_embed).to(device=self.device)
		self.task_embed = self.task_embed[None]


	def step_async(self, actions):
		if not self.standard_actions:
			# Convert to tensor and apply preprocessing
			actions = torch.tensor(actions, device=self.device, dtype=torch.float32)
			# actions = torch.randn_like(actions)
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
					# if self.action_play_horizon < self.action_horizon:
						# diffused_actions = diffused_actions[:, :self.action_play_horizon]
				elif self.action_mode == 'repeat':
					if self.action_horizon > 1:
						diffused_actions = diffused_actions[:, :self.action_horizon]
					else:
						diffused_actions = diffused_actions[:,:1]
			else:
				diffused_actions = actions
			# Pass the diffused actions to the underlying VecEnv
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


	def step_rand(self):
		if self.action_mode == 'standard':
			action = torch.randn(self.num_env, self.policy_ac_chunk, 7).to(device=self.device)
			action_out = action.detach().cpu().numpy()
			if self.action_horizon < self.policy_ac_chunk:
				action_out = action_out[:, :self.action_horizon]
		elif 'repeat' in self.action_mode:
			if self.action_horizon > 1:
				action_repeat = torch.randn(self.num_env, 1, 7).to(device=self.device)
				action_repeat = action_repeat.repeat((1, self.policy_ac_chunk - self.action_horizon, 1))
				action = torch.randn(self.num_env, self.action_horizon, 7).to(device=self.device)
				action = torch.cat((action, action_repeat), dim=1)
			else:
				action = torch.randn(self.num_env, 1, 7).to(device=self.device)
				action = action.repeat((1, self.policy_ac_chunk, 1))
			action_out = action.detach().cpu().numpy()
			if self.action_horizon > 1:
				action_out = action_out[:, :self.action_horizon+1]
			else:
				action_out = action_out[:,:1]
		elif self.action_mode == 'interpolate':
			action = torch.randn(self.num_env, self.action_horizon, 7).to(device=self.device)
			action_out = action.detach().cpu().numpy()
			if self.action_horizon > 1:
				action = self._interpolate(action, self.policy_ac_chunk)
			else:
				action = action[:,None].repeat((1, self.policy_ac_chunk, 1))
		action_diffusion = self.agent.diffuse_noise(action, self.imgs, self.proprio, imfeat=self.im_tokens, task=self.task_embed).detach().cpu().numpy()
		# input_diff = []
		# output_diff = []
		# normalized_output_diff = []
		# for _ in range(50):
		# 	delta = 0.1*torch.randn_like(action)
		# 	action_diffusion2 = self.agent.diffuse_noise(action + delta, self.imgs, self.proprio, imfeat=self.im_tokens, task=self.task_embed)
		# 	input_diff.append(torch.linalg.norm(delta, dim=(1,2)))
		# 	output_diff.append(torch.linalg.norm(action_diffusion - action_diffusion2, dim=(1,2)))
		# 	normalized_output_diff.append(output_diff[-1] / torch.linalg.norm(action_diffusion, dim=(1,2)))
		# input_diff = torch.stack(input_diff).flatten()
		# output_diff = torch.stack(output_diff).flatten()
		# normalized_output_diff = torch.stack(normalized_output_diff).flatten()
		# avg_diff = torch.mean(output_diff) / torch.mean(input_diff)
		# # print(avg_diff)
		# avg_diff2 = torch.mean(output_diff / input_diff)
		# max_diff = torch.max(output_diff / input_diff)
		# out = [avg_diff, avg_diff2, max_diff, normalized_output_diff.max(), normalized_output_diff.mean(), normalized_output_diff.min()]
		# out = torch.stack(out).flatten().detach().cpu().numpy()
		# print(out)
		
		'''
		[0.04183814 0.04181812 0.09638136 0.01994405 0.00921217 0.00192098]                                                                                                                                           [38/1865]
[0.0389299  0.03878931 0.09204553 0.02315397 0.00884271 0.00187846]                                                                                                                                                    
[0.0392858  0.03938391 0.08380531 0.0223489  0.0091341  0.00283502]                               
[0.03591268 0.03578266 0.08883777 0.02672834 0.0079467  0.0025673 ]                                                                                                                                                    
[0.03756526 0.03782067 0.1651433  0.03222911 0.00882449 0.00098262]                           
[1.6226058e-01 1.6495644e-01 4.2457094e+00 8.5166287e-01 3.6789469e-02                                                                                                                                                 
 1.6784534e-03]                                                                                            
[5.1511604e-02 4.9727306e-02 3.3814261e+00 8.3340478e-01 1.1991623e-02                                                                                                                                                 
 2.0232932e-03]                                                                                            
[4.9914184e-01 4.9841002e-01 8.1976109e+00 1.6277460e+00 1.1635140e-01                                                                                                                                                 
 2.6896109e-03]                                                                                                                                                                                                        
[0.04415373 0.04387084 0.1443281  0.03769202 0.01036827 0.0020449 ]                                                                                                                                                    
[0.03767008 0.03749457 0.12078956 0.02826116 0.00806353 0.0020064 ]                                                                                                                                                    
[0.04153576 0.04144695 0.15009868 0.04253528 0.0093838  0.00223273]                                                                                                                                                    
[0.0426522  0.04281527 0.13681771 0.03361386 0.00981774 0.00226356]                                                                                                                                                    
[0.03599572 0.03591613 0.11042392 0.02725838 0.00829853 0.00252957]                                                                                                                                                    
[0.03836604 0.03819875 0.10974877 0.0294257  0.00863368 0.00162541]                                                                                                                                                    
[0.03724582 0.03721717 0.09030771 0.02071042 0.00805503 0.00215274]
		'''
		if self.action_mode == 'standard':
			if self.action_horizon == 1:
				action_diffusion = action_diffusion[:,0]
			# if self.action_play_horizon < self.policy_ac_chunk:
				# action_diffusion = action_diffusion[:, :self.action_play_horizon]
		elif self.action_mode == 'repeat':
			if self.action_horizon > 1:
				action_diffusion = action_diffusion[:, :self.action_horizon]
			else:
				action_diffusion = action_diffusion[:,:1]
		self.venv.step_async(action_diffusion)
		obs, reward, done, info = self.venv.step_wait()
		obs, im_tokens = self.process_obs(obs)
		self.im_tokens = im_tokens


		# action_diffusion2 = self.agent.diffuse_noise(action, self.imgs, self.proprio, imfeat=self.im_tokens, task=self.task_embed).detach().cpu().numpy()
		# diff = np.linalg.norm(action_diffusion - action_diffusion2, axis=(1,2))
		# diff = diff / np.linalg.norm(action_diffusion, axis=(1,2))
		# print(diff.max(), diff.mean(), diff.min())


		reward = reward - 1
		self.obs = torch.tensor(obs, device=self.device, dtype=torch.float32)
		if self.noise_state:
			obs_out = torch.cat((self.obs, action.reshape(-1, 7*self.action_horizon)), dim=1)
		else:
			obs_out = self.obs
		if self.standard_actions:
			action_out = action_diffusion
		self.count += 1
		return obs_out.detach().cpu().numpy(), reward, done, info, action_out


	def reset(self):
		obs = self.env.reset()
		obs, im_tokens = self.process_obs(obs)
		self.obs = torch.tensor(obs, device=self.device, dtype=torch.float32)
		self.im_tokens = im_tokens
		self.noise = torch.randn(self.obs.shape[0], 7*self.action_horizon, device=self.device, dtype=torch.float32)
		if self.noise_state:
			obs_out = torch.cat((self.obs, self.noise), dim=1)
		else:
			obs_out = self.obs
		self.count = 0
		return obs_out.detach().cpu().numpy()
	
	def process_obs(self, obs):
		new_obs = {}
		new_obs['agentview_image'] = obs[:,:128*128*3].reshape(-1, 128, 128, 3).astype('uint8')
		new_obs['robot0_eye_in_hand_image'] = obs[:,128*128*3:2*128*128*3].reshape(-1, 128, 128, 3).astype('uint8')
		new_obs['robot0_gripper_qpos'] = obs[:,2*128*128*3:2*128*128*3+2]
		new_obs['robot0_joint_pos'] = obs[:,2*128*128*3+2:]
		data = raw_obs_to_tensor_obs(new_obs, self.cfg)
		new_obs = {'cam0': data['obs']['agentview_rgb'] * 255, 'cam1': data['obs']['eye_in_hand_rgb'] * 255}
		imgs = self._proc_images(new_obs)
		self.imgs = imgs
		self.proprio = torch.cat((data['obs']['gripper_states'], data['obs']['joint_states']), dim=1).to(device=self.device)
		im_tokens = self.agent.get_imfeat(imgs)
		imfeat = im_tokens.view(im_tokens.size(0), -1)
		return imfeat, im_tokens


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

