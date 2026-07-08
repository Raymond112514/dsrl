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

def project_world_points_to_pixels(points_world, env, camera_name='agentview', image_size=(128, 128), K=None, T_world_cam=None):
	points_world = np.asarray(points_world, dtype=np.float32)
	sim = env.sim
	H, W = int(image_size[0]), int(image_size[1])

	# Resolve camera id
	def _camera_id(sim_obj, name):
		try:
			return sim_obj.model.camera_name2id(name)
		except Exception:
			try:
				import mujoco
				return mujoco.mj_name2id(sim_obj.model, mujoco.mjtObj.mjOBJ_CAMERA, name)
			except Exception as e:
				raise RuntimeError(f"Failed to resolve camera id for '{name}': {e}")

	cid = _camera_id(sim, camera_name)

	# Build intrinsics if not provided (MuJoCo camera looks along -Z; fx/fy from fovy)
	if K is None:
		fovy_rad = float(sim.model.cam_fovy[cid]) * np.pi / 180.0
		fy = 0.5 * H / np.tan(0.5 * fovy_rad)
		fx = fy  # square pixels and symmetric fov assumption
		cx = 0.5 * W
		cy = 0.5 * H
		K = np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=np.float32)

	# Build world-to-camera extrinsics if not provided
	if T_world_cam is None:
		cam_pos_world = np.array(sim.data.cam_xpos[cid], dtype=np.float32)
		cam_xmat = np.array(sim.data.cam_xmat[cid], dtype=np.float32).reshape(3, 3)
		R_c2w = cam_xmat
		R_w2c = R_c2w.T
		t_w2c = -R_w2c @ cam_pos_world
		T_world_cam = np.eye(4, dtype=np.float32)
		T_world_cam[:3, :3] = R_w2c
		T_world_cam[:3, 3] = t_w2c

	# Homogeneous transform to camera frame
	N = points_world.shape[0]
	points_h = np.concatenate([points_world, np.ones((N, 1), dtype=np.float32)], axis=1)
	points_cam = (T_world_cam @ points_h.T).T[:, :3]

	# MuJoCo uses -Z as the viewing direction; use -Z for perspective divide
	z = points_cam[:, 2]
	denom = -z
	valid = np.abs(denom) > 1e-8
	x_norm = np.empty_like(denom)
	y_norm = np.empty_like(denom)
	x_norm[:] = np.nan
	y_norm[:] = np.nan
	x_norm[valid] = points_cam[valid, 0] / denom[valid]
	y_norm[valid] = points_cam[valid, 1] / denom[valid]

	u = K[0, 0] * x_norm + K[0, 2]
	# Flip sign on y to account for image coordinates increasing downward
	v = -K[1, 1] * y_norm + K[1, 2]
	pixels = np.stack([u, v], axis=1).astype(np.float32)
	return pixels

class LiberoGymEnvWrapper(gymnasium.Env):
	def __init__(self, env, init_states=None, action_mag=3, max_steps=300):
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
		self.max_steps = max_steps
		self.im_count = 0
		self.reset_frame = None
		self.ee_pose = None
		# self.observation_space = env.observation_space
		# self.action_space = env.action_space

	def reset(self, seed=0):
		obs = self.env.reset()
		self.reset_frame = obs['agentview_image']
		self.ee_pose = obs['robot0_eef_pos']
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
				self.ee_pose = obs_i['robot0_eef_pos']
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
			self.ee_pose = obs['robot0_eef_pos']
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
		# plt.imshow(obs['agentview_image'])
		# plt.savefig(f'./libero_im/im{self.im_count}_{self.count}.png')
		# plt.close()
		self.im_count += 1
		return obs_out, reward, done, False, info
		# return np.zeros(1024).astype(np.float32), 0, False, False, {}
	
	def render(self):
		return
	
	def close(self):
		return
	
	def project_world_points_to_pixels(self, points_world, camera_name='agentview', image_size=(128, 128), K=None, T_world_cam=None):
		return project_world_points_to_pixels(points_world, self.env, camera_name=camera_name, image_size=image_size, K=K, T_world_cam=T_world_cam)


class DiffusionPolicyEnvWrapper(VecEnvWrapper):
	def __init__(self, 
			  env, 
			  cfg=None, 
			  num_env=1, 
			  noise_state=False, 
			  standard_actions=False, 
			  action_mag=3, 
			  action_play_horizon=None, 
			  action_mode='standard', 
			  action_horizon=-1, 
			  task=-1,
			  agent_path=None,
			  proprio_obs=False,
			  residual_scale=0.1,
	):
		super().__init__(env)
		if agent_path is not None:
			self.agent_path = agent_path
		else:
			raise ValueError("agent_path must be provided.")
		if action_play_horizon is not None:
			self.policy_ac_chunk = action_play_horizon
		else:
			self.policy_ac_chunk = 4
		
		if action_horizon < 0:
			self.action_horizon = self.policy_ac_chunk
		else:
			self.action_horizon = action_horizon
		action_len = self.action_horizon
		# if standard_actions:
			# action_mag = 1
		action_space = spaces.Box(
			low=-action_mag*np.ones(7*action_len),
			high=action_mag*np.ones(7*action_len),
			dtype=np.float32
		)
		self.action_space = action_space

		obs_dim = 512*2
		if proprio_obs:
			obs_dim += 9
		obs_dim += 7 * action_len
		observation_space = spaces.Box(
			low=-np.inf*np.ones(obs_dim),
			high=np.inf*np.ones(obs_dim),
			dtype=np.float32
		)
		self.observation_space = observation_space
		self.proprio_obs = proprio_obs
		self.env = env
		self.device = 0
		self.task = task
		self.num_env = num_env
		self.load_diffusion_policy()
		self.obs = None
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
		self.last_diffusion_action = None
		self.residual_scale = residual_scale

	def load_diffusion_policy(self):
		path = self.agent_path 
		with open(path + "/agent_config.yaml", "r") as f:
			config_yaml = f.read()
			agent_config = yaml.safe_load(config_yaml)
		with open(path + "/exp_config.yaml", "r") as f:
			config_yaml = f.read()
			obs_config = yaml.safe_load(config_yaml)
		agent = hydra.utils.instantiate(agent_config)
		agent = agent.to(device=self.device)
		save_dict = torch.load(path + '/model.ckpt', map_location=f'cuda:{self.device}')
		agent.load_state_dict(save_dict["model"], strict=False)
		self.agent = agent.eval()
		with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'libero_commands_bert_embeddings.pkl'), 'rb') as f:
			import pickle
			all_embeddings = pickle.load(f)
		task = all_embeddings[self.task.language.encode('utf-8')]
		self.task_embed = torch.tensor(task).to(dtype=torch.float32, device=self.device)
		self.task_embed = self.task_embed[None]
		self.task_embed = self.task_embed.repeat(self.num_env, 1)
	
	def get_diffusion_policy(self):
		diffusion_policy = DiffusionPolicyWrapper(self.agent, self.task_embed)
		return diffusion_policy, self.policy_ac_chunk, 7

	def get_base_action_flat(self):
		if self.last_diffusion_action is None:
			return None
		return self.last_diffusion_action.reshape(self.last_diffusion_action.shape[0], -1).detach().cpu().numpy()

	def get_gripper_pos(self):
		img_h = self.cfg.data.img_h if self.cfg is not None else 128
		img_w = self.cfg.data.img_w if self.cfg is not None else 128
		gripper_pos = np.asarray(self.venv.get_attr('ee_pose'))
		if gripper_pos.ndim == 1:
			gripper_pos = gripper_pos[None]
		pixels = []
		for i in range(self.num_env):
			px = self.venv.env_method(
				'project_world_points_to_pixels',
				gripper_pos[i:i + 1],
				'agentview',
				(img_h, img_w),
				indices=i,
			)[0][0]
			pixels.append(px)
		pixels = np.asarray(pixels, dtype=np.float32)
		return pixels[0] if self.num_env == 1 else pixels

	def step_async(self, actions):
		if not self.standard_actions:
			if self.last_diffusion_action is None:
				num_envs = self.obs.shape[0] if self.obs is not None else actions.shape[0] // (7 * self.action_horizon) if len(actions.shape) == 1 else actions.shape[0]
				diffusion_noise = torch.randn(num_envs, self.policy_ac_chunk, 7).to(device=self.device)
				diffusion_action = self.agent.diffuse_noise(
					diffusion_noise,
					None,
					self.proprio,
					imfeat=self.im_tokens,
					task=self.task_embed,
				)
				if self.action_horizon < self.policy_ac_chunk:
					diffusion_action = diffusion_action[:, :self.action_horizon, :]
				self.last_diffusion_action = diffusion_action
			else:
				diffusion_action = self.last_diffusion_action
			
			residual_actions = torch.tensor(actions, device=self.device, dtype=torch.float32)
			if self.action_horizon > 1:
				residual_actions = residual_actions.view(-1, self.action_horizon, 7)
			else:
				if len(residual_actions.shape) == 1:
					residual_actions = residual_actions.unsqueeze(0)
				residual_actions = residual_actions[:,None]
			
			final_action = diffusion_action + self.residual_scale * residual_actions
			final_action = final_action.detach().cpu().numpy()
			
			if self.action_horizon == 1:
				final_action = final_action[:,0]
			
			self.venv.step_async(final_action)
		else:
			actions = actions.reshape(-1, self.action_horizon, 7)
			self.venv.step_async(actions)

	def step_wait(self):
		obs, rewards, dones, infos = self.venv.step_wait()
		obs, im_tokens = self.process_obs(obs)
		rewards = rewards - np.ones_like(rewards)
		
		self.obs = torch.tensor(obs, device=self.device, dtype=torch.float32)
		self.im_tokens = im_tokens
		self.noise = torch.randn(self.obs.shape[0], 7*self.action_horizon, device=self.device, dtype=torch.float32)
		
		diffusion_noise = torch.randn(self.obs.shape[0], self.policy_ac_chunk, 7).to(device=self.device)
		diffusion_action = self.agent.diffuse_noise(
			diffusion_noise,
			None,
			self.proprio,
			imfeat=self.im_tokens,
			task=self.task_embed,
		)
		if self.action_horizon < self.policy_ac_chunk:
			diffusion_action = diffusion_action[:, :self.action_horizon, :]
		self.last_diffusion_action = diffusion_action
		
		diffusion_action_flat = diffusion_action.view(diffusion_action.shape[0], -1)
		obs_out = torch.cat([self.obs, diffusion_action_flat], dim=1)

		for i in range(len(infos)):
			if 'terminal_observation' in infos[i].keys():
				term_obs, _ = self.process_obs(infos[i]['terminal_observation'][None], update_state=False)
				term_diffusion = self.last_diffusion_action[i:i+1] if self.last_diffusion_action is not None else torch.zeros(1, self.action_horizon, 7, device=self.device)
				term_diffusion_flat = term_diffusion.view(1, -1)
				term_obs_full = torch.cat([term_obs, term_diffusion_flat], dim=1)
				infos[i]['terminal_observation'] = term_obs_full.flatten().detach().cpu().numpy()
		self.count += 1
		return obs_out.detach().cpu().numpy(), rewards, dones, infos

	def step_rand(self, model=None):
		diffusion_noise = torch.randn(self.num_env, self.policy_ac_chunk, 7).to(device=self.device)
		action_diffusion = self.agent.diffuse_noise(diffusion_noise, self.imgs, self.proprio, imfeat=self.im_tokens, task=self.task_embed)
		
		if self.action_horizon < self.policy_ac_chunk:
			action_diffusion = action_diffusion[:, :self.action_horizon, :]
		
		self.last_diffusion_action = action_diffusion
		
		diffusion_action_flat = action_diffusion.view(action_diffusion.shape[0], -1)
		obs_with_diffusion = torch.cat([self.obs, diffusion_action_flat], dim=1)
		
		if model is not None:
			obs_with_diffusion_np = obs_with_diffusion.detach().cpu().numpy()
			action_residual, _ = model.predict(obs_with_diffusion_np, deterministic=False)
			action_residual = torch.tensor(action_residual, device=self.device, dtype=torch.float32)
			action_residual = torch.clamp(action_residual, -2, 2)
		else:
			action_residual = torch.zeros(self.num_env, self.action_horizon * 7, device=self.device, dtype=torch.float32)
		
		if self.action_horizon > 1:
			action_residual = action_residual.view(-1, self.action_horizon, 7)
		else:
			if len(action_residual.shape) == 1:
				action_residual = action_residual.unsqueeze(0)
			action_residual = action_residual[:,None]
		final_action = action_diffusion + self.residual_scale * action_residual
		action_residual_flat = action_residual.view(action_residual.shape[0], -1)
		action_residual_out = action_residual_flat.detach().cpu().numpy()
		
		final_action_np = final_action.detach().cpu().numpy()
		if self.action_horizon == 1:
			final_action_np = final_action_np[:,0]
		
		self.venv.step_async(final_action_np)
		obs, reward, done, info = self.venv.step_wait()
		obs, im_tokens = self.process_obs(obs)
		self.im_tokens = im_tokens

		reward = reward - 1
		self.obs = torch.tensor(obs, device=self.device, dtype=torch.float32)
		
		next_diffusion_noise = torch.randn(self.num_env, self.policy_ac_chunk, 7).to(device=self.device)
		next_action_diffusion = self.agent.diffuse_noise(next_diffusion_noise, self.imgs, self.proprio, imfeat=self.im_tokens, task=self.task_embed)
		if self.action_horizon < self.policy_ac_chunk:
			next_action_diffusion = next_action_diffusion[:, :self.action_horizon, :]
		self.last_diffusion_action = next_action_diffusion
		
		next_action_diffusion_flat = next_action_diffusion.view(next_action_diffusion.shape[0], -1)
		obs_out = torch.cat([self.obs, next_action_diffusion_flat], dim=1)
		
		if self.standard_actions:
			action_residual_out = final_action_np
		self.count += 1
		return obs_out.detach().cpu().numpy(), reward, done, info, action_residual_out

	def reset(self):
		obs = self.env.reset()
		obs, im_tokens = self.process_obs(obs)
		self.obs = torch.tensor(obs, device=self.device, dtype=torch.float32)
		self.im_tokens = im_tokens
		self.noise = torch.randn(self.obs.shape[0], 7*self.action_horizon, device=self.device, dtype=torch.float32)
		
		diffusion_noise = torch.randn(self.obs.shape[0], self.policy_ac_chunk, 7).to(device=self.device)
		diffusion_action = self.agent.diffuse_noise(
			diffusion_noise,
			None,
			self.proprio,
			imfeat=self.im_tokens,
			task=self.task_embed,
		)
		if self.action_horizon < self.policy_ac_chunk:
			diffusion_action = diffusion_action[:, :self.action_horizon, :]
		self.last_diffusion_action = diffusion_action
		
		diffusion_action_flat = diffusion_action.view(diffusion_action.shape[0], -1)
		obs_out = torch.cat([self.obs, diffusion_action_flat], dim=1)
		self.count = 0
		return obs_out.detach().cpu().numpy()
	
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
		if self.proprio_obs:
			imfeat = torch.cat((imfeat, self.proprio), dim=1)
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
	
	
class SamplesContainer:
    def __init__(self, trajectories):
        self.trajectories = torch.tensor(trajectories)

class DiffusionPolicyWrapper:
	def __init__(
		self,
		agent,
		task_embed,
	):
		self.agent = agent
		self.task_embed = task_embed

	def __call__(self, cond, deterministic=False):
		action = cond['noise_action']
		proprio = cond['state'][:,-9:]
		im_tokens = cond['state'][:,:-9]
		im_tokens = im_tokens.view(im_tokens.size(0), 2, 512)
		if cond['noise_action'].shape[0] > 1:
			task_embed = self.task_embed.repeat(cond['noise_action'].shape[0], 1)
		else:
			task_embed = self.task_embed
		action_diffusion = self.agent.diffuse_noise(action, None, proprio, imfeat=im_tokens, task=task_embed).detach()
		# action_diffusion = action_diffusion.reshape(action_diffusion.size(0), -1)
		action_diffusion = SamplesContainer(action_diffusion)
		return action_diffusion
		
		# proprio [1, 9], im_tokens [1, 2, 512], task_embed [1, 768], action = [1, 4, 7]
