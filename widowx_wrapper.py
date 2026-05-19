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

from stable_baselines3.common.vec_env import VecEnvWrapper
from torchvision import transforms
from collections import deque
from torchvision.transforms._presets import ImageClassification
from torchvision.transforms import functional as F_im, InterpolationMode
from pathlib import Path
import pickle
import PIL.Image as Image

import imageio
import sys
import select
import time


import pickle
import copy
import datetime

from transformers import AutoModelForVision2Seq, AutoProcessor
from flax.training import checkpoints
import jax
import flax.linen as nn
from torchvision import models

class PickleLogger:
	def __init__(self, filename):
		self.filename = filename

		if os.path.exists(filename):
			timestamp = datetime.datetime.now().strftime("%m_%d_%H_%M_%S")
			base, ext = os.path.splitext(filename)
			self.filename = f"{base}_{timestamp}{ext}"

		self.data = []
		print("Logging pkl to: ", self.filename)

	def __call__(self, step):
		"""Log one transition dict."""
		self.data.append(copy.deepcopy(step))

	def close(self):
		if len(self.data) > 3:
			print("Saving log to: ", self.filename)
			with open(self.filename, "wb") as f:
				pickle.dump(self.data, f)
			print("Done saving.")
		else:
			print("Not enough data to save, not saving.")

class HistoryNormalizerDataset:
	def __init__(self, use_normalization=True):
		ACT_MEAN = [
			1.9296819e-04,
			1.3667766e-04,
			-1.4583133e-04,
			-1.8390431e-04,
			-3.0808983e-04,
			2.7425270e-04,
			0.0,
		]
		ACT_STD = [
			0.00912848,
			0.0127196,
			0.01229497,
			0.02606696,
			0.02875283,
			0.07807977,
			1.0,
		]
		bridge_stats = {"action": {"mean": [0.0002175870758946985, 0.00012508328654803336, -0.00017108391330111772, -0.00016170805611182004, -0.00025248515885323286, 0.0002515809901524335, 0.5879484415054321], "std": [0.009632345288991928, 0.013500665314495564, 0.012510549277067184, 0.02814517915248871, 0.030282501131296158, 0.07585408538579941, 0.4877164959907532], "max": [0.41691166162490845, 0.25864794850349426, 0.21218234300613403, 3.122201919555664, 1.8618112802505493, 6.280478477478027, 1.0], "min": [-0.4007510244846344, -0.13874775171279907, -0.22553899884223938, -3.2010786533355713, -1.8618112802505493, -6.279075622558594, 0.0], "p99": [0.028122276067733765, 0.040630316659808145, 0.03994889184832546, 0.08121915772557152, 0.07724379181861864, 0.20214049845933896, 1.0], "p01": [-0.028539552688598632, -0.041432044506073, -0.025977383628487588, -0.08020886614918708, -0.09213060349225997, -0.2054861941933632, 0.0]}, "num_transitions": 2195527, "num_trajectories": 60064, "proprio": {"mean": [0.30904421210289, 0.03045576810836792, 0.06558335572481155, 0.00706615811213851, -0.07828661799430847, 0.10661189258098602, 0.7149162292480469], "std": [0.060593392699956894, 0.09172302484512329, 0.051857877522706985, 0.13139289617538452, 0.1698092669248581, 0.5735825896263123, 0.351696252822876], "max": [0.5862360596656799, 0.4034728705883026, 0.36494991183280945, 1.514088749885559, 1.570796251296997, 3.1415255069732666, 1.1154625415802002], "min": [-0.04167502000927925, -0.3945816159248352, -0.15537554025650024, -3.141592502593994, -1.4992541074752808, -3.14153790473938, 0.04637829214334488], "p99": [0.4527312242984769, 0.23490807592868757, 0.1973453593254087, 0.37877989292144754, 0.27723048210143925, 1.8378053522109963, 1.0105689764022827], "p01": [0.17017078369855881, -0.16965715914964677, -0.054787094071507454, -0.3655692100524902, -0.5435487496852874, -1.3501438736915587, 0.052190229296684265]}}
		self.raw_state_mean = np.array(bridge_stats['proprio']['mean'])
		self.raw_state_std = np.array(bridge_stats['proprio']['std'])
		self.raw_action_mean = np.array(ACT_MEAN)
		self.raw_action_std = np.array(ACT_STD)

	def normalize_data(self, data):
		return (data - self.state_mean[0:data.shape[0]]) / self.state_std[0:data.shape[0]]
	
	def unnormalize_data(self, data):
		return (torch.tensor(self.state_std).to(device=data.device) * data + torch.tensor(self.state_mean).to(device=data.device))

	def normalize_raw_state(self, state):
		return (state - self.raw_state_mean) / self.raw_state_std

	def unnormalize_raw_action(self, action):
		return self.raw_action_std * (action + self.raw_action_mean)

class SamplesContainer:
    def __init__(self, trajectories):
        self.trajectories = trajectories

class DiffusionPolicy:
	def __init__(self, agent_path):
		self.device = 'cuda:0'
		model_name = 'model.ckpt'

		with open(agent_path + "/agent_config.yaml", "r") as f:
			config_yaml = f.read()
			agent_config = yaml.safe_load(config_yaml)
		with open(agent_path + "/exp_config.yaml", "r") as f:
			config_yaml = f.read()
			obs_config = yaml.safe_load(config_yaml)

		agent = hydra.utils.instantiate(agent_config)
		agent = agent.to(device=self.device)
		save_dict = torch.load(agent_path + '/' + model_name, map_location=self.device, weights_only=False)
		agent.load_state_dict(save_dict["model"])
		self.agent = agent.eval()
		self.agent.set_to_eval()
		self.im_size = obs_config['params']['im_size']

	def get_imfeat(self, img):
		return self.agent.get_imfeat(img)

	def diffuse_noise(self, noise, imfeat):
		return self.agent.diffuse_noise(noise, imfeat)
	
	def __call__(self, cond=None, deterministic=False):
		imfeat = cond['state'][:, :512]
		actions = cond['noise_action']
		diffused_action = self.agent.diffuse_noise(actions, imfeat[None]).detach()[:,0]
		diffused_action = diffused_action.clone()
		return SamplesContainer(diffused_action)

def input_with_timeout(timeout=0.125):
	sys.stdout.flush()
	ready, _, _ = select.select([sys.stdin], [], [], timeout)
	if ready:
		line = sys.stdin.readline().rstrip()
		if line == 'a':
			return 2
		elif line == 'd':
			return 3
		elif line == 'f':
			return 4
		return 1
	else:
		return 0

class WidowXGymEnvWrapper(gymnasium.Env):
	def __init__(self, 
			env, 
			action_mag=3,
			save_trajs = False,
			traj_root = "",
			traj_phase = "training_rollouts",
			classifier_ckpt = None,
		):
		super(WidowXGymEnvWrapper, self).__init__() 
		self.env = env
		action_space = spaces.Box(
			low=-action_mag*np.ones(7),
			high=action_mag*np.ones(7),
			dtype=np.float32
		)
		self.action_space = action_space
		obs_dim = 7 + 3*256*256 #512*2
		observation_space = spaces.Box(
			low=-np.inf*np.ones(obs_dim),
			high=np.inf*np.ones(obs_dim),
			dtype=np.float32
		)
		self.observation_space = observation_space
		self.num_envs = 1
		self.count = 0
		self.log_count = 0

		self.max_reset_attempts = 5
		self.max_reset_steps = 100
		self.show_img = False
		self.classifier = None

		self.save_trajs = save_trajs
		self.logger = None
		self.traj_root = traj_root
		self.traj_phase = traj_phase
		if self.save_trajs:
			os.makedirs(os.path.join(self.traj_root, self.traj_phase), exist_ok=True)
			self.reset_logger()

	def set_traj_phase(self, phase: str) -> None:
		self.traj_phase = phase
		if self.save_trajs:
			os.makedirs(os.path.join(self.traj_root, self.traj_phase), exist_ok=True)

	def _traj_save_dir(self) -> str:
		return os.path.join(self.traj_root, self.traj_phase)

	def reset_logger(self):
		if self.logger is not None:
			self.logger.close()

		curr_time = datetime.datetime.now()
		curr_time_str = curr_time.strftime("%m_%d_%H_%M_%S")
		save_dir = self._traj_save_dir()
		os.makedirs(save_dir, exist_ok=True)
		self.logger = PickleLogger(filename=f"{save_dir}/traj-{self.log_count}_{curr_time_str}.pkl")
		self.log_count += 1

	def log_transition(
		self,
		proprio,
		image_primary,
		policy_obs,
		action_robot,
		action_policy,
		reward,
		metadata=None,
		done=False,
	):
		if not self.save_trajs or self.logger is None:
			return
		step = dict(
			proprio=np.asarray(proprio, dtype=np.float32),
			image_primary=np.asarray(image_primary, dtype=np.uint8),
			policy_obs=np.asarray(policy_obs, dtype=np.float32),
			action_robot=np.asarray(action_robot, dtype=np.float32),
			action_policy=np.asarray(action_policy, dtype=np.float32),
			reward=reward,
			metadata=metadata,
			done=bool(done),
		)
		self.logger(step)

	def reset(self, seed=0):
		if self.save_trajs:
			self.reset_logger()
		print("Press Enter to continue to next episode.")
		input()
		obs, info = self.env.reset(moving_time=5)
		obs_resize = self.resize_im(obs['image_primary'])
		obs_out = np.concatenate((obs_resize.flatten(), obs['proprio'][:7].flatten()), axis=0)
		self.count = 0
		return obs_out, {}
	
	def step(self, action):
		if len(action.shape) > 1:
			dones = []
			rews = []
			for i in range(action.shape[0]):
				obs_i, rew_i, done_i, term_i, info_i = self.single_step(action[i])
				dones.append(done_i)
				rews.append(rew_i)
				
			done = np.max(dones)
			rew = np.max(rews)
			return obs_i, rew, done, False, info_i
		else:
			return self.single_step(action)

	def single_step(self, action):
		obs, reward, done, trunc, info = self.env.step(action)

		if self.classifier is not None:
			img = {"im1": obs['image_primary']}
			logits = self.classifier.apply_fn(
				{"params": self.classifier.params}, img, train=False, rngs={"dropout": self.key}
			)
			success = nn.sigmoid(logits) >= 0.5
			if success:
				reward = 0
				print("classifier detects success")
			else:
				reward = -1
		else:
			user_input = input_with_timeout(timeout=0.05)
			if user_input == 1:
				reward = 0
				print('success')
			elif user_input == 2:
				reward = -1
				done = True
				print('canceled trajectory')
			else:
				reward = -1
			info['user_input'] = user_input
	
		if self.count >= 100 or reward == 0:
			done = True
		obs_resize = self.resize_im(obs['image_primary'])
		obs_out = np.concatenate((obs_resize.flatten(), obs['proprio'][:7].flatten()), axis=0)
		self.count += 1
		return obs_out, reward, done, False, info
	
	def render(self):
		return
	
	def close(self):
		if self.logger is not None:
			self.logger.close()
			self.logger = None
	
	def resize_im(self, im):
		return cv2.resize(im, (256, 256))

	


class DiffusionPolicyEnvWrapper(VecEnvWrapper):
	def __init__(self, 
			  env, 
			  num_env=1, 
			  noise_state=False, 
			  standard_actions=False, 
			  manual_gripper=False, 
			  action_magnitude=3, 
			  proprio_obs=True, 
			  resnet_obs=False, 
			  hist_len=-1, 
			  noise_critic=False,
			  agent_path=None,
		):
		super().__init__(env)
		self.act_chunk = 1
		if standard_actions:
			action_mag = 1
		else:
			action_mag = action_magnitude
		self.action_mag = action_mag
		if manual_gripper:
			action_dim = 8
		else:
			action_dim = 7
		self.action_dim = action_dim
		action_space = spaces.Box(
			low=-action_mag*np.ones(action_dim*self.act_chunk),
			high=action_mag*np.ones(action_dim*self.act_chunk),
			dtype=np.float32
		)
		self.action_space = action_space
		obs_dim = 512 + 7
		if noise_state:
			obs_dim += 7
		observation_space = spaces.Box(
			low=-np.inf*np.ones(obs_dim),
			high=np.inf*np.ones(obs_dim),
			dtype=np.float32
		)
		self.observation_space = observation_space
		self.env = env
		self.device = 0
		self.load_diffusion_policy(agent_path)
		im_size = self.agent.im_size
		self.obs = None
		self.num_env = num_env
		self.noise_state = noise_state
		self.standard_actions = standard_actions
		self.manual_gripper = manual_gripper
		self.noise_critic = noise_critic
		if im_size == 256:
			self.im_transform = models.ResNet34_Weights.DEFAULT.transforms()
		else:
			self.im_transform = ImageClassification(crop_size=im_size, resize_size=im_size)
		goal_im = imageio.imread('/home/raymond/dsrl/goal/mushroom.png')
		print(f"Loaded goal image with shape {goal_im.shape}")
		goal_im = torch.tensor(goal_im[None]).to(device=self.device, dtype=torch.float32).permute(0, 3, 1, 2)
		self.goal_im = self.im_transform(goal_im / 255.0)
		self.hist_normalizer = HistoryNormalizerDataset()
		self.next_gripper = None
		self._pending_policy_obs = None
		self._pending_policy_action = None
		self._pending_robot_action = None

	def _get_widowx_env(self):
		if hasattr(self.venv, "envs"):
			return self.venv.envs[0]
		return None

	def set_traj_phase(self, phase: str) -> None:
		base = self._get_widowx_env()
		if base is not None:
			base.set_traj_phase(phase)

	def _parse_flat_obs(self, obs_flat):
		obs_flat = np.asarray(obs_flat)
		if obs_flat.ndim == 1:
			obs_flat = obs_flat[None]
		image_primary = obs_flat[:, : 256 * 256 * 3].reshape(-1, 256, 256, 3).astype(np.uint8)
		proprio = obs_flat[:, 256 * 256 * 3 : 256 * 256 * 3 + 7]
		return proprio[0], image_primary[0]

	def _record_step(
		self,
		obs_flat,
		reward,
		done,
		info,
		policy_obs_before,
		action_policy,
		action_robot,
	):
		base = self._get_widowx_env()
		if base is None or not base.save_trajs:
			return
		if policy_obs_before is None or action_policy is None or action_robot is None:
			return
		proprio, image_primary = self._parse_flat_obs(obs_flat)
		if isinstance(policy_obs_before, torch.Tensor):
			policy_obs = policy_obs_before.detach().cpu().numpy()
		else:
			policy_obs = np.asarray(policy_obs_before)
		if policy_obs.ndim > 1:
			policy_obs = policy_obs[0]
		action_policy = np.asarray(action_policy).reshape(-1)
		action_robot = np.asarray(action_robot).reshape(-1)
		metadata = info[0] if isinstance(info, (list, tuple)) else info
		rew = float(reward[0] if hasattr(reward, "__len__") else reward)
		done_flag = bool(done[0] if hasattr(done, "__len__") else done)
		base.log_transition(
			proprio=proprio,
			image_primary=image_primary,
			policy_obs=policy_obs,
			action_robot=action_robot,
			action_policy=action_policy,
			reward=rew,
			metadata=metadata,
			done=done_flag,
		)

	def load_diffusion_policy(self, agent_path):
		self.agent = DiffusionPolicy(agent_path)

	def get_diffusion_policy(self):
		return self.agent, 1, self.action_dim

	def _policy_obs_snapshot(self, noise=None):
		if self.obs is None:
			return None
		if self.noise_state:
			if noise is None:
				noise = self.noise
			return torch.cat((self.obs, noise), dim=1).detach().clone()
		return self.obs.detach().clone()

	def step_async(self, actions):
		self._pending_policy_obs = self._policy_obs_snapshot()
		self._pending_policy_action = np.asarray(actions, dtype=np.float32).copy()
		if not self.standard_actions and not self.noise_critic:
			# Convert to tensor and apply preprocessing
			actions = torch.tensor(actions, device=self.device, dtype=torch.float32)
			# actions = torch.randn_like(actions)
			if len(actions.shape) == 1:
				actions = actions.unsqueeze(0)
			# Apply the diffusion model to modify actions
			if self.act_chunk > 1:
				actions = actions.view(actions.shape[0], self.act_chunk, -1)
				diffused_actions = self.agent.diffuse_noise(actions, self.im_tokens).detach().cpu().numpy()
			else:
				diffused_actions = self.agent.diffuse_noise(actions[:,None,:7], self.im_tokens).detach().cpu().numpy()[:,0]

			if self.manual_gripper:
				if actions[:,-1] > 0:
					diffused_actions[:,-1] = 1
				else:
					diffused_actions[:,-1] = 0
			diffused_actions = self.hist_normalizer.unnormalize_raw_action(diffused_actions)
			self._pending_robot_action = np.asarray(diffused_actions, dtype=np.float32).copy()
			self.venv.step_async(diffused_actions)
		else:
			# if self.noise_critic:
			unnormalized = self.hist_normalizer.unnormalize_raw_action(actions)
			self._pending_robot_action = np.asarray(unnormalized, dtype=np.float32).copy()
			self.venv.step_async(unnormalized)

	def step_wait(self):
		# Get results from the underlying VecEnv
		obs_flat, rewards, dones, infos = self.venv.step_wait()
		self._record_step(
			obs_flat,
			rewards,
			dones,
			infos,
			self._pending_policy_obs,
			self._pending_policy_action,
			self._pending_robot_action,
		)
		obs, im_tokens = self.process_obs(obs_flat)
		# rewards = rewards - np.ones_like(rewards)
		
		# Update the stored observations
		self.obs = torch.tensor(obs, device=self.device, dtype=torch.float32)
		self.im_tokens = im_tokens
		self.noise = torch.randn(self.obs.shape[0], 7, device=self.device, dtype=torch.float32)
		if self.noise_state:
			obs_out = torch.cat((self.obs, self.noise), dim=1)
		else:
			obs_out = self.obs

		for i in range(len(infos)):
			if 'terminal_observation' in infos[i].keys():
				term_obs, _ = self.process_obs(infos[i]['terminal_observation'][None])
				infos[i]['terminal_observation'] = term_obs.flatten().detach().cpu().numpy()
				if self.noise_state:
					new_noise = np.random.randn(7)
					infos[i]['terminal_observation'] = np.concatenate((infos[i]['terminal_observation'], new_noise), axis=0)
		return obs_out.detach().cpu().numpy(), rewards, dones, infos

	def step_rand(self):
		if self.act_chunk == 1:
			actions = torch.randn(self.num_env, 7).to(device=self.device)
			if not self.standard_actions:
				actions[actions < -self.action_mag] = -self.action_mag
				actions[actions > self.action_mag] = self.action_mag
			diffused_actions = self.agent.diffuse_noise(actions[:,None], self.im_tokens).detach().cpu().numpy()[:,0]
		else:
			actions = torch.randn(self.num_env, self.act_chunk, 7).to(device=self.device)
			if not self.standard_actions:
				actions[actions < -self.action_mag] = -self.action_mag
				actions[actions > self.action_mag] = self.action_mag
			diffused_actions = self.agent.diffuse_noise(actions, self.im_tokens).detach().cpu().numpy()
		self._pending_policy_obs = self._policy_obs_snapshot(
			noise=actions if self.noise_state else None
		)
		diffused_actions_normalized = diffused_actions.copy()
		diffused_actions = self.hist_normalizer.unnormalize_raw_action(diffused_actions)
		if self.manual_gripper and self.next_gripper is not None:
			diffused_actions[:,-1] = self.next_gripper
		self._pending_robot_action = np.asarray(diffused_actions, dtype=np.float32).copy()
		self.venv.step_async(diffused_actions)
		obs_flat, reward, done, info = self.venv.step_wait()
		
		# if info[0]['user_input'] == 3: 
		# 	self.next_gripper = 1
		# elif info[0]['user_input'] == 4:
		# 	self.next_gripper = 0
		# else:
			# self.next_gripper = None

		actions_np = actions.detach().cpu().numpy()
		if self.manual_gripper:
			if diffused_actions[:,-1] > 0.5:
				diffuse_act = 1
			else:
				diffuse_act = -1
			self._pending_policy_action = np.concatenate(
				(actions_np, diffuse_act * np.ones((self.num_env, 1))), axis=1
			)
		else:
			self._pending_policy_action = actions_np.copy()
		self._record_step(
			obs_flat,
			reward,
			done,
			info,
			self._pending_policy_obs,
			self._pending_policy_action,
			self._pending_robot_action,
		)
		obs, im_tokens = self.process_obs(obs_flat)
		self.im_tokens = im_tokens
		if isinstance(obs, torch.Tensor):
			self.obs = obs.detach()
		else:
			self.obs = torch.tensor(obs, device=self.device, dtype=torch.float32)
		if self.noise_state:
			obs_out = torch.cat((self.obs, actions), dim=1)
		else:
			obs_out = self.obs
		if self.standard_actions or self.noise_critic:
			action_out = diffused_actions_normalized
		else:
			action_out = self._pending_policy_action
		return obs_out.detach().cpu().numpy(), reward, done, info, action_out

	def close(self):
		base = self._get_widowx_env()
		if base is not None:
			base.close()
		if hasattr(self.venv, "close"):
			self.venv.close()

	def reset(self):
		obs = self.env.reset()
		obs, im_tokens = self.process_obs(obs)
		self.obs = torch.tensor(obs, device=self.device, dtype=torch.float32)
		self.im_tokens = im_tokens
		self.noise = torch.randn(self.obs.shape[0], 7, device=self.device, dtype=torch.float32)
		if self.noise_state:
			obs_out = torch.cat((self.obs, self.noise), dim=1)
		else:
			obs_out = self.obs
		self.next_gripper = None
		return obs_out.detach().cpu().numpy()
	
	def process_obs(self, obs):
		new_obs = {}
		new_obs['image_primary'] = obs[:,:256*256*3].reshape(-1, 256, 256, 3).astype('uint8')
		new_obs['proprio'] = torch.tensor(obs[:,256*256*3:]).to(device=self.device, dtype=torch.float32)
		tensor_im = torch.tensor(new_obs['image_primary']).to(device=self.device, dtype=torch.float32).permute(0, 3, 1, 2)
		new_obs['image'] = self.im_transform(tensor_im / 255.0)
		new_obs['image'] = torch.cat((new_obs['image'], self.goal_im), dim=1)
		im_tokens = self.agent.get_imfeat({'cam0': new_obs['image']})
		imfeat = torch.concat((im_tokens.view(im_tokens.size(0), -1), new_obs['proprio']), dim=1)

		return imfeat, im_tokens[None]
