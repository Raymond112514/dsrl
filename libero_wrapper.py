import os
import sys

import gymnasium
from gymnasium import spaces
import numpy as np
import torch
from stable_baselines3.common.vec_env import VecEnvWrapper

DIT_POLICY_ROOT = os.environ.get("DIT_POLICY_ROOT", "/home/raymond112514/dit-policy")
if DIT_POLICY_ROOT not in sys.path:
	sys.path.insert(0, DIT_POLICY_ROOT)

from utils.policy_eval import _cam_tensor, load_policy, proprio_from_obs  # noqa: E402
from utils.task_conditioning_utils import format_task_conditioning_log  # noqa: E402

_OBS_KEYS = (
	"agentview_image",
	"robot0_eye_in_hand_image",
	"robot0_gripper_qpos",
	"robot0_joint_pos",
)


def _flatten_obs(obs):
	return np.concatenate([np.asarray(obs[k], dtype=np.float32).reshape(-1) for k in _OBS_KEYS])


def _unflatten_obs_batch(flat_obs):
	out = []
	for row in flat_obs:
		o = {}
		o["agentview_image"] = row[: 128 * 128 * 3].reshape(128, 128, 3).astype(np.uint8)
		o["robot0_eye_in_hand_image"] = row[128 * 128 * 3 : 2 * 128 * 128 * 3].reshape(128, 128, 3).astype(np.uint8)
		o["robot0_gripper_qpos"] = row[2 * 128 * 128 * 3 : 2 * 128 * 128 * 3 + 2]
		o["robot0_joint_pos"] = row[2 * 128 * 128 * 3 + 2 :]
		out.append(o)
	return out


def _proprio_np(raw_obs):
	if "robot0_eef_pos" in raw_obs:
		return proprio_from_obs(raw_obs)
	return np.concatenate(
		[
			np.asarray(raw_obs["robot0_gripper_qpos"], dtype=np.float32).reshape(-1),
			np.asarray(raw_obs["robot0_joint_pos"], dtype=np.float32).reshape(-1),
		],
		axis=0,
	)


class LiberoGymEnvWrapper(gymnasium.Env):
	"""
	A wrapper for the Libero gym environment that flattens the observation dictionary into a single numpy array.
	"""

	def __init__(self, env, init_states=None, action_mag=1.5, max_steps=300):
		super(LiberoGymEnvWrapper, self).__init__()
		self.env = env
		obs_dim = 9 + 2 * 3 * 128 * 128
		self.observation_space = spaces.Box(
			low=-np.inf * np.ones(obs_dim),
			high=np.inf * np.ones(obs_dim),
			dtype=np.float32,
		)
		self.action_space = spaces.Box(
			low=-action_mag * np.ones(7),
			high=action_mag * np.ones(7),
			dtype=np.float32,
		)
		self.init_states = init_states
		self.max_steps = max_steps
		self.count = 0
		self.last_raw_obs = None
		self.img = None

	def get_last_raw_obs(self):
		if self.last_raw_obs is None:
			raise RuntimeError("No observation yet; call reset() first.")
		return self.last_raw_obs

	def reset(self, seed=0):
		obs = self.env.reset()
		if self.init_states is not None:
			idx = np.random.randint(0, self.init_states.shape[0])
			obs = self.env.set_init_state(self.init_states[idx])
		self.last_raw_obs = obs
		self.img = obs["agentview_image"].copy()
		self.count = 0
		return _flatten_obs(obs), {}

	def step(self, action):
		action = np.asarray(action, dtype=np.float32)
		obs = None
		reward = 0.0
		done = False
		info = {}
		if action.ndim == 2:
			for i in range(action.shape[0]):
				obs, reward_i, done_i, info_i = self.env.step(action[i])
				self.count += 1
				if reward_i > 0 or done_i:
					reward, done, info = float(reward_i), bool(done_i), info_i
					break
			if obs is None:
				obs, reward_i, done_i, info_i = self.env.step(action[-1])
				reward, done, info = float(reward_i), bool(done_i), info_i
				self.count += 1
		else:
			obs, reward_i, done_i, info_i = self.env.step(action.reshape(-1))
			reward, done, info = float(reward_i), bool(done_i), info_i
			self.count += 1
		self.last_raw_obs = obs
		self.img = obs["agentview_image"].copy()
		if self.count >= self.max_steps:
			done = True
		return _flatten_obs(obs), reward, done, False, info


class DiffusionPolicyEnvWrapper(VecEnvWrapper):
	"""
	A vectorized libero gym environment wrapper that wraps around the diffusion policy.
	Actions are in the noise action space and are denoised through the diffusion policy to produce actual actions.
	"""

	def __init__(
		self,
		env,
		num_env=1,
		task=None,
		agent_path=None,
		ckpt_name="latest.ckpt",
		device="cuda:0",
		action_mag=1.5,
		action_horizon=-1,
		use_proprio=False,
		diffusion_policy_path=None,
		task_embeddings_path=None,
		**_kwargs,
	):
		super().__init__(env)
		if agent_path is None:
			agent_path = diffusion_policy_path
		if agent_path is None:
			raise ValueError("agent_path (checkpoint directory) must be provided.")
		if task_embeddings_path is not None:
			print("Warning: task_embeddings_path is ignored; task conditioning comes from the checkpoint.")

		self.task = task
		self.device = device
		self.num_env = self.num_envs if num_env <= 0 else num_env
		self.use_proprio = use_proprio

		self.agent, self.transform, self.task_embed = load_policy(
			agent_path,
			ckpt_name,
			libero_task=task,
			device=device,
			num_env=self.num_env,
		)
		self.policy_ac_chunk = int(self.agent.ac_chunk)
		self.action_horizon = (
			self.policy_ac_chunk if action_horizon < 0 else int(action_horizon)
		)
		self.action_horizon = min(self.action_horizon, self.policy_ac_chunk)

		print(
			format_task_conditioning_log(
				bool(self.task_embed is not None),
				getattr(self.agent, "task_conditioning_mode", None),
				self.task_embed,
				task,
			)
		)
		print(
			f"DSRL policy ac_chunk={self.policy_ac_chunk}  "
			f"action_horizon={self.action_horizon}  ckpt={ckpt_name}"
		)

		self.imgs = None
		self.proprio = None
		self.im_tokens = None

		with torch.no_grad():
			dummy = torch.zeros(1, 3, 224, 224, device=self.device)
			probe_imgs = {"cam0": dummy, "cam1": dummy.clone()}
			probe_tokens = self.agent.get_imfeat(probe_imgs)
			obs_dim = probe_tokens.reshape(1, -1).shape[1]
		if use_proprio:
			obs_dim += 9

		self.observation_space = spaces.Box(
			low=-np.inf, high=np.inf, shape=(obs_dim,), dtype=np.float32
		)
		self.action_space = spaces.Box(
			low=-action_mag * np.ones(7 * self.action_horizon),
			high=action_mag * np.ones(7 * self.action_horizon),
			dtype=np.float32,
		)

	def _imfeat_to_numpy(self, imfeat):
		return imfeat.detach().cpu().numpy().astype(np.float32)

	def _process_raw_obs_list(self, raw_obs_list, update_state=True):
		imgs = {
			"cam0": torch.cat(
				[_cam_tensor(o["agentview_image"], self.transform, self.device) for o in raw_obs_list],
				dim=0,
			),
			"cam1": torch.cat(
				[
					_cam_tensor(o["robot0_eye_in_hand_image"], self.transform, self.device)
					for o in raw_obs_list
				],
				dim=0,
			),
		}
		proprio = torch.stack(
			[torch.from_numpy(_proprio_np(o)) for o in raw_obs_list], dim=0
		).float().to(self.device)
		im_tokens = self.agent.get_imfeat(imgs)
		imfeat = im_tokens.reshape(im_tokens.size(0), -1)
		if self.use_proprio:
			imfeat = torch.cat((imfeat, proprio), dim=1)
		if update_state:
			self.imgs = imgs
			self.proprio = proprio
			self.im_tokens = im_tokens
		return imfeat, im_tokens

	def _process_flat_obs(self, flat_obs, update_state=True):
		return self._process_raw_obs_list(_unflatten_obs_batch(flat_obs), update_state=update_state)

	def reset(self):
		self.venv.reset()
		raw_obs_list = self.venv.env_method("get_last_raw_obs")
		imfeat, self.im_tokens = self._process_raw_obs_list(raw_obs_list, update_state=True)
		return self._imfeat_to_numpy(imfeat)

	def step_async(self, actions):
		actions = torch.as_tensor(actions, device=self.device, dtype=torch.float32)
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
		_obs, rewards, dones, infos = self.venv.step_wait()
		raw_obs_list = self.venv.env_method("get_last_raw_obs")
		imfeat, self.im_tokens = self._process_raw_obs_list(raw_obs_list, update_state=True)
		rewards = rewards - np.ones_like(rewards)
		for i in range(len(infos)):
			if "terminal_observation" in infos[i]:
				term_imfeat, _ = self._process_flat_obs(
					infos[i]["terminal_observation"][None], update_state=False
				)
				infos[i]["terminal_observation"] = term_imfeat.flatten().detach().cpu().numpy()
		return self._imfeat_to_numpy(imfeat), rewards, dones, infos

	def step_rand(self):
		action = torch.randn(self.num_env, self.action_horizon, 7, device=self.device)
		action_out = action.detach().cpu().numpy()
		action_diffusion = self.agent.diffuse_noise(
			action, self.imgs, self.proprio, imfeat=self.im_tokens, task=self.task_embed,
		).detach().cpu().numpy()
		if self.action_horizon == 1:
			action_diffusion = action_diffusion[:, 0]
		self.venv.step_async(action_diffusion)
		_obs, reward, done, info = self.venv.step_wait()
		raw_obs_list = self.venv.env_method("get_last_raw_obs")
		imfeat, self.im_tokens = self._process_raw_obs_list(raw_obs_list, update_state=True)
		return self._imfeat_to_numpy(imfeat), reward - 1, done, info, action_out
