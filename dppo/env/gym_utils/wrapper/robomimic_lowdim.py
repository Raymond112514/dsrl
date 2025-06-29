"""
Environment wrapper for Robomimic environments with state observations.

Also return done=False since we do not terminate episode early.

Modified from https://github.com/real-stanford/diffusion_policy/blob/main/diffusion_policy/env/robomimic/robomimic_lowdim_wrapper.py

For consistency, we will use Dict{} for the observation space, with the key "state" for the state observation.
"""

import numpy as np
import gym
from gym import spaces
import imageio

init_state0 = {'object': np.array([-0.11263075,  0.18697221,  0.89      ,  0.        ,  0.        ,                                                                                                                                                                                                       
		0.94859415,  0.3164951 , -0.02233408, -0.18030512,  0.12814585,                                                                     
	   -0.32051539,  0.94444066, -0.02468398,  0.06850271]), 
	   'robot0_joint_pos': np.array([-0.0157261 ,  0.16109365,  0.02702123, -2.64580695, -0.00889318, 2.95256944,  0.79484879]), 
		'robot0_joint_pos_cos': np.array([ 0.99987635,  0.98705245,  0.99963495, -0.8795952 ,  0.99996046, -0.98218824,  0.7003927 ]), 
	   'robot0_joint_pos_sin': np.array([-0.01572545,  0.16039779,  0.02701794, -0.4757229 , -0.00889306, 0.1878996 ,  0.71375771]), 
		'robot0_joint_vel': np.array([0., 0., 0., 0., 0., 0., 0.]), 
		'robot0_eef_pos': np.array([-0.10724899,  0.0063615 ,  1.01954115]), 
		'robot0_eef_quat': np.array([ 0.99733233,  0.00512828,  0.07279362, -0.00173431]), 
		'robot0_eef_vel_lin': np.array([0., 0., 0.]), 
		'robot0_eef_vel_ang': np.array([0., 0., 0.]), 
		'robot0_gripper_qpos': np.array([ 0.020833, -0.020833]), 
		'robot0_gripper_qvel': np.array([0., 0.])
	}
init_state1 = np.array([-0.35190257, -0.34051065,  0.46896785,  0.99652859,  0.02776294,
	   -0.4187279 ,  0.33803991,  0.00569769,  0.10794723, -0.39858335,
		0.32470616,  0.60066106, -0.11778628,  0.02974205,  0.93981861,
		0.31836724, -0.25677761, -0.34215876, -0.17622623, -0.31522818,
		0.94719126, -0.10012691, -0.85689658])

class RobomimicLowdimWrapper(gym.Env):
	def __init__(
		self,
		env,
		normalization_path=None,
		low_dim_keys=[
			"robot0_eef_pos",
			"robot0_eef_quat",
			"robot0_gripper_qpos",
			"object",
		],
		clamp_obs=False,
		init_state=None,
		render_hw=(256, 256),
		render_camera_name="agentview",
	):
		self.env = env
		self.init_state = init_state
		# self.init_state = init_state1
		# import pickle
		# with open('/home/ajwagen/research/exploratory_bc/diffusion_rl/init_state_robomimic_square.pkl', 'rb') as f:
			# self.init_state = pickle.load(f)
		self.render_hw = render_hw
		self.render_camera_name = render_camera_name
		self.video_writer = None
		self.clamp_obs = clamp_obs

		# set up normalization
		self.normalize = normalization_path is not None
		if self.normalize:
			normalization = np.load(normalization_path)
			self.obs_min = normalization["obs_min"]
			self.obs_max = normalization["obs_max"]
			self.action_min = normalization["action_min"]
			self.action_max = normalization["action_max"]

		# setup spaces
		low = np.full(env.action_dimension, fill_value=-1)
		high = np.full(env.action_dimension, fill_value=1)
		self.action_space = gym.spaces.Box(
			low=low,
			high=high,
			shape=low.shape,
			dtype=low.dtype,
		)
		self.obs_keys = low_dim_keys
		self.observation_space = spaces.Dict()
		obs_example_full = self.env.get_observation()
		obs_example = np.concatenate(
			[obs_example_full[key] for key in self.obs_keys], axis=0
		)
		low = np.full_like(obs_example, fill_value=-1)
		high = np.full_like(obs_example, fill_value=1)
		self.observation_space["state"] = spaces.Box(
			low=low,
			high=high,
			shape=low.shape,
			dtype=np.float32,
		)
		self.step_count = 0

	def normalize_obs(self, obs):
		obs = 2 * (
			(obs - self.obs_min) / (self.obs_max - self.obs_min + 1e-6) - 0.5
		)  # -> [-1, 1]
		if self.clamp_obs:
			obs = np.clip(obs, -1, 1)
		return obs

	def unnormalize_action(self, action):
		action = (action + 1) / 2  # [-1, 1] -> [0, 1]
		return action * (self.action_max - self.action_min) + self.action_min

	def get_observation(self, raw_obs):
		obs = {"state": np.concatenate([raw_obs[key] for key in self.obs_keys], axis=0)}
		if self.normalize:
			obs["state"] = self.normalize_obs(obs["state"])
		return obs

	def seed(self, seed=None):
		if seed is not None:
			np.random.seed(seed=seed)
		else:
			np.random.seed()

	def reset(self, options={}, **kwargs):
		"""Ignore passed-in arguments like seed"""
		# Close video if exists
		if self.video_writer is not None:
			self.video_writer.close()
			self.video_writer = None

		# Start video if specified
		if "video_path" in options:
			self.video_writer = imageio.get_writer(options["video_path"], fps=30)

		# Call reset
		new_seed = options.get(
			"seed", None
		)  # used to set all environments to specified seeds
		if self.init_state is not None:
			# always reset to the same state to be compatible with gym
			# raw_obs = self.env.reset_to({"states": self.init_state})
			raw_obs = self.env.reset_to(self.init_state)
		elif new_seed is not None:
			self.seed(seed=new_seed)
			raw_obs = self.env.reset()
		else:
			# random reset
			raw_obs = self.env.reset()
		# print(raw_obs)
		# print(type(raw_obs))
		# print(type(raw_obs['robot0_eef_pos']))
		# import pdb; pdb.set_trace()
		self.step_count = 0
		return self.get_observation(raw_obs)

	def step(self, action):
		if self.normalize:
			action = self.unnormalize_action(action)
		raw_obs, reward, done, info = self.env.step(action)

		obs = self.get_observation(raw_obs)

		# render if specified
		if self.video_writer is not None:
			video_img = self.render(mode="rgb_array")
			self.video_writer.append_data(video_img)
		self.step_count += 1
		return obs, reward, False, info
		# return obs, reward, done, info

	def render(self, mode="rgb_array"):
		h, w = self.render_hw
		return self.env.render(
			mode=mode,
			height=h,
			width=w,
			camera_name=self.render_camera_name,
		)
