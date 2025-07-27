import gym
import d4rl
import numpy as np
from stable_baselines3.common.vec_env import VecEnvWrapper
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import SubprocVecEnv
import torch
import hydra
from gymnasium import spaces
import gymnasium
import matplotlib.pyplot as plt
from matplotlib.backends.backend_agg import FigureCanvasAgg as FigureCanvas
def print_green(text):
	print(f"\033[92m{text}\033[0m")

def make_d4rl_env(env_name):
	env = gym.make(env_name)
	return env

class ObservationWrapper(gym.Wrapper):
  def __init__(self, env):
    super().__init__(env)
    print_green(env.observation_space)
    self.observation_space = spaces.Box(low=-np.inf * np.ones(29), high=np.inf * np.ones(29), dtype=np.float32)
    self.action_space = env.action_space
    
  def reset(self):
    self.env.set_target_goal((16.429338, 22.595423))
    obs = self.env.reset()
    self.env.set_target_goal((16.429338, 22.595423))
    #goal_xy = np.array(self.env.target_goal) / 100.0
    #obs = np.concatenate([obs, goal_xy])
    #print(f"Target goal: {self.env.target_goal}")
    return obs
  
  def step(self, action):
    obs, reward, done, info = self.env.step(action)
    #goal_xy = np.array(self.env.target_goal) / 100.0
    #obs = np.concatenate([obs, goal_xy])
    reward = np.array(reward)
    done = np.array(done)
    return obs, reward, done, info
  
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
		obs_dim = self.env.observation_space.shape[0]
		self.observation_space = self.env.observation_space
		self.obs_dim = obs_dim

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
				)
				diffused_actions_reshaped = diffused_actions.reshape(self.num_env, -1)
			self.venv.step_async(diffused_actions_reshaped)
		else:
			if self.critic_type == 'dsrl_na':
				actions = actions.reshape(-1, self.action_horizon, self.action_dim)
				actions_reshaped = actions.reshape(self.num_env, -1)
			else:
				actions_reshaped = actions
			self.venv.step_async(actions_reshaped)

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
                                "state": self.obs[:, :29],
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
		obs = self.venv.reset()
		self.obs = torch.tensor(obs, device=self.device, dtype=torch.float32)
		obs_out = self.obs
		return obs_out.detach().cpu().numpy(), {}
  
def make_env():
	env = make_d4rl_env('antmaze-medium-diverse-v0')
	env = ObservationWrapper(env)
	env = ActionChunkWrapper(env)
	return env

def convert_xy(xy, scaling, rows, cols, init_torso_x, init_torso_y, return_int=False):
  xy = (max(xy[0], 1e-4), max(xy[1], 1e-4))
  x = (xy[0] + init_torso_x) / scaling #col
  y = (xy[1] + init_torso_y) / scaling #row
  if return_int:
    x = int(x)
    y = int(y)
  x_offset = 0.5 * scaling
  y_offset = 0.5 * scaling
  x = x * scaling + x_offset
  y = (rows - 1 - y) * scaling + y_offset
  return (x, y)

env = gym.make('antmaze-medium-diverse-v0')
maze_info = env.get_maze_info()

def plot_maze(ant_pos, goal_xys, idx=0):
    colors = ['#9e0142', '#d53e4f', '#f46d43', '#fdae61', '#fee08b', '#e6f598',  '#abdda4', '#66c2a5', '#3288bd', '#5e4fa2']
    maze_map = maze_info['maze_map']
    scaling = maze_info['maze_size_scaling']
    rows, cols = len(maze_map), len(maze_map[0])
    fig, ax = plt.subplots(figsize=(6, 6))
    for r in range(rows):
        for c in range(cols):
            cell = maze_map[r][c]
            if cell == 1:
                x = c * scaling
                y = (rows - 1 - r) * scaling
                ax.add_patch(plt.Rectangle((x, y), scaling, scaling, color='black'))
            if cell == 'g':
                x = c * scaling
                y = (rows - 1 - r) * scaling
    for pos, color in zip(ant_pos, colors):
        for pxy in pos:
            ant_x, ant_y = convert_xy(pxy, scaling, rows, cols, maze_info['init_torso_x'], maze_info['init_torso_y'], return_int=False)
            ax.plot(ant_x, ant_y, marker='o', color=color, markersize=3)
    goal_x, goal_y = convert_xy([16.429338, 22.595423], scaling, rows, cols, maze_info['init_torso_x'], maze_info['init_torso_y'], return_int=True)
    ax.plot(goal_x, goal_y, "ko", markersize=10)
    #for gxy in goal:
            #goal_x, goal_y = convert_xy(gxy, scaling, rows, cols, maze_info['init_torso_x'], maze_info['init_torso_y'], return_int=True)
            #ax.plot(goal_x, goal_y, "ko", markersize=10)
    ax.set_xlim(0, cols * scaling)
    ax.set_ylim(0, rows * scaling)
    ax.set_aspect('equal')
    ax.axis('off')
    plt.savefig(f'maze.png')
    canvas = FigureCanvas(fig)
    canvas.draw()
    img = np.frombuffer(canvas.tostring_rgb(), dtype='uint8')
    img = img.reshape(fig.canvas.get_width_height()[::-1] + (3,))
    plt.close(fig)
    return img

def visualize_maze(trajectory):
  trajectory = np.array(trajectory) # (1000, 25, 29)
  ant_pos = trajectory[:, :, :2] #(1000, 25, 2)
  num_traj = ant_pos.shape[1]
  idxs = np.random.choice(num_traj, size=10, replace=False)
  ant_pos = np.transpose(ant_pos[:, idxs, :], (1, 0, 2)) #(10, 1000, 2)
  #goal = np.transpose(100 * goal[:, idxs, :], (1, 0, 2)) #(10, 1000, 2)
  img = plot_maze(ant_pos, goal_xys=None)
  return img
