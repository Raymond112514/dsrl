import numpy as np
import torch
import wandb
from tqdm import tqdm
import sys

sys.path.insert(0, '/home/raymond112514/dsrl/stable-baselines3')
from stable_baselines3.common.callbacks import BaseCallback


class CustomWandbCallback(BaseCallback):
    def __init__(
        self,
        log_freq=1000,
        use_wandb=True,
        eval_env=None,
        verbose=0,
        max_steps=-1,
        action_horizon=4,
        eval_episodes=10,
        eval_interval=20000,
    ):
        super().__init__(verbose)
        self.log_freq = log_freq
        self.use_wandb = use_wandb
        self.eval_env = eval_env
        self.action_horizon = action_horizon
        self.eval_episodes = eval_episodes
        self.eval_interval = eval_interval
        self.max_steps = max_steps

        self.episode_rewards = []
        self.episode_lengths = []
        self.success_rate = 0
        self.success_count = 0
        self.timesteps = 0

    def _on_step(self):
        for info in self.locals['infos']:
            if 'episode' in info:
                self.episode_lengths.append(info['episode']['l'])
        rew = self.locals['rewards'] + np.ones_like(self.locals['rewards'])
        self.episode_rewards.append(np.mean(rew))
        self.success_count += np.sum(self.locals['dones'])
        self.success_rate += np.logical_and(rew > 0, self.locals['dones']).sum()
        self.timesteps += self.action_horizon
        if self.n_calls % self.log_freq == 0:
            if len(self.episode_rewards) > 0:
                if self.use_wandb:
                    wandb.log({
                        "train/ep_len_mean": np.mean(self.episode_lengths),
                        "train/success_rate": self.success_rate / self.success_count,
                        "train/ep_rew_mean": np.mean(self.episode_rewards),
                        "train/timesteps": self.num_timesteps,
                        "train/ent_coef": self.locals['self'].logger.name_to_value['train/ent_coef'],
                        "train/actor_loss": self.locals['self'].logger.name_to_value['train/actor_loss'],
                        "train/critic_loss": self.locals['self'].logger.name_to_value['train/critic_loss'],
                        "train/ent_coef_loss": self.locals['self'].logger.name_to_value['train/ent_coef_loss'],
                    }, step=self.timesteps)
                self.episode_rewards = []
                self.episode_lengths = []
                self.success_rate = 0
                self.success_count = 0

        if self.timesteps % self.eval_interval == 0:
            self.evaluate(self.locals['self'])
        return True

    def set_initial_timesteps(self, timesteps):
        self.timesteps = timesteps

    def evaluate(self, agent, metric_key="eval/success_rate"):
        if self.eval_episodes > 0:
            with torch.no_grad():
                success = []
                for _ in tqdm(range(self.eval_episodes), desc="Evaluating"):
                    obs = self.eval_env.reset()
                    success_i = np.zeros(obs.shape[0])
                    for _ in range(self.max_steps):
                        action, _ = agent.predict(obs, deterministic=False)
                        next_obs, reward, _, _ = self.eval_env.step(action)
                        obs = next_obs
                        success_i[reward >= 0] = 1
                    success.extend(success_i)
                success_rate = np.mean(success)
                print(f"{metric_key}: {success_rate:.3f}")
                if self.use_wandb:
                    wandb.log({metric_key: success_rate}, step=self.timesteps)


def collect_rollouts(model, env, num_rollouts, max_steps, log_data=False):
    success_rates = []
    success_transitions = []
    failed_transitions = []
    for i in range(num_rollouts):
        print(f"Collecting rollout {i}")
        obs = env.reset()
        reward_total = np.zeros(env.num_envs)
        done = np.zeros(env.num_envs, dtype=bool)
        trajectory = [[] for _ in range(env.num_envs)]
        is_success = np.zeros(env.num_envs, dtype=bool)
        for _ in range(max_steps):
            next_obs, reward, done, info, action_out = env.step_rand(model=None)
            action_out = action_out.reshape(-1, action_out.shape[1] * action_out.shape[2])
            action_out = model.policy.scale_action(action_out)
            if log_data:
                model.replay_buffer.add(
                    obs=obs,
                    next_obs=next_obs,
                    action=action_out,
                    reward=reward,
                    done=done,
                    infos=info,
                )
            for k in range(env.num_envs):
                if not is_success[k]:
                    transition = dict(
                        obs=obs[k],
                        action=action_out[k],
                        reward=reward[k],
                        next_obs=next_obs[k],
                        done=done[k],
                    )
                    trajectory[k].append(transition)
            is_success = is_success | (reward == 0)
            obs = next_obs
            reward_total += reward
            if all(is_success):
                break
        for k in range(env.num_envs):
            if is_success[k]:
                success_transitions.extend(trajectory[k])
            else:
                failed_transitions.extend(trajectory[k])
        success_rates.append(np.mean(is_success))
    return np.mean(success_rates), success_transitions, failed_transitions


def init_zero_residual_weights(model):
    actor = model.policy.actor
    if hasattr(actor, 'mu'):
        if isinstance(actor.mu, torch.nn.Linear):
            torch.nn.init.zeros_(actor.mu.weight)
            if actor.mu.bias is not None:
                torch.nn.init.zeros_(actor.mu.bias)
        elif isinstance(actor.mu, torch.nn.Sequential):
            for layer in actor.mu:
                if isinstance(layer, torch.nn.Linear):
                    torch.nn.init.zeros_(layer.weight)
                    if layer.bias is not None:
                        torch.nn.init.zeros_(layer.bias)
    return model
