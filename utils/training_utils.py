import numpy as np
import torch
import wandb
from stable_baselines3.common.callbacks import BaseCallback


class CustomWandbCallback(BaseCallback):
    def __init__(
        self,
        log_freq=1000,
        use_wandb=True,
        logging_env=None,
        eval_interval=10000,
        eval_episodes=2,
        verbose=0,
        max_steps=-1,
    ):
        super().__init__(verbose)
        self.log_freq = log_freq
        self.episode_rewards = []
        self.episode_lengths = []
        self.use_wandb = use_wandb
        self.logging_env = logging_env
        self.eval_episodes = eval_episodes
        self.eval_interval = eval_interval
        self.success_rate = 0
        self.success_count = 0
        self.episode_ever_success = None
        self.residual_to_base_ratios = []
        self.max_steps = max_steps
        self.timesteps = 0

    def _on_step(self):
        for info in self.locals['infos']:
            if 'episode' in info:
                self.episode_lengths.append(info['episode']['l'])
            if 'residual_to_base_ratio' in info:
                self.residual_to_base_ratios.append(info['residual_to_base_ratio'])
        rewards = self.locals['rewards']
        dones = self.locals['dones']
        if self.episode_ever_success is None:
            self.episode_ever_success = np.zeros_like(rewards, dtype=bool)
        self.episode_ever_success |= (rewards >= 0)
        self.success_count += np.sum(dones)
        self.success_rate += np.sum(self.episode_ever_success & dones)
        self.episode_ever_success[dones] = False

        rew = rewards + np.ones_like(rewards)
        self.episode_rewards.append(np.mean(rew))
        self.timesteps += 4

        if self.n_calls % self.log_freq == 0 and len(self.episode_rewards) > 0:
            if self.use_wandb:
                model = self.locals['self']
                log_dict = {
                    "train/ep_len_mean": np.mean(self.episode_lengths),
                    "train/success_rate": self.success_rate / self.success_count,
                    "train/ep_rew_mean": np.mean(self.episode_rewards),
                    "train/timesteps": self.num_timesteps,
                    "train/buffer_size": model.replay_buffer.size(),
                    "train/ent_coef": self.locals['self'].logger.name_to_value['train/ent_coef'],
                    "train/actor_loss": self.locals['self'].logger.name_to_value['train/actor_loss'],
                    "train/critic_loss": self.locals['self'].logger.name_to_value['train/critic_loss'],
                    "train/ent_coef_loss": self.locals['self'].logger.name_to_value['train/ent_coef_loss'],
                }
                if self.residual_to_base_ratios:
                    log_dict["train/residual_to_base_ratio"] = np.mean(self.residual_to_base_ratios)
                wandb.log(log_dict, step=self.timesteps)
            self.episode_rewards = []
            self.episode_lengths = []
            self.success_rate = 0
            self.success_count = 0
            self.residual_to_base_ratios = []

        if self.timesteps % self.eval_interval == 0:
            self.evaluate(self.locals['self'], deterministic=False)
        return True

    def evaluate(self, agent, deterministic=False):
        if self.eval_episodes <= 0:
            return
        with torch.no_grad():
            success = []
            for _ in range(self.eval_episodes):
                obs = self.logging_env.reset()
                success_i = np.zeros(obs.shape[0])
                for _ in range(self.max_steps):
                    action, _ = agent.predict(obs, deterministic=deterministic)
                    obs, reward, done, info = self.logging_env.step(action)
                    success_i[reward >= 0] = 1
                success.extend(success_i)
            success_rate = np.mean(success)
            if self.use_wandb:
                key = "eval/success_rate_deterministic" if deterministic else "eval/success_rate"
                wandb.log({key: success_rate}, step=self.timesteps)


def collect_rollouts(model, env, num_rollouts, max_steps, log_data=False, collect_base_actions=False):
    success = []
    base_actions = []
    for i in range(num_rollouts):
        print(f"Rollout {i}")
        obs = env.reset()
        reward_total = None
        is_success = np.zeros(env.num_envs, dtype=bool)
        for _ in range(max_steps):
            next_obs, reward, done, info, action_residual_out = env.step_rand(model=None)
            print(reward)
            if collect_base_actions:
                base = env.get_base_action_flat()
                if base is not None:
                    base_actions.append(base)
            if len(action_residual_out.shape) > 2:
                action_residual_out = action_residual_out.reshape(-1, action_residual_out.shape[1] * action_residual_out.shape[2])
            elif len(action_residual_out.shape) == 1 and env.num_envs > 1:
                action_residual_out = action_residual_out.reshape(env.num_envs, -1)
            action_residual_out = model.policy.scale_action(action_residual_out)
            if log_data:
                model.replay_buffer.add(
                    obs=obs,
                    next_obs=next_obs,
                    action=action_residual_out,
                    reward=reward,
                    done=done,
                    infos=info,
                )
            is_success = is_success | (reward == 0)
            obs = next_obs
            if reward_total is None:
                reward_total = reward
            else:
                reward_total += reward
            if all(is_success):
                break
        success_flag = reward_total > -max_steps
        print(f"Success flag: {success_flag}")
        success.append(np.mean(success_flag))
    if log_data:
        model.replay_buffer.final_offline_step()
    if collect_base_actions:
        return np.mean(success), np.concatenate(base_actions, axis=0)
    return np.mean(success)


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
