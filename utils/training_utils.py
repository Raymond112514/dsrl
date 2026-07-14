import os

import cv2
import numpy as np
import torch
import wandb
from stable_baselines3.common.callbacks import BaseCallback


def _mc_returns(rewards, gamma):
    mc = np.zeros(len(rewards), dtype=np.float64)
    ret = 0.0
    for t in range(len(rewards) - 1, -1, -1):
        ret = rewards[t] + gamma * ret
        mc[t] = ret
    return mc


def capture_background_frame(cfg, task, scale=2):
    from libero.libero.envs import OffScreenRenderEnv

    base_res = int(cfg.data.img_h)
    hi_res = base_res * scale
    env = OffScreenRenderEnv(
        bddl_file_name=os.path.join(cfg.bddl_folder, task.problem_folder, task.bddl_file),
        camera_heights=hi_res,
        camera_widths=hi_res,
        render_gpu_device_id=0,
    )
    obs = env.reset()
    frame = np.asarray(obs['agentview_image'], dtype=np.uint8).copy()
    env.close()
    return frame, base_res


def trim_trajectory(traj):
    traj = np.asarray(traj, dtype=np.float32)
    return traj[:-1] if len(traj) > 1 else traj


def _split_trajectory_item(item):
    if isinstance(item, dict):
        return np.asarray(item.get("points", []), dtype=np.float32), bool(item.get("success", False))
    return np.asarray(item, dtype=np.float32), False


def _prepare_trajectory_render(background, trajectories, scale=2):
    base = cv2.cvtColor(background, cv2.COLOR_RGB2BGR)
    parsed = []
    for item in trajectories:
        traj, success = _split_trajectory_item(item)
        traj = trim_trajectory(traj)
        if len(traj) < 2:
            continue
        pts_xy = (traj * scale).astype(np.int32)
        pts_xy[:, 0] = np.clip(pts_xy[:, 0], 0, base.shape[1] - 1)
        pts_xy[:, 1] = np.clip(pts_xy[:, 1], 0, base.shape[0] - 1)
        parsed.append((pts_xy, success))
    return base, parsed


def _collect_trajectory_points(trajectories, scale=2):
    points = []
    for item in trajectories:
        traj, _ = _split_trajectory_item(item)
        traj = trim_trajectory(traj)
        if len(traj) == 0:
            continue
        points.append(traj * scale)
    if not points:
        return np.zeros((0, 2), dtype=np.float32)
    return np.concatenate(points, axis=0).astype(np.float32)


def _gaussian_heatmap(H, W, points, sigma):
    heat = np.zeros((H, W), dtype=np.float32)
    if len(points) == 0:
        return heat
    radius = int(3 * sigma)
    ax = np.arange(-radius, radius + 1, dtype=np.float32)
    xx, yy = np.meshgrid(ax, ax)
    kernel = np.exp(-(xx ** 2 + yy ** 2) / (2 * sigma * sigma)).astype(np.float32)
    for x, y in points:
        cx = int(round(x))
        cy = int(round(y))
        if cx < -radius or cy < -radius or cx >= W + radius or cy >= H + radius:
            continue
        x1 = max(0, cx - radius)
        y1 = max(0, cy - radius)
        x2 = min(W, cx + radius + 1)
        y2 = min(H, cy + radius + 1)
        kx1 = x1 - (cx - radius)
        ky1 = y1 - (cy - radius)
        kx2 = kx1 + (x2 - x1)
        ky2 = ky1 + (y2 - y1)
        heat[y1:y2, x1:x2] += kernel[ky1:ky2, kx1:kx2]
    return heat


def draw_trajectories(background, trajectories, scale=2, line_thickness=1):
    img, parsed = _prepare_trajectory_render(background, trajectories, scale=scale)
    for pts_xy, success in parsed:
        color = (0, 180, 0) if success else (128, 128, 128)
        cv2.polylines(
            img,
            [pts_xy.reshape(-1, 1, 2)],
            False,
            color,
            thickness=line_thickness,
            lineType=cv2.LINE_AA,
        )
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    return np.flipud(img)


def draw_heatmap_overlay(background, trajectories, scale=2, sigma=4.0, alpha=0.5):
    img = cv2.cvtColor(background, cv2.COLOR_RGB2BGR)
    H, W = img.shape[:2]
    points = _collect_trajectory_points(trajectories, scale=scale)
    if len(points) > 0:
        heat = _gaussian_heatmap(H, W, points, sigma=sigma)
        heat = np.log1p(heat)
        heat = heat / (heat.max() + 1e-8)
        heat_uint8 = (255.0 * heat).astype(np.uint8)
        heat_color = cv2.applyColorMap(heat_uint8, cv2.COLORMAP_MAGMA)
        img = cv2.addWeighted(img, 1.0 - alpha, heat_color, alpha, 0)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    return np.flipud(img)


def save_trajectory_plots(
    background,
    trajectories,
    trajectory_path,
    heatmap_path,
    scale=2,
    line_thickness=1,
):
    traj_img = draw_trajectories(
        background, trajectories, scale=scale, line_thickness=line_thickness
    )
    heatmap_img = draw_heatmap_overlay(background, trajectories, scale=scale)
    cv2.imwrite(trajectory_path, cv2.cvtColor(traj_img, cv2.COLOR_RGB2BGR))
    cv2.imwrite(heatmap_path, cv2.cvtColor(heatmap_img, cv2.COLOR_RGB2BGR))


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
        background_frame=None,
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
        self._eval_counter = 0
        self.background_frame = background_frame
        self.train_trajectories = []
        self._active_trajs = None
        self._ran_initial_eval = False

    def _wandb_step(self, step=None):
        if step is None:
            step = self._eval_counter
        if self.use_wandb and wandb.run is not None and wandb.run.step is not None:
            step = max(int(step), int(wandb.run.step))
        return step

    def _on_training_start(self) -> None:
        if self.eval_episodes > 0 and not self._ran_initial_eval:
            self.evaluate(self.model, deterministic=False)
            self._ran_initial_eval = True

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
        done_success = self.episode_ever_success.copy()
        self.success_count += np.sum(dones)
        self.success_rate += np.sum(self.episode_ever_success & dones)
        self.episode_ever_success[dones] = False

        if self.background_frame is not None and hasattr(self.training_env, 'get_gripper_pos'):
            pixels = np.asarray(self.training_env.get_gripper_pos(), dtype=np.float32)
            if pixels.ndim == 1:
                pixels = pixels[None]
            if self._active_trajs is None:
                self._active_trajs = [[] for _ in range(pixels.shape[0])]
            for i in range(pixels.shape[0]):
                self._active_trajs[i].append(pixels[i].copy())
            for i, done in enumerate(dones):
                if done and self._active_trajs[i]:
                    self.train_trajectories.append(
                        {
                            "points": np.asarray(self._active_trajs[i], dtype=np.float32),
                            "success": bool(done_success[i]),
                        }
                    )
                    self._active_trajs[i] = []

        rew = rewards + np.ones_like(rewards)
        self.episode_rewards.append(np.mean(rew))
        self._eval_counter += 4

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
                wandb.log(log_dict, step=self._wandb_step())
            self.episode_rewards = []
            self.episode_lengths = []
            self.success_rate = 0
            self.success_count = 0
            self.residual_to_base_ratios = []

        if self._eval_counter % self.eval_interval == 0:
            self.evaluate(self.locals['self'], deterministic=False)
        return True

    def evaluate(self, agent, deterministic=False):
        if self.eval_episodes <= 0:
            return
        with torch.no_grad():
            success = []
            all_obs, all_actions, all_mc = [], [], []
            gamma = agent.gamma
            for _ in range(self.eval_episodes):
                obs = self.logging_env.reset()
                n_envs = obs.shape[0]
                ep_obs = [[] for _ in range(n_envs)]
                ep_actions = [[] for _ in range(n_envs)]
                ep_rewards = [[] for _ in range(n_envs)]
                success_i = np.zeros(n_envs)
                for _ in range(self.max_steps):
                    action, _ = agent.predict(obs, deterministic=deterministic)
                    scaled_action = agent.policy.scale_action(action)
                    for i in range(n_envs):
                        ep_obs[i].append(obs[i])
                        ep_actions[i].append(scaled_action[i])
                    obs, reward, done, info = self.logging_env.step(action)
                    for i in range(n_envs):
                        ep_rewards[i].append(reward[i])
                    success_i[reward >= 0] = 1
                success.extend(success_i)
                for i in range(n_envs):
                    all_mc.extend(_mc_returns(ep_rewards[i], gamma))
                    all_obs.extend(ep_obs[i])
                    all_actions.extend(ep_actions[i])

            success_rate = np.mean(success)
            if self.use_wandb:
                key = "eval/success_rate_deterministic" if deterministic else "eval/success_rate"
                log_dict = {key: success_rate}
                if all_obs:
                    obs_t, _ = agent.policy.obs_to_tensor(np.asarray(all_obs))
                    act_t = torch.as_tensor(
                        np.asarray(all_actions), device=agent.device, dtype=torch.float32
                    )
                    q = torch.cat(agent.critic(obs_t, act_t), dim=1).min(dim=1).values.cpu().numpy()
                    mc = np.asarray(all_mc)
                    log_dict["eval_stats/abs_difference"] = float(np.mean(np.abs(q - mc)))
                    if len(q) > 1 and np.std(q) > 0 and np.std(mc) > 0:
                        log_dict["eval_stats/correlation"] = float(np.corrcoef(q, mc)[0, 1])
                    else:
                        log_dict["eval_stats/correlation"] = float("nan")
                if self.background_frame is not None:
                    traj_img = draw_trajectories(self.background_frame, self.train_trajectories)
                    heatmap_img = draw_heatmap_overlay(
                        self.background_frame, self.train_trajectories
                    )
                    log_dict["eval/train_trajectories"] = wandb.Image(traj_img)
                    log_dict["eval/train_trajectory_heatmap"] = wandb.Image(heatmap_img)
                    self.train_trajectories = []
                wandb.log(log_dict, step=self._wandb_step())


def collect_trajectory_rollouts(env, model, num_rollouts, max_steps):
    trajectories = []
    for i in range(num_rollouts):
        print(f"Rollout {i}")
        env.reset()
        traj = []
        is_success = np.zeros(env.num_envs, dtype=bool)
        for _ in range(max_steps):
            if hasattr(env, 'get_gripper_pos'):
                pixels = np.asarray(env.get_gripper_pos(), dtype=np.float32)
                point = pixels if pixels.ndim == 1 else pixels[0]
                traj.append(point.copy())
            _, reward, _, _, _ = env.step_rand(model=model)
            is_success = is_success | (reward == 0)
            if all(is_success):
                break
        if traj:
            trajectories.append(
                {"points": np.asarray(traj, dtype=np.float32), "success": bool(is_success[0])}
            )
    return trajectories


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
