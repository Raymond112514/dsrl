import torch
import numpy as np
from gymnasium import spaces

from libero_wrapper import DiffusionPolicyEnvWrapper


class DiffusionPolicyBasisEnvWrapper(DiffusionPolicyEnvWrapper):
    def __init__(
        self,
        env,
        cfg=None,
        num_env=1,
        noise_state=False,
        standard_actions=False,
        action_mag=3,
        action_play_horizon=None,
        action_mode="standard",
        action_horizon=-1,
        task=-1,
        agent_path=None,
        proprio_obs=False,
        n_basis=8,
        basis_scale=1.0,
    ):
        self.n_basis = n_basis
        self.basis_scale = basis_scale
        self.basis_V = None
        super().__init__(
            env,
            cfg=cfg,
            num_env=num_env,
            noise_state=noise_state,
            standard_actions=standard_actions,
            action_mag=action_mag,
            action_play_horizon=action_play_horizon,
            action_mode=action_mode,
            action_horizon=action_horizon,
            task=task,
            agent_path=agent_path,
            proprio_obs=proprio_obs,
            residual_scale=basis_scale,
        )
        self.action_space = spaces.Box(
            low=-action_mag * np.ones(n_basis),
            high=action_mag * np.ones(n_basis),
            dtype=np.float32,
        )

    def set_basis(self, V):
        self.basis_V = np.asarray(V, dtype=np.float32)

    @staticmethod
    def _residual_to_base_ratio(scaled_residual, base_action):
        scaled = scaled_residual.reshape(scaled_residual.shape[0], -1)
        base = base_action.reshape(base_action.shape[0], -1)
        return (scaled.norm(dim=1) / (base.norm(dim=1) + 1e-8)).mean().item()

    def _record_residual_ratio(self, base_action, action_residual):
        if self.action_horizon > 1:
            residual = action_residual.view(-1, self.action_horizon, 7)
        else:
            residual = action_residual.unsqueeze(1) if action_residual.ndim == 1 else action_residual[:, None]
        scaled = self.basis_scale * residual
        self._last_residual_ratio = self._residual_to_base_ratio(scaled, base_action)

    def _inject_residual_ratio(self, infos):
        ratio = getattr(self, "_last_residual_ratio", None)
        if ratio is None:
            return infos
        if isinstance(infos, dict):
            infos["residual_to_base_ratio"] = ratio
            return infos
        for info in infos:
            info["residual_to_base_ratio"] = ratio
        return infos

    def _basis_to_residual(self, actions):
        actions = torch.as_tensor(actions, device=self.device, dtype=torch.float32)
        if actions.ndim == 1:
            actions = actions.unsqueeze(0)
        if self.basis_V is None:
            return torch.zeros(
                actions.shape[0],
                self.action_horizon * 7,
                device=self.device,
                dtype=torch.float32,
            )
        V = torch.as_tensor(self.basis_V, device=self.device, dtype=torch.float32)
        return actions @ V.T

    def step_async(self, actions):
        if not self.standard_actions:
            residual = self._basis_to_residual(actions)
            if self.last_diffusion_action is not None:
                self._record_residual_ratio(self.last_diffusion_action, residual)
            actions = residual.detach().cpu().numpy()
        super().step_async(actions)

    def step_wait(self):
        obs, rewards, dones, infos = super().step_wait()
        return obs, rewards, dones, self._inject_residual_ratio(infos)

    def step_rand(self, model=None):
        diffusion_noise = torch.randn(self.num_env, self.policy_ac_chunk, 7).to(device=self.device)
        action_diffusion = self.agent.diffuse_noise(
            diffusion_noise, self.imgs, self.proprio, imfeat=self.im_tokens, task=self.task_embed
        )
        if self.action_horizon < self.policy_ac_chunk:
            action_diffusion = action_diffusion[:, : self.action_horizon, :]
        self.last_diffusion_action = action_diffusion

        diffusion_action_flat = action_diffusion.view(action_diffusion.shape[0], -1)
        obs_with_diffusion = torch.cat([self.obs, diffusion_action_flat], dim=1)

        if model is not None:
            obs_with_diffusion_np = obs_with_diffusion.detach().cpu().numpy()
            action_z, _ = model.predict(obs_with_diffusion_np, deterministic=False)
            action_residual = self._basis_to_residual(action_z)
            action_residual_out = action_z
        else:
            action_z = np.zeros((self.num_env, self.n_basis), dtype=np.float32)
            action_residual = self._basis_to_residual(action_z)
            action_residual_out = action_z

        if self.action_horizon > 1:
            action_residual = action_residual.view(-1, self.action_horizon, 7)
        else:
            if len(action_residual.shape) == 1:
                action_residual = action_residual.unsqueeze(0)
            action_residual = action_residual[:, None]

        self._record_residual_ratio(
            action_diffusion, action_residual.reshape(action_diffusion.shape[0], -1)
        )
        final_action = action_diffusion + self.basis_scale * action_residual

        final_action_np = final_action.detach().cpu().numpy()
        if self.action_horizon == 1:
            final_action_np = final_action_np[:, 0]

        self.venv.step_async(final_action_np)
        obs, reward, done, info = self.venv.step_wait()
        info = self._inject_residual_ratio(info)
        obs, im_tokens = self.process_obs(obs)
        self.im_tokens = im_tokens

        reward = reward - 1
        self.obs = torch.tensor(obs, device=self.device, dtype=torch.float32)

        next_diffusion_noise = torch.randn(self.num_env, self.policy_ac_chunk, 7).to(device=self.device)
        next_action_diffusion = self.agent.diffuse_noise(
            next_diffusion_noise, self.imgs, self.proprio, imfeat=self.im_tokens, task=self.task_embed
        )
        if self.action_horizon < self.policy_ac_chunk:
            next_action_diffusion = next_action_diffusion[:, : self.action_horizon, :]
        self.last_diffusion_action = next_action_diffusion

        next_action_diffusion_flat = next_action_diffusion.view(next_action_diffusion.shape[0], -1)
        obs_out = torch.cat([self.obs, next_action_diffusion_flat], dim=1)

        if self.standard_actions:
            action_residual_out = final_action_np
        self.count += 1
        return obs_out.detach().cpu().numpy(), reward, done, info, action_residual_out
