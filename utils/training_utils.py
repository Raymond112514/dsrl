import numpy as np
import torch


def collect_rollouts(model, env, num_rollouts, max_steps, log_data=False):
    success = []
    for i in range(num_rollouts):
        print(f"Rollout {i}")
        obs = env.reset()
        reward_total = None
        is_success = np.zeros(env.num_envs, dtype=bool)
        for _ in range(max_steps):
            next_obs, reward, done, info, action_residual_out = env.step_rand(model=None)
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
