import numpy as np
import torch
import os
import pickle
import tempfile
import hashlib
import json

def collect_rollouts(model, env, num_rollouts, max_steps, log_data=False):
    success = []
    success_transitions = []
    failed_transitions = []
    for i in range(num_rollouts):
        print(f"Rollout {i}")
        obs = env.reset()
        trajectory = [[] for _ in range(env.num_envs)]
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
            for k in range(env.num_envs):
                if not is_success[k]:
                    transition = dict(obs=obs[k], action=action_residual_out[k], reward=reward[k], next_obs=next_obs[k], done=done[k])
                    trajectory[k].append(transition)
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
        for k in range(env.num_envs):
            if success_flag[k]:
                success_transitions.extend(trajectory[k])
            else:
                failed_transitions.extend(trajectory[k])
        success.append(np.mean(success_flag))
    if log_data:
        model.replay_buffer.final_offline_step()
    return np.mean(success), success_transitions, failed_transitions

def collect_rollouts_with_trajectory(model, env, num_rollouts, max_steps, log_data=False):
    success = []
    trajectories = []
    for i in range(num_rollouts):
        print(f"Rollout {i}")
        obs = env.reset()
        trajectory = [[] for _ in range(env.num_envs)]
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
            for k in range(env.num_envs):
                if not is_success[k]:
                    transition = dict(obs=obs[k], action=action_residual_out[k], reward=reward[k], next_obs=next_obs[k], done=done[k])
                    trajectory[k].append(transition)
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
        for k in range(env.num_envs):
            trajectories.append(list(trajectory[k]))
        success.append(np.mean(success_flag))
    if log_data:
        model.replay_buffer.final_offline_step()
    return np.mean(success), trajectories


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

def get_checkpoint_dir(args):
    hyperparams = {
        "task_id": args.task_id,
        "agent_path": args.agent_path,
        "utd": args.utd,
        "lr": args.lr,
        "residual_scale": args.residual_scale,
        "shaping_type": args.shaping_type,
        "function_type": args.function_type,
        "reward_scale": args.reward_scale,
        "retention_rate": args.retention_rate,
        "kde_bandwidth": args.kde_bandwidth
    }
    hyperparams_str = json.dumps(hyperparams, sort_keys=True)
    config_hash = hashlib.md5(hyperparams_str.encode()).hexdigest()[:16]
    checkpoint_dir = f"task{args.task_id}_config{config_hash}"
    return checkpoint_dir

def atomic_save_pickle(obj, filepath):
    dirname = os.path.dirname(filepath)
    if dirname:
        os.makedirs(dirname, exist_ok=True)
    tmp_fd, tmp_path = tempfile.mkstemp(dir=dirname, suffix='.tmp')
    try:
        with os.fdopen(tmp_fd, 'wb') as f:
            pickle.dump(obj, f)
        os.replace(tmp_path, filepath)
    except Exception:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)
        raise

def atomic_save_replay_buffer(model, filepath):
    dirname = os.path.dirname(filepath)
    if dirname:
        os.makedirs(dirname, exist_ok=True)
    tmp_path = filepath + '.tmp'
    try:
        model.save_replay_buffer(tmp_path)
        os.replace(tmp_path, filepath)
    except Exception:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)
        raise

def save_checkpoint(checkpoint_dir, model, classifier=None, label_buffer=None, use_wandb=False):
    import pathlib
    import wandb
    
    pathlib.Path(checkpoint_dir).mkdir(parents=True, exist_ok=True)
    model.save(os.path.join(checkpoint_dir, "sac_model"), exclude=["classifier", "label_buffer"])
    atomic_save_replay_buffer(model, os.path.join(checkpoint_dir, "replay_buffer.pkl"))
    
    if classifier is not None:
        classifier.save(os.path.join(checkpoint_dir, "classifier.pth"))
    if label_buffer is not None:
        label_buffer.save(os.path.join(checkpoint_dir, "label_buffer.npz"))
    
    training_state = {
        "num_timesteps": model.num_timesteps,
        "_n_updates": model._n_updates,
        "_episode_num": model._episode_num,
        "start_time": model.start_time,
        "_num_timesteps_at_start": model._num_timesteps_at_start,
    }
    if use_wandb and wandb.run is not None:
        training_state["wandb_run_id"] = wandb.run.id
    
    atomic_save_pickle(training_state, os.path.join(checkpoint_dir, "training_state.pkl"))


