import numpy as np
import torch
import os
import pickle
import tempfile
import hashlib
import json

def get_checkpoint_dir(args):
    hyperparams = {
        "task_id": args.task_id,
        "agent_path": args.agent_path,
        "utd": args.utd,
        "lr": args.lr,
        "reward_scale": args.reward_scale,
        "action_horizon": args.action_horizon,
        "action_magnitude": args.action_magnitude,
        "function_type": args.function_type,
        "balanced": args.balanced
    }
    hyperparams_str = json.dumps(hyperparams, sort_keys=True)
    config_hash = hashlib.md5(hyperparams_str.encode()).hexdigest()[:16]
    checkpoint_dir = f"task{args.task_id}_shaped_config{config_hash}"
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


