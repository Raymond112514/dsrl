import os
import json
import hashlib
import random
import numpy as np
import torch
import wandb
import torch
import torch as _torch  

def compute_run_hash(args):
    args_dict = dict(vars(args))
    serialized = json.dumps(args_dict, sort_keys=True, default=str)
    return hashlib.sha1(serialized.encode("utf-8")).hexdigest()[:12]

def get_run_dir(args):
    run_hash = compute_run_hash(args)
    run_dir = os.path.join(args.checkpoint_root, f"{args.name}-{run_hash}")
    return run_dir, run_hash

def read_metadata(run_dir):
    meta_path = os.path.join(run_dir, "metadata.json")
    if os.path.exists(meta_path):
        try:
            with open(meta_path, "r") as f:
                return json.load(f)
        except Exception:
            return {}
    return {}

def write_metadata(run_dir, updates):
    meta = read_metadata(run_dir)
    meta.update(updates or {})
    os.makedirs(run_dir, exist_ok=True)
    target_path = os.path.join(run_dir, "metadata.json")
    tmp_path = target_path + ".tmp"
    with open(tmp_path, "w") as f:
        json.dump(meta, f, indent=2, sort_keys=True, default=str)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp_path, target_path)
    try:
        dir_fd = os.open(run_dir, os.O_DIRECTORY)
        try:
            os.fsync(dir_fd)
        finally:
            os.close(dir_fd)
    except Exception:
        pass

def _get_rng_state():
    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
        "torch_cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
    }

def _set_rng_state(state):
    if state is None:
        return
    try:
        if "python" in state and state["python"] is not None:
            random.setstate(state["python"])
        if "numpy" in state and state["numpy"] is not None:
            np.random.set_state(state["numpy"])
        if "torch" in state and state["torch"] is not None:
            torch.set_rng_state(state["torch"])
        if "torch_cuda" in state and state["torch_cuda"] is not None and torch.cuda.is_available():
            torch.cuda.set_rng_state_all(state["torch_cuda"])
    except Exception as exc:
        print(f"Warning: failed to restore RNG state: {exc}")

def _get_current_wandb_step(default_value=None):
    try:
        if wandb.run is not None:
            step_val = getattr(wandb.run, "step", None)
            if step_val is not None:
                return int(step_val)
    except Exception:
        pass
    return default_value

def print_green(text):
    print(f'\033[92m{text}\033[0m')

def save_checkpoint(run_dir, run_hash, step, q_network, v_network, q_optimizer, v_optimizer, replay_buffer, trainer, args):
    os.makedirs(run_dir, exist_ok=True)
    prev = read_metadata(run_dir)
    try:
        wandb_run_id = prev.get("wandb_run_id") or (wandb.run.id if wandb.run is not None else None)
    except Exception:
        wandb_run_id = prev.get("wandb_run_id")
    wandb_last_step = _get_current_wandb_step(default_value=int(getattr(trainer, "total_it", step) or step))
    metadata_updates = {}
    if wandb_run_id is not None:
        metadata_updates["wandb_run_id"] = wandb_run_id
    if wandb_last_step is not None:
        metadata_updates["wandb_last_step"] = int(wandb_last_step)
    if metadata_updates:
        write_metadata(run_dir, metadata_updates)
    start_initial_rollouts_meta = read_metadata(run_dir).get("start_initial_rollouts")
    ckpt = {
        "step": step,
        "trainer_total_it": (getattr(trainer, "total_it", None) if trainer is not None else None),
        "q_network": (q_network.state_dict() if q_network is not None else None),
        "q_target": (
            trainer.q_target.state_dict()
            if (trainer is not None and getattr(trainer, "q_target", None) is not None)
            else None
        ),
        "v_network": (v_network.state_dict() if v_network is not None else None),
        "q_optimizer": (q_optimizer.state_dict() if q_optimizer is not None else None),
        "v_optimizer": (v_optimizer.state_dict() if v_optimizer is not None else None),
        "replay_buffer": replay_buffer,
        "rng_state": _get_rng_state(),
        "wandb_last_step": wandb_last_step,
        "start_initial_rollouts": start_initial_rollouts_meta,
    }
    ckpt_path = os.path.join(run_dir, "checkpoint.pt")
    tmp_ckpt_path = ckpt_path + ".tmp"
    with open(tmp_ckpt_path, "wb") as f:
        torch.save(ckpt, f)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp_ckpt_path, ckpt_path)
    try:
        dir_fd = os.open(run_dir, os.O_DIRECTORY)
        try:
            os.fsync(dir_fd)
        finally:
            os.close(dir_fd)
    except Exception:
        pass
    print_green(f"Saved checkpoint at step {step} to {run_dir}")

def load_checkpoint(run_dir):
    ckpt_path = os.path.join(run_dir, "checkpoint.pt")
    print_green(f"Loading checkpoint from {ckpt_path}")
    if not os.path.exists(ckpt_path):
        return None
    ckpt = torch.load(ckpt_path, map_location="cpu")
    return ckpt
