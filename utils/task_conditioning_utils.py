"""Eval-time task conditioning aligned with data4robotics training."""

import glob
import os
from typing import Any, Dict, Optional

import numpy as np
import torch
import yaml

from data4robotics.task_conditioning import TaskConditioningEncoder, task_conditioning_dim

DEFAULT_LANGUAGE_EMBEDDING_PATH = (
    "/home/raymond112514/DSRL/libero_commands_bert_embeddings.pkl"
)


def libero_task_name_for_buffer(libero_task) -> str:
    """Robobuf task_name (HDF5 basename), matching convert_libero90_to_robobuf.py."""
    return f"{libero_task.name}_demo.hdf5"


def resolve_checkpoint_task_config(
    agent_path: str, agent_config: Dict[str, Any]
) -> Dict[str, Any]:
    """
    Resolve task-conditioning flags for eval.

    Root agent_config.yaml can be stale (saved at step 0). Prefer exp_config and
    the latest wandb_*/agent_config.yaml snapshot when they disagree.
    """
    task_conditioning = bool(agent_config.get("task_conditioning", False))
    mode = agent_config.get("task_conditioning_mode") or "language"
    language_path = agent_config.get("language_embedding_path") or ""

    exp_path = os.path.join(agent_path, "exp_config.yaml")
    if os.path.exists(exp_path):
        with open(exp_path, "r") as f:
            exp = yaml.safe_load(f)
        params = exp.get("params", exp)
        if params.get("task_conditioning") is True:
            task_conditioning = True
            mode = params.get("task_conditioning_mode", mode)
        if not language_path:
            language_path = params.get("language_embedding_path", language_path)

    if not task_conditioning:
        wandb_configs = sorted(
            glob.glob(os.path.join(agent_path, "wandb_*/agent_config.yaml")),
            reverse=True,
        )
        for wb_path in wandb_configs:
            with open(wb_path, "r") as f:
                wb_cfg = yaml.safe_load(f)
            if wb_cfg.get("task_conditioning"):
                task_conditioning = True
                mode = wb_cfg.get("task_conditioning_mode", mode)
                language_path = wb_cfg.get("language_embedding_path") or language_path
                break

    if not language_path or not os.path.exists(language_path):
        if os.path.exists(DEFAULT_LANGUAGE_EMBEDDING_PATH):
            language_path = DEFAULT_LANGUAGE_EMBEDDING_PATH

    return {
        "task_conditioning": task_conditioning,
        "task_conditioning_mode": mode,
        "language_embedding_path": language_path,
    }


def build_eval_task_embedding(
    libero_task,
    task_conditioning: bool,
    task_conditioning_mode: str,
    language_embedding_path: Optional[str],
    num_env: int,
    device,
) -> Optional[torch.Tensor]:
    """Build per-env task tensor using the same encoder as training."""
    if not task_conditioning:
        return None

    encoder = TaskConditioningEncoder(
        mode=task_conditioning_mode,
        language_embedding_path=language_embedding_path,
    )
    task_name = libero_task_name_for_buffer(libero_task)
    vec = encoder.encode(task_name=task_name, lang=libero_task.language)
    tensor = torch.tensor(vec, dtype=torch.float32, device=device)
    return tensor.unsqueeze(0).repeat(num_env, 1)


def format_task_conditioning_log(
    task_conditioning: bool,
    task_conditioning_mode: Optional[str],
    task_embed: Optional[torch.Tensor],
    libero_task,
) -> str:
    if not task_conditioning:
        return "Task conditioning: disabled"
    dim = task_conditioning_dim(task_conditioning_mode)
    task_name = libero_task_name_for_buffer(libero_task)
    return (
        f"Task conditioning: enabled  mode={task_conditioning_mode}  dim={dim}  "
        f"task_name={task_name!r}  lang={libero_task.language!r}"
    )
