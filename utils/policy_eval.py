"""Load dit-policy checkpoint and run obs -> action (eval preproc, matches test buffer)."""

from __future__ import annotations

import glob
import os
from typing import Optional

import numpy as np
import torch
import yaml
import hydra

from data4robotics import misc  # noqa: F401 — OmegaConf resolvers
from data4robotics.transforms import get_transform_by_name
from utils.task_conditioning_utils import (
    build_eval_task_embedding,
    resolve_checkpoint_task_config,
)


def _find_agent_config(checkpoint_dir: str) -> str:
    candidates = sorted(
        glob.glob(os.path.join(checkpoint_dir, "wandb_*/agent_config.yaml")),
        reverse=True,
    )
    if candidates:
        return candidates[0]
    path = os.path.join(checkpoint_dir, "agent_config.yaml")
    if not os.path.isfile(path):
        raise FileNotFoundError(f"No agent_config.yaml under {checkpoint_dir}")
    return path


def load_policy(
    checkpoint_dir: str,
    ckpt_name: str = "latest.ckpt",
    libero_task=None,
    device: str = "cuda:0",
    num_env: int = 1,
):
    """Instantiate agent and load weights. Returns (agent, transform, task_embed)."""
    agent_path = os.path.abspath(checkpoint_dir)
    cfg_path = _find_agent_config(agent_path)
    with open(cfg_path, "r") as f:
        agent_config = yaml.safe_load(f)

    tc = resolve_checkpoint_task_config(agent_path, agent_config)
    agent_config["task_conditioning"] = tc["task_conditioning"]
    agent_config["task_conditioning_mode"] = tc["task_conditioning_mode"]
    agent_config["language_embedding_path"] = tc["language_embedding_path"]

    agent = hydra.utils.instantiate(agent_config)
    ckpt_path = os.path.join(agent_path, ckpt_name)
    state = torch.load(ckpt_path, map_location="cpu")
    agent.load_state_dict(state["model"])
    agent = agent.to(device).eval()

    transform = get_transform_by_name("preproc", size=224)
    task_embed = None
    if libero_task is not None:
        task_embed = build_eval_task_embedding(
            libero_task,
            tc["task_conditioning"],
            tc["task_conditioning_mode"],
            tc["language_embedding_path"],
            num_env=num_env,
            device=device,
        )
    return agent, transform, task_embed


def proprio_from_obs(raw_obs: dict) -> np.ndarray:
    """9D robot_states: gripper(2) + ee_pos(3) + ee_quat(4), same as training buffer."""
    return np.concatenate(
        [
            np.asarray(raw_obs["robot0_gripper_qpos"], dtype=np.float32).reshape(-1),
            np.asarray(raw_obs["robot0_eef_pos"], dtype=np.float32).reshape(-1),
            np.asarray(raw_obs["robot0_eef_quat"], dtype=np.float32).reshape(-1),
        ],
        axis=0,
    )


def _cam_tensor(rgb_hwc: np.ndarray, transform, device: str) -> torch.Tensor:
    t = torch.from_numpy(rgb_hwc).float().permute(2, 0, 1) / 255.0
    return transform(t).unsqueeze(0).to(device)


def _batch_obs_tensors(raw_obs_list, transform, device: str):
    cam0 = torch.cat(
        [_cam_tensor(o["agentview_image"], transform, device) for o in raw_obs_list], dim=0
    )
    cam1 = torch.cat(
        [_cam_tensor(o["robot0_eye_in_hand_image"], transform, device) for o in raw_obs_list],
        dim=0,
    )
    proprio = torch.stack(
        [torch.from_numpy(proprio_from_obs(o)) for o in raw_obs_list], dim=0
    ).float().to(device)
    return {"cam0": cam0, "cam1": cam1}, proprio


def predict_actions(
    agent,
    transform,
    raw_obs: dict,
    task_embed: Optional[torch.Tensor] = None,
    device: str = "cuda:0",
) -> np.ndarray:
    """Raw Libero obs dict -> (ac_chunk, 7) actions in [-1, 1]."""
    return predict_actions_batch(agent, transform, [raw_obs], task_embed, device)[0]


def predict_actions_batch(
    agent,
    transform,
    raw_obs_list,
    task_embed: Optional[torch.Tensor] = None,
    device: str = "cuda:0",
) -> np.ndarray:
    """List of raw Libero obs dicts -> (B, ac_chunk, 7) actions."""
    B = len(raw_obs_list)
    if task_embed is not None and task_embed.shape[0] != B:
        if task_embed.shape[0] == 1:
            task_embed = task_embed.repeat(B, 1)
        else:
            task_embed = task_embed[:B]
    imgs, proprio = _batch_obs_tensors(raw_obs_list, transform, device)
    with torch.no_grad():
        actions = agent.get_actions(imgs, proprio, task=task_embed)
    return actions.detach().cpu().numpy().astype(np.float32)
