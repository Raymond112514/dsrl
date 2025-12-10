import os
if 'SLURM_STEP_GPUS' in os.environ:
    os.environ['EGL_DEVICE_ID'] = '0'
    os.environ['MUJOCO_EGL_DEVICE_ID'] = '0'
os.environ["D4RL_SUPPRESS_IMPORT_ERROR"] = "1"

import warnings
warnings.filterwarnings("ignore")

import pickle
import argparse
import random
import torch
import numpy as np
import wandb

from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import SubprocVecEnv

from libero_wrapper import LiberoGymEnvWrapper, DiffusionPolicyEnvWrapper

import robomimic.utils.obs_utils as ObsUtils
from libero.libero.benchmark import get_benchmark
from libero.libero.envs import OffScreenRenderEnv
from libero.libero import get_libero_path

# ----------------------- utils -----------------------

def print_green(text):
    print(f'\033[92m{text}\033[0m')

def collect_rollouts(env, num_rollouts, max_steps, q_func=None):
    """
    Runs `num_rollouts` vectorized episodes. Each rollout advances all envs in the VecEnv.
    Returns the mean success across all envs and all rollouts.
    """
    successes = []
    for i in range(num_rollouts):
        print(i)
        obs, info = env.reset()
        reward_total = None
        is_success = np.zeros(env.num_envs, dtype=bool)
        for _ in range(max_steps):
            # Assuming env.step_rand(q_func) advances all envs and returns:
            # next_obs (N, ...), reward (N,), done (N,), info (list/dict), action_diffusion (N, H, A)
            next_obs, reward, done, info, _ = env.step_rand(q_func)
            is_success = is_success | (reward == 0)  # task success signal as in original code
            if reward_total is None:
                reward_total = reward
            else:
                reward_total += reward
        # original success proxy: success if total reward > -max_steps
        successes.append(np.mean(reward_total > -max_steps))
    return float(np.mean(successes))

# ----------------------- main -----------------------

def main(args):
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    if args.use_wandb:
        wandb.init(
            project=args.wandb_project,
            name=args.name,
            group=args.wandb_group,
            monitor_gym=True,
            save_code=True,
            config=vars(args),
        )

    # Load Libero config
    with open('libero_cfg', 'rb') as f:
        cfg = pickle.load(f)
    cfg.folder = get_libero_path("datasets")
    cfg.bddl_folder = get_libero_path("bddl_files")
    cfg.init_states_folder = get_libero_path("init_states")
    cfg.only_train_history = False
    cfg.device = 'cuda:0'

    # Benchmark/task + obs setup
    benchmark = get_benchmark(f"libero_{args.suite}")(cfg.data.task_order_index)
    obs_modality = cfg.data.obs.modality
    ObsUtils.initialize_obs_utils_with_obs_specs({"obs": obs_modality})
    task = benchmark.get_task(args.task_id)

    # Env args
    env_arg = {
        "bddl_file_name": os.path.join(
            cfg.bddl_folder, task.problem_folder, task.bddl_file
        ),
        "camera_heights": cfg.data.img_h,
        "camera_widths": cfg.data.img_w,
        "render_gpu_device_id": 0,
    }

    # (Optionally) fixed init states (kept as in original; set to None to disable)
    init_states = None

    def make_env():
        env = OffScreenRenderEnv(**env_arg)
        env.render_mode = None
        wrapper = LiberoGymEnvWrapper(env, init_states=init_states, action_mag=args.action_magnitude)
        return wrapper

    num_env = 4
    vec_env = make_vec_env(make_env, n_envs=num_env, vec_env_cls=SubprocVecEnv)
    vec_env = DiffusionPolicyEnvWrapper(
        vec_env,
        cfg=cfg,
        num_env=num_env,
        noise_state=args.noise_state,
        standard_actions=args.standard_actions,
        action_mag=args.action_magnitude,
        action_mode=args.action_mode,
        action_horizon=args.action_horizon,
        task=task,
        agent_path=args.agent_path,
    )
    vec_env.seed(args.seed + 1)
    print_green("loaded env")

    # Exactly 100 trajectories total: 25 vectorized rollouts × 4 envs
    MAX_STEPS = int(300 / args.action_horizon)
    num_eval_vector_rollouts = 25  # 25 * 4 envs = 100 trajectories

    success_rate = collect_rollouts(vec_env, num_eval_vector_rollouts, MAX_STEPS, q_func=None)
    print_green(f"Eval success rate over 100 trajectories: {success_rate:.4f}")

    if args.use_wandb:
        wandb.log({"eval/success_rate": success_rate}, step=0)
        wandb.finish()

def parse_args():
    parser = argparse.ArgumentParser(description="Libero Guidance Evaluation (Eval-only)")
    parser.add_argument("--name", type=str, default="libero_guidance_eval_only")
    parser.add_argument("--use_wandb", action="store_true")
    parser.add_argument("--wandb_project", type=str, default="post_iclr_eval")
    parser.add_argument("--wandb_group", type=str, default="guidance-eval")

    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--task_id", type=int, default=8)

    parser.add_argument("--noise_state", action="store_true")
    parser.add_argument("--standard_actions", action="store_true")
    parser.add_argument("--action_magnitude", type=int, default=2)
    parser.add_argument("--action_mode", type=str, default="standard")
    parser.add_argument("--action_horizon", type=int, default=4)
    parser.add_argument("--suite", type=str, default="goal")
    parser.add_argument("--agent_path", type=str, default="")
    return parser.parse_args()

if __name__ == "__main__":
    args = parse_args()
    main(args)

