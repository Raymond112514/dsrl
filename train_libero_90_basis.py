import os
if 'SLURM_STEP_GPUS' in os.environ:
    os.environ['EGL_DEVICE_ID'] = os.environ['SLURM_STEP_GPUS']
    os.environ['MUJOCO_EGL_DEVICE_ID'] = "0"

import torch
import argparse
import pickle
import numpy as np

import sys

REPO_ROOT = os.path.dirname(os.path.abspath(__file__))
DEFAULT_AGENT_PATH = os.path.join(
    os.path.dirname(REPO_ROOT),
    "DSRL",
    "checkpoints",
    "libero90_all_seed3",
    "libero90_25traj_base_act4",
)
DEFAULT_TENSORBOARD_LOG = os.path.join(REPO_ROOT, "logs", "sac_libero")
sys.path.insert(0, os.path.join(REPO_ROOT, "stable-baselines3"))
sys.path.insert(1, REPO_ROOT)
sys.path.append(os.path.join(REPO_ROOT, "utils"))

from stable_baselines3 import SAC
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import SubprocVecEnv
import wandb
from libero.libero.benchmark import get_benchmark
import robomimic.utils.obs_utils as ObsUtils
from libero.libero.envs import OffScreenRenderEnv
from libero.libero import get_libero_path
from libero_wrapper import LiberoGymEnvWrapper
from libero_wrapper_basis import DiffusionPolicyBasisEnvWrapper
from training_utils import collect_rollouts, init_zero_residual_weights, CustomWandbCallback, capture_background_frame
from action_eigenspace import (
    fit_action_basis,
    load_action_basis,
    make_random_basis,
    resolve_offline_basis_path,
)

MAX_STEPS = 300 / 4
DEFAULT_OFFLINE_BASIS_PATH = os.path.join(
    os.path.dirname(REPO_ROOT),
    "dimension",
    "output",
    "demo_eigenspace",
    "libero_90_k4.npz",
)
DEFAULT_OFFLINE_BASIS_DIR = os.path.join(
    os.path.dirname(REPO_ROOT),
    "dimension",
    "output",
    "demo_eigenspace",
)


def build_env(cfg, task, num_env, args):
    env_arg = {
        "bddl_file_name": os.path.join(
            cfg.bddl_folder, task.problem_folder, task.bddl_file
        ),
        "camera_heights": cfg.data.img_h,
        "camera_widths": cfg.data.img_w,
        "render_gpu_device_id": 0,
    }

    def make_env():
        env = OffScreenRenderEnv(**env_arg)
        return LiberoGymEnvWrapper(env, init_states=None, action_mag=args.action_magnitude)

    env = make_vec_env(make_env, n_envs=num_env, vec_env_cls=SubprocVecEnv)
    return DiffusionPolicyBasisEnvWrapper(
        env,
        cfg=cfg,
        num_env=num_env,
        noise_state=args.noise_state,
        standard_actions=args.standard_actions,
        action_mag=args.action_magnitude,
        action_mode=args.action_mode,
        action_horizon=args.action_horizon,
        task=task,
        agent_path=args.agent_path,
        n_basis=args.n_basis,
        basis_scale=args.basis_scale,
    )


def build_model(env, args, device):
    if args.activation == 'tanh':
        activation_fn = torch.nn.Tanh
    elif args.activation == 'relu':
        activation_fn = torch.nn.ReLU
    elif args.activation == 'silu':
        activation_fn = torch.nn.SiLU
    else:
        raise ValueError(f"Unsupported activation: {args.activation}")

    post_linear_modules = None
    if args.use_layer_norm > 0:
        post_linear_modules = [torch.nn.LayerNorm for _ in range(args.use_layer_norm)]

    policy_kwargs = dict(
        net_arch=dict(pi=args.net_arch, qf=args.net_arch),
        activation_fn=activation_fn,
        log_std_init=-4.0,
        post_linear_modules=post_linear_modules,
        n_critics=args.n_critics,
        standard_gauss_init=args.standard_gauss_init,
    )
    replay_buffer_kwargs = dict(offline_mix_ratio=args.offline_mix_ratio)
    train_freq = (args.train_freq, "episode") if args.ep_train_freq else args.train_freq

    model = SAC(
        "MlpPolicy",
        env,
        learning_rate=args.lr,
        buffer_size=4_000_000,
        learning_starts=1,
        batch_size=args.batch_size,
        tau=args.tau,
        gamma=args.discount,
        train_freq=train_freq,
        gradient_steps=args.utd,
        action_noise=None,
        optimize_memory_usage=False,
        ent_coef="auto" if args.ent_coef == -1 else args.ent_coef,
        target_update_interval=1,
        target_entropy="auto" if args.target_ent == -1 else args.target_ent,
        use_sde=False,
        sde_sample_freq=-1,
        tensorboard_log=args.tensorboard_log,
        verbose=1,
        policy_kwargs=policy_kwargs,
        replay_buffer_kwargs=replay_buffer_kwargs,
        device=device,
    )
    return init_zero_residual_weights(model)


def main(args):
    if args.use_wandb:
        wandb.init(
            project="libero_residual",
            name=args.name or None,
            monitor_gym=True,
            group=args.group,
            save_code=True,
            config=vars(args),
        )

    with open('libero_cfg', 'rb') as f:
        cfg = pickle.load(f)
    cfg.folder = get_libero_path("datasets")
    cfg.bddl_folder = get_libero_path("bddl_files")
    cfg.init_states_folder = get_libero_path("init_states")
    cfg.only_train_history = False
    cfg.device = 'cuda:0'

    benchmark = get_benchmark('libero_90')(cfg.data.task_order_index)
    ObsUtils.initialize_obs_utils_with_obs_specs({"obs": cfg.data.obs.modality})
    task = benchmark.get_task(args.task_id)

    env = build_env(cfg, task, args.num_env, args)
    eval_env = build_env(cfg, task, 5, args)
    max_steps = int(MAX_STEPS)

    model = build_model(env, args, cfg.device)

    if args.init_rollouts <= 0:
        raise ValueError("init_rollouts must be > 0 to seed the replay buffer")

    action_dim = args.action_horizon * 7
    basis_source = args.basis_source
    if basis_source == "auto":
        use_offline = (
            args.use_offline_basis or args.offline_basis_path or args.offline_basis_dir
        )
        basis_source = "offline" if use_offline else "rollout"

    if basis_source == "offline":
        if args.offline_basis_path:
            basis_path = args.offline_basis_path
        elif args.offline_basis_dir:
            basis_path = resolve_offline_basis_path(
                args.offline_basis_dir,
                args.action_horizon,
            )
        elif args.use_offline_basis:
            basis_path = DEFAULT_OFFLINE_BASIS_PATH
        else:
            raise ValueError(
                "--basis-source offline requires --use_offline_basis, "
                "--offline_basis_path, or --offline_basis_dir"
            )
        V, explained_ratio = load_action_basis(basis_path, n_basis=args.n_basis)
        if V.shape[0] != action_dim:
            raise ValueError(
                f"Offline basis feature dim {V.shape[0]} != "
                f"action_horizon * 7 ({action_dim})"
            )
        print(f"Loaded offline basis from {basis_path} (shape {V.shape})")
        env.set_basis(V)
        eval_env.set_basis(V)
        init_success_rate = collect_rollouts(
            model,
            env,
            args.init_rollouts,
            max_steps=max_steps,
            log_data=True,
            collect_base_actions=False,
        )
    elif basis_source == "random":
        V, explained_ratio = make_random_basis(
            action_dim, args.n_basis, seed=args.seed
        )
        print(f"Built random QR basis with shape {V.shape}")
        env.set_basis(V)
        eval_env.set_basis(V)
        init_success_rate = collect_rollouts(
            model,
            env,
            args.init_rollouts,
            max_steps=max_steps,
            log_data=True,
            collect_base_actions=False,
        )
    elif basis_source == "rollout":
        init_success_rate, base_actions = collect_rollouts(
            model,
            env,
            args.init_rollouts,
            max_steps=max_steps,
            log_data=True,
            collect_base_actions=True,
        )
        V, explained_ratio = fit_action_basis(base_actions, args.n_basis)
        env.set_basis(V)
        eval_env.set_basis(V)
    else:
        raise ValueError(f"Unknown basis_source={basis_source!r}")

    if args.use_wandb:
        wandb.log({
            "train/init_rollout_success_rate": init_success_rate,
            "train/buffer_size": model.replay_buffer.size(),
            "basis/source": basis_source,
            "basis/total_explained_variance": float(explained_ratio.sum()),
            **{
                f"basis/pc_{i}_explained_variance": float(ratio)
                for i, ratio in enumerate(explained_ratio)
            },
        })

    callback = CustomWandbCallback(
        log_freq=max_steps,
        use_wandb=args.use_wandb,
        logging_env=eval_env,
        max_steps=max_steps,
        background_frame=capture_background_frame(cfg, task)[0] if args.use_wandb else None,
    )

    model.learn(total_timesteps=args.total_timesteps, callback=callback)
    env.close()
    eval_env.close()

    if args.use_wandb:
        wandb.finish()


def parse_args():
    parser = argparse.ArgumentParser(description="Eigenbasis Residual RL Training")
    parser.add_argument("--name", type=str, default="", help="Name of the run")
    parser.add_argument("--use_wandb", action="store_true", help="Use wandb for logging")
    parser.add_argument("--group", type=str, default="ungroup")
    parser.add_argument("--standard_actions", action="store_true", help="Run normal RL instead of residual RL")
    parser.add_argument("--noise_state", action="store_true", help="Add gaussian noise to policy input")
    parser.add_argument("--task_id", type=int, default=7, help="LIBERO-90 task index")
    parser.add_argument("--num_env", type=int, default=1, help="Number of parallel environments")
    parser.add_argument("--total_timesteps", type=int, default=1_000_000)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--tau", type=float, default=0.005, help="Target update rate")
    parser.add_argument("--train_freq", type=int, default=2, help="Update frequency")
    parser.add_argument("--ep_train_freq", action="store_true", help="Train frequency in episodes")
    parser.add_argument("--utd", type=int, default=20, help="Gradient steps per update")
    parser.add_argument("--activation", type=str, default='tanh', help="Activation function")
    parser.add_argument("--use_layer_norm", type=int, default=1, help="Number of layer norm modules")
    parser.add_argument("--net_arch", type=int, nargs='+', default=[1024, 1024, 1024])
    parser.add_argument("--discount", type=float, default=0.99)
    parser.add_argument("--ent_coef", type=float, default=-1)
    parser.add_argument("--target_ent", type=float, default=0)
    parser.add_argument("--init_rollouts", type=int, default=20, help="Initial rollouts to seed replay buffer")
    parser.add_argument("--offline_mix_ratio", type=float, default=-1, help="Offline data mix ratio")
    parser.add_argument("--n_critics", type=int, default=2, help="Number of critic networks")
    parser.add_argument("--standard_gauss_init", action="store_true", help="Standard gaussian initialization")
    parser.add_argument("--action_magnitude", type=int, default=20, help="Maximum action magnitude")
    parser.add_argument("--action_mode", type=str, default="standard", help="Action mode: standard, repeat, interpolate")
    parser.add_argument("--action_horizon", type=int, default=4, help="Action chunk length")
    parser.add_argument("--agent_path", type=str, default=DEFAULT_AGENT_PATH, help="Path to pretrained diffusion policy")
    parser.add_argument("--tensorboard_log", type=str, default=DEFAULT_TENSORBOARD_LOG, help="TensorBoard log directory")
    parser.add_argument("--n_basis", type=int, default=8, help="Number of PCA basis vectors for residual actions")
    parser.add_argument("--basis_scale", type=float, default=0.01, help="Scale factor lambda for basis residual")
    parser.add_argument("--seed", type=int, default=0, help="Random seed used for random QR basis ablation")
    parser.add_argument(
        "--basis_source",
        type=str,
        default="auto",
        choices=["auto", "rollout", "offline", "random"],
        help=(
            "How to obtain the residual basis. "
            "'auto' uses offline if offline flags are set, else rollout PCA. "
            "'random' uses a QR orthonormal random basis (ablation)."
        ),
    )
    parser.add_argument(
        "--use_offline_basis",
        action="store_true",
        help=(
            "Load pooled demo basis (default path: dimension/output/demo_eigenspace/"
            "libero_90_k<action_horizon>.npz)"
        ),
    )
    parser.add_argument(
        "--offline_basis_path",
        type=str,
        default="",
        help="Path to pooled demo basis .npz (from dimension/fit_demo_eigenspace.py)",
    )
    parser.add_argument(
        "--offline_basis_dir",
        type=str,
        default="",
        help=(
            "Directory containing pooled basis; resolves "
            "<dir>/libero_90_k<action_horizon>.npz"
        ),
    )
    return parser.parse_args()


if __name__ == "__main__":
    main(parse_args())
