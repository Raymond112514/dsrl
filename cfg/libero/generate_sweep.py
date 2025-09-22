import os
import yaml
import copy
import argparse
from itertools import product

# --------------------------
# Experiment directories
# (You can add more entries here; each will produce its own set of configs.)
exp_dirs = [
    "libero90-kitchen1-3_5traj_base_act10_iter50k/",
]

# --------------------------
# Template config as a Python dict
base_config = {
    "defaults": ["_self_"],
    "hydra": {"run": {"dir": "${logdir}"}},
    "name": "dsrl",
    "job_id": None,
    "slurm_job_id": None,
    "logdir": "/global/scratch/users/r112358/logs/libero/${name}/",
    "base_policy_path": "/global/home/users/r112358/dsrl/libero90_base_policies/libero90-kitchen1-3_5traj_base_act10_iter50k",
    "critic_type": "standard",
    "seed": 101,
    "device": "cuda:0",
    "use_wandb": True,
    "horizon_steps": 10,
    "act_steps": "${horizon_steps}",
    "act_play": "${horizon_steps}",
    "deterministic_eval": False,
    "total_timesteps": 100000,
    "use_proprio_obs": True,
    "save_model_interval": 100,
    "save_replay_buffer": True,
    "eval_interval": 1000,
    "num_evals": 20,
    "env": {
        "n_envs": 1,
        "n_eval_envs": 1,
        "task_id": None,   # Will be filled
        "max_episode_steps": 300,
        "libero_suite": "libero_90",
    },
    "wandb": {
        "project": "libero-edp-dsrl",
        "wandb_group": "test_libero",
        "wandb_id": None,
    },
    "train": {
        "tau": 0.005,
        "actor_lr": 3e-4,
        "batch_size": 256,
        "train_freq": 1,
        "ep_train_freq": False,
        "utd": 10,
        "activation": "tanh",
        "use_layer_norm": 1,
        "layer_size": 2048,
        "num_layers": 3,
        "discount": 0.999,
        "ent_coef": -1,
        "target_ent": 0.0,
        "init_rollouts": 20,
        "init_train_steps": 0,
        "actor_gradient_steps": -1,
        "n_critics": 2,
        "action_magnitude": 1.5,
        "critic_backup_combine_type": "min",
        "noise_critic_grad_steps": 5,
        "standard_gauss_init": False,
        "noise_state": False,
        "offline_mix_ratio": 0,
        "action_norm_regularization": 0,
        "critic_target_ema": False,
        "critic_distill_policy_noise": False,
        "noise_critic_intersperse": False,
    },
}

# --------------------------
# Helpers

def _parse_int_list(arg_vals, default=None):
    """
    Accepts either multiple space-separated values (argparse nargs='*')
    or a single comma-separated string. Returns a list of ints.
    If empty, returns default (which may be None).
    """
    if not arg_vals:
        return default if default is not None else []
    if len(arg_vals) == 1 and ("," in arg_vals[0]):
        parts = [s for s in arg_vals[0].split(",") if s.strip() != ""]
        return [int(x) for x in parts]
    return [int(x) for x in arg_vals]

def _parse_str_list(arg_vals, default=None):
    """
    Same as above but for strings.
    """
    if not arg_vals:
        return default if default is not None else []
    if len(arg_vals) == 1 and ("," in arg_vals[0]):
        parts = [s.strip() for s in arg_vals[0].split(",") if s.strip() != ""]
        return parts
    return [s.strip() for s in arg_vals]

def _short_exp_tag(path):
    """
    Turn 'libero90-kitchen1-3_25traj_base_act4_iter50k/' into 'libero90-kitchen1-3_25traj_base_act4_iter50k'
    """
    return os.path.basename(path.rstrip("/")) or path.strip("/")

# --------------------------
# Core

def generate_configs(task_id: int, seeds, utd_list, ncgs_list, critic_types, output_dir="configs"):
    os.makedirs(output_dir, exist_ok=True)

    # Fall back to base_config values if sweeps are not provided
    if not utd_list:
        utd_list = [base_config["train"]["utd"]]
    if not ncgs_list:
        ncgs_list = [base_config["train"]["noise_critic_grad_steps"]]
    if not critic_types:
        critic_types = [base_config["critic_type"]]

    # Use provided seeds or fallback to base_config seed
    seed_list = seeds if seeds else [base_config.get("seed", 101)]

    for exp_idx, exp in enumerate(exp_dirs, start=0):
        exp_tag = _short_exp_tag(exp)
        for critic_type, utd, ncgs, seed in product(critic_types, utd_list, ncgs_list, seed_list):
            cfg = copy.deepcopy(base_config)
            cfg["env"]["task_id"] = task_id
            cfg["seed"] = seed
            cfg["critic_type"] = critic_type
            cfg["train"]["utd"] = int(utd)
            cfg["train"]["noise_critic_grad_steps"] = int(ncgs)

            # Descriptive run name (also used by logdir via ${name})
            cfg["name"] = f"{exp_tag}_task{task_id}_seed{seed}_ct{critic_type}_utd{utd}_ncgs{ncgs}"

            # Optional: encode sweep info into wandb group for easier filtering
            if "wandb" in cfg and isinstance(cfg["wandb"], dict):
                base_group = cfg["wandb"].get("wandb_group", "exp")
                cfg["wandb"]["wandb_group"] = f"{base_group}-ct_{critic_type}-utd_{utd}-ncgs_{ncgs}"

            # Save YAML file with combo in the filename
            filename = os.path.join(
                output_dir,
                f"task_id_{task_id}_config_{exp_idx}_seed_{seed}_ct_{critic_type}_utd_{utd}_ncgs_{ncgs}.yaml",
            )

            with open(filename, "w") as f:
                yaml.dump(cfg, f, default_flow_style=False, sort_keys=False)
            print(f"Generated {filename}")

# --------------------------
# CLI

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--task_id", type=int, required=True,
                        help="Task ID to insert into configs")
    parser.add_argument("--output_dir", type=str, default="configs",
                        help="Directory to save generated configs")
    parser.add_argument("--seeds", nargs="*", default=[],
                        help="Seeds: space- or comma-separated (e.g., --seeds 2 3 or --seeds 2,3)")
    parser.add_argument("--utd", nargs="*", default=[],
                        help="UTD values to sweep: space- or comma-separated (e.g., --utd 5 10 20)")
    parser.add_argument("--noise_critic_grad_steps", nargs="*", default=[],
                        help="Noise critic grad steps to sweep: space- or comma-separated (e.g., --noise_critic_grad_steps 3 5 10)")
    # Support both names for convenience
    parser.add_argument("--critic_type", nargs="*", default=[],
                        help="Critic types to sweep: space- or comma-separated (e.g., --critic_type standard diffusion_noise)")
    parser.add_argument("--model_critic_type", nargs="*", default=None,
                        help="Alias for --critic_type")

    args = parser.parse_args()

    seeds = _parse_int_list(args.seeds)
    utd_list = _parse_int_list(args.utd)
    ncgs_list = _parse_int_list(args.noise_critic_grad_steps)

    # Merge alias if provided
    if args.model_critic_type is not None and not args.critic_type:
        critic_types = _parse_str_list(args.model_critic_type)
    else:
        critic_types = _parse_str_list(args.critic_type)

    generate_configs(
        task_id=args.task_id,
        seeds=seeds,
        utd_list=utd_list,
        ncgs_list=ncgs_list,
        critic_types=critic_types,
        output_dir=args.output_dir,
    )

