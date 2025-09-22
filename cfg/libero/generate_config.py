import os
import yaml
import copy
import argparse

# Experiment directories
exp_dirs = [
    "libero90-kitchen1-3_25traj_act4_edp_ennoise0.25_actnoiseweight0.05_iter50k/",
    "libero90-kitchen1-3_25traj_act4_udp_actnoisestd0.025_iter50k/",
    "libero90-kitchen1-3_25traj_base_act4_iter50k/",
    "libero90-kitchen1-3_25traj_act4_edp_ennoise0.25_actnoiseweight0.2_iter50k/",
    "libero90-kitchen1-3_25traj_act4_udp_actnoisestd0.05_iter50k/",
    "libero90-kitchen1-3_25traj_act4_udp_actnoisestd0.1_iter50k/",
    "libero90-kitchen1-3_25traj_act4_edp_ennoise0.25_actnoiseweight0.5_iter50k/",
]

# Template config as a Python dict
base_config = {
    "defaults": ["_self_"],
    "hydra": {
        "run": {"dir": "${logdir}"}
    },
    "name": "dsrl",
    "job_id": None,
    "slurm_job_id": None,
    "logdir": "/global/scratch/users/r112358/logs/libero/${name}/",
    "base_policy_path": "/global/home/users/r112358/dsrl/libero90_base_policies",
    "critic_type": "standard",
    "seed": 101,
    "device": "cuda:0",
    "use_wandb": True,
    "horizon_steps": 4,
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
        "libero_suite": "libero_90"
    },
    "wandb": {
        "project": "libero-dsrl-25traj",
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

def _parse_seeds(seeds_args):
    """
    Accepts either multiple space-separated values (argparse nargs='*')
    or a single comma-separated string. Returns a list of ints.
    """
    if not seeds_args:
        return []
    if len(seeds_args) == 1 and ("," in seeds_args[0]):
        parts = [s for s in seeds_args[0].split(",") if s.strip() != ""]
        return [int(x) for x in parts]
    return [int(x) for x in seeds_args]

def generate_configs(task_id: int, seeds, output_dir="configs"):
    os.makedirs(output_dir, exist_ok=True)

    # 0-based idx to align with Slurm array indices
    for idx, exp in enumerate(exp_dirs, start=0):
        for seed in seeds if seeds else [base_config.get("seed", 101)]:
            cfg = copy.deepcopy(base_config)
            cfg["env"]["task_id"] = task_id
            cfg["seed"] = seed
            cfg["base_policy_path"] = f"/global/home/users/r112358/dsrl/libero90_base_policies/{exp}"
            # Save YAML file
            filename = os.path.join(
                output_dir, f"task_id_{task_id}_config_{idx}_seed_{seed}.yaml"
            )
            with open(filename, "w") as f:
                yaml.dump(cfg, f, default_flow_style=False, sort_keys=False)

            print(f"Generated {filename}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--task_id", type=int, required=True,
                        help="Task ID to insert into configs")
    parser.add_argument("--output_dir", type=str, default="configs",
                        help="Directory to save generated configs")
    parser.add_argument("--seeds", nargs="*", default=[],
                        help="Seeds (space-separated) or a single comma-separated string, e.g. --seeds 10 1027 OR --seeds 10,1027")
    args = parser.parse_args()

    seeds = _parse_seeds(args.seeds)
    generate_configs(args.task_id, seeds, args.output_dir)

