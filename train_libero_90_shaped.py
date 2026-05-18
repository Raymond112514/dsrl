import os
if 'SLURM_STEP_GPUS' in os.environ:
    os.environ['EGL_DEVICE_ID'] = os.environ['SLURM_STEP_GPUS']
    os.environ['MUJOCO_EGL_DEVICE_ID'] = "0"
import argparse
import pickle
import random

import numpy as np
import torch
import sys
sys.path.insert(0, '/home/raymond112514/dsrl/stable-baselines3')
sys.path.append('/home/raymond112514/dsrl/classifier')
from stable_baselines3 import SAC
from stable_baselines3.common.callbacks import CheckpointCallback
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import SubprocVecEnv
import wandb

from libero.libero.benchmark import get_benchmark
import robomimic.utils.obs_utils as ObsUtils
from libero.libero.envs import OffScreenRenderEnv
from libero.libero import get_libero_path
from libero.lifelong.utils import *

from libero_wrapper import LiberoGymEnvWrapper, DiffusionPolicyEnvWrapper
from buffer import LabelBuffer
from classifier import Classifier
from train_utils import CustomWandbCallback, collect_rollouts

MAX_STEPS = 300

def main(args):
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    # Intialize wandb
    if args.use_wandb:
        wandb.init(
            project=args.project,
            name=args.name,
            monitor_gym=True,
            group=args.group,
            save_code=True,
            config=vars(args),
            dir=args.wandb_dir
        )

    # Load Libero environment configuration
    num_env = args.num_env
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
    env_arg = {
        "bddl_file_name": os.path.join(cfg.bddl_folder, task.problem_folder, task.bddl_file),
        "camera_heights": cfg.data.img_h,
        "camera_widths": cfg.data.img_w,
        "render_gpu_device_id": 0,
    }
    max_steps = int(MAX_STEPS / args.action_horizon)
    
    def make_env():
        env = OffScreenRenderEnv(**env_arg)
        return LiberoGymEnvWrapper(env, action_mag=args.action_magnitude)
      
    # Make training and evaluation environments
    num_env_eval = 10
    env = make_vec_env(make_env, n_envs=num_env, vec_env_cls=SubprocVecEnv)
    env = DiffusionPolicyEnvWrapper(
        env,
        cfg=cfg,
        num_env=num_env,
        action_mag=args.action_magnitude,
        action_horizon=args.action_horizon,
        task=task,
        diffusion_policy_path=args.agent_path,
        task_embeddings_path=args.task_embeddings_path,
    )
    env.seed(args.seed+1)
    eval_env = make_vec_env(make_env, n_envs=num_env_eval, vec_env_cls=SubprocVecEnv)
    eval_env = DiffusionPolicyEnvWrapper(eval_env, 
        cfg=cfg, 
        num_env=num_env_eval, 
        action_mag=args.action_magnitude,
        action_horizon=args.action_horizon,
        task=task,
        diffusion_policy_path=args.agent_path,
        task_embeddings_path=args.task_embeddings_path,
    )
    eval_env.seed(args.seed+10)

    # Define policy network architecture
    policy_kwargs = dict(
        log_std_init=0.0,
        net_arch=dict(pi=args.net_arch, qf=args.net_arch),
        activation_fn=torch.nn.Tanh,
        post_linear_modules=[torch.nn.LayerNorm],
        n_critics=args.n_critics,
        standard_gauss_init=args.standard_gauss_init,
    )
    
    # Initialize PRVM classifier
    classifier = Classifier(1024, 28, classifier_type=args.classifier_type).to(cfg.device)
    label_buffer = LabelBuffer(obs_dim=1024, act_dim=28)

    # Initialize SAC trainer
    model = SAC(
        "MlpPolicy",
        env,
        learning_rate=args.lr,
        buffer_size=args.buffer_size,     
        learning_starts=args.learning_starts,    
        batch_size=args.batch_size,
        tau=args.tau,                
        gamma=args.discount,               
        train_freq=args.train_freq,             
        gradient_steps=args.utd,          
        ent_coef="auto" if args.ent_coef == -1 else args.ent_coef,           
        target_update_interval=1, 
        target_entropy="auto" if args.target_ent == -1 else args.target_ent,    
        verbose=1,
        policy_kwargs=policy_kwargs,
        actor_gradient_steps=args.actor_gradient_steps,
        classifier=classifier, ## TODO: Modify this part
        label_buffer=label_buffer,
        reward_type="classifier", 
        scale=args.reward_scale
    )

    # Set up checkpoint callback to save models periodically
    checkpoint_callback = CheckpointCallback(
        save_freq=100000000,
        save_path="./models/sac_libero/",
        name_prefix=args.name if len(args.name) > 0 else 'libero_policy',
        save_vecnormalize=True,
    )

    # Set up logging callback and evaluate the base performance of the diffusion policy
    logging_callback = CustomWandbCallback(log_freq=max_steps, use_wandb=args.use_wandb, eval_env=eval_env, max_steps=max_steps, action_horizon=args.action_horizon)
    # logging_callback.evaluate(model)

    # Collect initial rollouts and add to replay buffer
    if args.init_rollouts > 0:
        _, success_transitions, failed_transitions = collect_rollouts(
            model, env, args.init_rollouts, max_steps, log_data=True
        )
        logging_callback.set_initial_timesteps(args.init_rollouts * max_steps * num_env * args.action_horizon)
        
        # Add success and failedtransitions to label buffer
        for data in success_transitions:
            obs = data['obs']
            action = data['action'].reshape(-1)
            label_buffer.add(obs, action, 1)

        for data in failed_transitions:
            obs = data['obs']
            action = data['action'].reshape(-1)
            label_buffer.add(obs, action, 0)

        # Train classifier on initial rollouts
        for step in range(args.classifier_init_train_steps):
            obs, action, label = label_buffer.sample(args.classifier_batch_size)
            obs = torch.from_numpy(obs).to(cfg.device).float()
            action = torch.from_numpy(action).to(cfg.device).float()
            label = torch.from_numpy(label).to(cfg.device).float()
            print(f"Number of positive samples: {label.sum()}/{label.shape[0]}")
            classifier.update(obs, action, label)

    callbacks = [checkpoint_callback, logging_callback]
    
    # Train the SAC agent
    model.learn(
        total_timesteps=1000000,
        callback = callbacks
    )

    # Save the final model, and close the environments and wandb
    if len(args.name) > 0:
        model.save(f"models/sac_libero/{args.name}")
    env.close()
    if args.use_wandb:
        wandb.finish()

def parse_args():
    parser = argparse.ArgumentParser(description="Diffusion Noise Action Training")
    parser.add_argument("--seed", type=int, default=42)
 
    # Wandb arguments
    parser.add_argument("--use_wandb", action="store_true", help="Use wandb for logging")
    parser.add_argument("--name", type=str, default="", help="Name of the run")
    parser.add_argument("--project", type=str, default="dsrl_libero", help="Project of the run")
    parser.add_argument("--group", type=str, default="", help="Group of the run")
    parser.add_argument("--wandb_dir", type=str, default="/global/scratch/users/r112358", help="Directory to save the wandb run")
 
    # LIBERO wrapper arguments
    parser.add_argument("--action_magnitude", type=float, default=1.5, help="Maximum action magnitude in noise action space")
    parser.add_argument("--action_horizon", type=int, default=4, help="Length of action chunk noise policy controls")
    parser.add_argument("--task_id", type=int, default=0, help="Libero task index (the results I was showing are on task 67)")
    parser.add_argument("--num_env", type=int, default=1, help="Number of environments to run in parallel (trains faster with > 1, but have been mostly using 1 to simulate real-world conditions)")
    parser.add_argument("--agent_path", type=str, default="/home/raymond112514/DSRL/checkpoints/libero90-kitchen1-3_25traj_base_act4_iter50k", help="Base diffusion policy path")
    parser.add_argument("--task_embeddings_path", type=str, default="/home/raymond112514/DSRL/libero_commands_bert_embeddings.pkl", help="Path to BERT task embeddings pkl")

    # SAC network architecture arguments
    parser.add_argument("--net_arch", type=int, nargs='+', default=[1024, 1024, 1024])
    parser.add_argument("--n_critics", type=int, default=2, help="Number of critic Q networks")
    parser.add_argument("--standard_gauss_init", action="store_true", help="If true, noise policy will initialize so that it produces a standard gaussian distribution")

    # SAC training arguments
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--learning_starts", type=int, default=1, help="Number of steps before learning starts")
    parser.add_argument("--buffer_size", type=int, default=4000000, help="Replay buffer size")
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--tau", type=float, default=0.005, help="Target update rate")
    parser.add_argument("--discount", type=float, default=0.99)
    parser.add_argument("--train_freq", type=int, default=2, help="Update model after this many environment steps")
    parser.add_argument("--utd", type=int, default=20, help="Number of gradient steps to take at each update")
    parser.add_argument("--ent_coef", type=float, default=-1)
    parser.add_argument("--target_ent", type=float, default=0)
    parser.add_argument("--actor_gradient_steps", type=int, default=-1, help="If > 0, at every update, this many gradient steps will be taken on the actor (otherwise takes utd many)")
    
    # Initial rollouts and classifier training arguments
    parser.add_argument("--init_rollouts", type=int, default=20, help="Number of rollouts of standard diffusion policy to collect for replay buffer before training starts")
    
    # Classifier training arguments
    parser.add_argument("--reward_scale", type=float, default=0.05)
    parser.add_argument("--classifier_type", type=str, default="default")
    parser.add_argument("--classifier_init_train_steps", type=int, default=100, help="Number of steps to train the classifier on the initial rollouts")
    parser.add_argument("--classifier_batch_size", type=int, default=256, help="Batch size to train the classifier on the initial rollouts")
    args = parser.parse_args()
    return args

if __name__ == "__main__":
    args = parse_args()
    main(args)