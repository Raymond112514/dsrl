import os
import pickle
from libero.libero.benchmark import get_benchmark
import robomimic.utils.obs_utils as ObsUtils
from libero.libero.envs import OffScreenRenderEnv
from libero.libero import get_libero_path
from libero_wrapper import LiberoGymEnvWrapper

def init_cfg(task_id):
    with open('libero_cfg', 'rb') as f:
        cfg = pickle.load(f)
    cfg.folder = get_libero_path("datasets")
    cfg.bddl_folder = get_libero_path("bddl_files")
    cfg.init_states_folder = get_libero_path("init_states")
    cfg.only_train_history = False
    cfg.device = 'cuda:0'

    benchmark = get_benchmark('libero_90')(cfg.data.task_order_index)
    obs_modality = cfg.data.obs.modality
    ObsUtils.initialize_obs_utils_with_obs_specs({"obs": obs_modality})
    task = benchmark.get_task(task_id)
    return cfg, task

def make_env_args(cfg, task, height, width):
    env_arg = {
        "bddl_file_name": os.path.join(
            cfg.bddl_folder, task.problem_folder, task.bddl_file
        ),
        "camera_heights": height,
        "camera_widths": width,
        "render_gpu_device_id": 0
    }
    return env_arg
  
def make_env(env_arg, action_mag):
  init_states = None
  def make_env_helper():
    env = OffScreenRenderEnv(**env_arg)
    wrapper = LiberoGymEnvWrapper(env, init_states=init_states, action_mag=action_mag)
    return wrapper
  return make_env_helper