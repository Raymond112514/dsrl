from state_action_buffer import StateActionBuffer
from trajectory_preference_buffer import TrajectoryPreferenceBuffer
from sars_buffer import SARSBuffer

class Buffer:
  def __init__(self, obs_dim, act_dim, shaping_type, balanced=True, retention_rate=0.1):
    if shaping_type == "classifier" or shaping_type == "gail" or shaping_type == "rnd_bonus":
      self.buffer = StateActionBuffer(obs_dim, act_dim, balanced=balanced)
    elif shaping_type == "sors":
      self.buffer = TrajectoryPreferenceBuffer(gamma=0.99)
    elif shaping_type == "sars":
      self.buffer = SARSBuffer(obs_dim, act_dim, retention_rate=retention_rate)
    else:
      raise ValueError(f"Invalid shaping type: {shaping_type}")
  
  def add(self, *args, **kwargs):
    return self.buffer.add(*args, **kwargs)
  
  def sample(self, batch_size):
    return self.buffer.sample(batch_size)
  
  def __len__(self):
    return len(self.buffer)
  
  def save(self, path):
    return self.buffer.save(path)
  
  def load(self, path):
    return self.buffer.load(path)
