import torch.nn as nn

class RewardModel(nn.Module):
  def __init__(self, obs_dim, act_dim, shaping_type, device, function_type="default", kde_bandwidth=0.2, retention_rate=0.1):
    super(RewardModel, self).__init__()
    self.device = device
    from success_classifier import SuccessClassifier
    from rnd_bonus import RNDBonus
    from sors import SORS
    from sars import SARS
    if shaping_type is None:
      return
    if shaping_type == "classifier":
      self.model = SuccessClassifier(obs_dim, act_dim, function_type=function_type, device=device)
    elif shaping_type == "gail":
      self.model = SuccessClassifier(obs_dim, act_dim, function_type="gail", device=device)
    elif shaping_type == "rnd_bonus":
      self.model = RNDBonus(obs_dim, act_dim, device=device)
    elif shaping_type == "sors":
      self.model = SORS(obs_dim, act_dim, device=device)
    elif shaping_type == "sars":
      self.model = SARS(obs_dim, act_dim, device=device, kde_bandwidth=kde_bandwidth, retention_rate=retention_rate)
    else:
      raise ValueError(f"Invalid shaping_type: {shaping_type}")
  
  def update(self, buffer, batch_size, n_epochs):
    return self.model.update(buffer, batch_size, n_epochs)

  def update_batch(self, obs_batch, act_batch, label_batch):
    return self.model.update_batch(obs_batch, act_batch, label_batch)
  
  def rewards(self, obs, action):
    return self.model.rewards(obs, action)
  
  def save(self, path):
    return self.model.save(path)

  def load(self, path, device):
    return self.model.load(path, device)
