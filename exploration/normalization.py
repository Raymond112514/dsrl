import torch

class RunningMeanStd:
  def __init__(self, obs_shape):
    self.obs_shape = obs_shape
    self.mean = torch.zeros(obs_shape).to('cuda:0')
    self.var = torch.ones(obs_shape).to('cuda:0')
    self.count = 0

  def normalize(self, obs):
    return (obs - self.mean) / (torch.sqrt(self.var) + 1e-8)
  
  def update(self, obs):
    batch_mean = obs.mean(dim=0)
    batch_var = obs.var(dim=0, unbiased=False)
    batch_count = obs.shape[0]
    self.update_from_moments(batch_mean, batch_var, batch_count)
  
  def update_from_moments(self, batch_mean, batch_var, batch_count):
    delta = batch_mean - self.mean
    tot_count = self.count + batch_count
    new_mean = self.mean + delta * batch_count / tot_count
    m_a = self.var * self.count
    m_b = batch_var * batch_count
    M2 = m_a + m_b + torch.square(delta) * self.count * batch_count / tot_count
    new_var = M2 / tot_count
    new_count = batch_count + self.count
    self.mean = new_mean
    self.var = new_var
    self.count = new_count
  
