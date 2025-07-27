import torch
import torch.nn as nn
from network import build_mlp
from normalization import RunningMeanStd
import numpy as np

class ExplorationModel(nn.Module):
  def __init__(self, input_dim, hidden_dims, output_dim, score_mag=2.5):
    super(ExplorationModel, self).__init__()
    self.predictor = build_mlp(input_dim, hidden_dims, output_dim, init_method='xavier', trainable=True)
    self.target = build_mlp(input_dim, hidden_dims, output_dim, init_method='kaiming', trainable=False)
    self.optimizer = torch.optim.Adam(self.predictor.parameters(), lr=1e-6)
    self.obs_normalizer = RunningMeanStd((input_dim,))
    self.score_mag = 1e6
    self.output_dim = output_dim

  def normalize(self, x):
    x = self.obs_normalizer.normalize(x)
    return x

  def update(self, x):
    x = self.normalize(x)
    self.obs_normalizer.update(x)
    y_hat = self.predictor(x)
    y = self.target(x)
    loss = torch.norm(y_hat - y, dim=1).mean()
    self.optimizer.zero_grad()
    loss.backward()
    self.optimizer.step()
    return loss.item()
  
  def get_score(self, x):
    x = self.normalize(x)
    y_hat = self.predictor(x)
    y = self.target(x)
    score = torch.sqrt(torch.norm(y_hat - y, dim=1)) / self.output_dim
    score = score.detach().cpu().numpy()
    score = np.clip(score, -self.score_mag, self.score_mag)
    return score
