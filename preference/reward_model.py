import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from torchvision.models.resnet import ResNet
from torchvision.models.resnet import BasicBlock
      
class RewardModel(nn.Module):
    def __init__(self, 
                 num_heads=3,
                 obs_dim=1024,
                 hidden_dim=256,
                 n_layers=3,
                 learning_rate=1e-4, 
                 device="cuda:0"):
        super().__init__()
        self.num_heads = num_heads
        self.reward_nets = nn.ModuleList([self.build_mlp_reward_model(obs_dim, hidden_dim, n_layers).to(device) for _ in range(self.num_heads)])
        self.optimizer = [torch.optim.Adam(self.reward_nets[i].parameters(), lr=learning_rate) for i in range(self.num_heads)]
        self.device = device
    
    def build_mlp_reward_model(self, obs_dim, hidden_dim, n_layers=2):
        model = nn.Sequential(
            nn.Linear(obs_dim, hidden_dim),
            nn.ReLU(),
            *[nn.Linear(hidden_dim, hidden_dim) for _ in range(n_layers-1)],
            nn.Linear(hidden_dim, 1),
            nn.Tanh()
        )
        return model
    
    def normalize(self, obs):
        if isinstance(obs, np.ndarray):
            obs = torch.from_numpy(obs)
        obs = obs.float()
        obs = obs.to(self.device)        
        return obs

    def forward(self, obs, idx=None):
        obs = self.normalize(obs)
        if idx is None:
            rewards = torch.stack([torch.tanh(network(obs)) for network in self.reward_nets])
        else:
            rewards = torch.tanh(self.reward_nets[idx](obs))
        return rewards
    
    def bradley_terry_probability(self, obs0, obs1, idx=0):
        batch_size, horizon, obs_dim = obs0.shape
        obs0 = obs0.view(batch_size * horizon, obs_dim)
        obs1 = obs1.view(batch_size * horizon, obs_dim)
        r0 = self.forward(obs0, idx)
        r1 = self.forward(obs1, idx)
        r0 = r0.view(batch_size, horizon).sum(dim=1)
        r1 = r1.view(batch_size, horizon).sum(dim=1)
        logits = torch.stack([r0, r1], dim=1)
        probs = F.softmax(logits, dim=1)
        return probs[:, 1]
    
    def compute_loss(self, obs0, obs1, preference, idx=0):
        obs0, obs1, preference = obs0.to(self.device), obs1.to(self.device), preference.to(self.device)
        preference = preference.squeeze(-1)
        mask = (preference != -1).float()
        probs = self.bradley_terry_probability(obs0, obs1, idx)
        target_probs = preference.float()
        log_probs = torch.log(probs + 1e-8) * target_probs + \
                    torch.log(1 - probs + 1e-8) * (1 - target_probs)
        loss = -torch.mean(log_probs * mask) 
        return loss
    
    def update_head(self, obs0, obs1, preference, idx=0):
        self.optimizer[idx].zero_grad()
        loss = self.compute_loss(obs0, obs1, preference, idx)
        loss.backward()
        self.optimizer[idx].step()
        return loss.item()
    
    def update_all_heads(self, obs0, obs1, preference):
        loss = 0
        for idx in range(self.num_heads):
            loss += self.update_head(obs0, obs1, preference, idx)
        return loss / self.num_heads
        
    def get_rewards(self, obs, batch_size=16):
        rewards = []
        rewards_std = []
        for i in range(0, obs.shape[0], batch_size):
            batch_obs = obs[i:i+batch_size]
            batch_rewards = self.forward(batch_obs, idx=None)
            batch_rewards_mean = torch.mean(batch_rewards, dim=0)
            batch_rewards_std = torch.std(batch_rewards, dim=0)
            rewards.append(batch_rewards_mean.detach().cpu().numpy())
            rewards_std.append(batch_rewards_std.detach().cpu().numpy())
        return np.concatenate(rewards, axis=0).squeeze(-1), np.concatenate(rewards_std, axis=0).squeeze(-1)
    
    def save(self, path):
        torch.save(self.reward_nets.state_dict(), path)
    
    def load(self, path):
        self.reward_nets.load_state_dict(torch.load(path))
