import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

class RewardModel(nn.Module):
    def __init__(self, 
                 num_heads=3,
                 obs_dim=23,
                 learning_rate=1e-4, 
                 device="cuda:0"):
        super().__init__()
        self.num_heads = num_heads
        self.reward_nets = self.build_mlp_reward_model(obs_dim=obs_dim).to(device)
        self.optimizer = [torch.optim.Adam(self.reward_nets[i].parameters(), lr=learning_rate) for i in range(self.num_heads)]
        self.device = device

    def build_mlp_reward_model(self, obs_dim=19, hidden_dims=[512, 256, 128], num_heads=3):
        layers = []
        for i in range(len(hidden_dims)):
            if i == 0:
                layers.append(nn.Linear(obs_dim, hidden_dims[i]))
            else:
                layers.append(nn.Linear(hidden_dims[i-1], hidden_dims[i]))
            layers.append(nn.LayerNorm(hidden_dims[i]))
            layers.append(nn.LeakyReLU(0.1))
        layers.append(nn.Linear(hidden_dims[-1], 1))
        layers.append(nn.Tanh())
        model = nn.ModuleList([
            nn.Sequential(*layers) for _ in range(num_heads)
        ])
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
        r0 = self.forward(obs0, idx)
        r1 = self.forward(obs1, idx)
        logits = torch.stack([r0, r1], dim=1).squeeze(-1)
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
        
if __name__ == "__main__":
    reward_model = RewardModel(num_heads=3, learning_rate=1e-4, device="cuda:0")
    reward_model.eval()
    
    obs0 = torch.randn(32, 128, 256, 3).to("cuda:0")
    obs1 = torch.randn(32, 128, 256, 3).to("cuda:0")
    preference = torch.randint(0, 2, (32, 1)).to("cuda:0")
    loss = reward_model.update_head(obs0, obs1, preference)
    print(loss)
