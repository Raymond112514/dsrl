import torch
import torch.nn as nn
import torch.nn.functional as F

class Classifier(nn.Module):
    def __init__(self,
                 obs_dim,
                 action_dim,
                 hidden_dim=256,
                 num_layers=2,
                 lr=1e-4):
        super(Classifier, self).__init__()
        self.obs_dim = obs_dim
        self.action_dim = action_dim
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers

        self.net = nn.ModuleList()
        self.net.append(nn.Linear(obs_dim + action_dim, hidden_dim))
        self.net.append(nn.ReLU())
        for _ in range(num_layers):
            self.net.append(nn.Linear(hidden_dim, hidden_dim))
            self.net.append(nn.ReLU())
        self.net.append(nn.Linear(hidden_dim, 1))
        self.optimizer = torch.optim.Adam(self.parameters(), lr=lr)

    def forward(self, obs, action):
        x = torch.cat([obs, action], dim=1)
        for layer in self.net:
            x = layer(x)
        return x

    def update(self, obs, action, y):
        pred = self.forward(obs, action).squeeze(-1)
        y = y.float()
        loss = F.mse_loss(pred, y)
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()
        return loss.item()

    def rewards(self, obs, action):
        pred = self.forward(obs, action).squeeze(-1)
        pred = torch.clamp(pred, -30, 30)
        return pred
