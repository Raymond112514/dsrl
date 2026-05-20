import torch
import torch.nn as nn
import torch.nn.functional as F


class Classifier(nn.Module):
    def __init__(
        self,
        obs_dim,
        act_dim,
        buffer,
        hidden_dim=256,
        num_layers=2,
        lr=1e-4,
    ):
        super().__init__()
        self.obs_dim = obs_dim
        self.act_dim = act_dim
        self.buffer = buffer
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.build_network()
        self.optimizer = torch.optim.Adam(self.parameters(), lr=lr)

    def build_network(self):
        self.net = nn.ModuleList()
        self.net.append(nn.Linear(self.obs_dim + self.act_dim, self.hidden_dim))
        self.net.append(nn.ReLU())
        for _ in range(self.num_layers):
            self.net.append(nn.Linear(self.hidden_dim, self.hidden_dim))
            self.net.append(nn.ReLU())
        self.net.append(nn.Linear(self.hidden_dim, 1))

    def forward(self, obs, action):
        x = torch.cat([obs, action], dim=1)
        for layer in self.net:
            x = layer(x)
        return x

    def update(self, obs, action, label):
        super().train()
        logits = self.forward(obs, action).squeeze(-1)
        loss = F.binary_cross_entropy_with_logits(logits, label.float())
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()
        return loss.item()

    def train(self, batch_size, steps, device=None):
        device = device or next(self.parameters()).device
        super().train()
        losses = []
        for _ in range(steps):
            obs, action, label = self.buffer.sample(batch_size)
            obs = torch.from_numpy(obs).to(device).float()
            action = torch.from_numpy(action).to(device).float()
            label = torch.from_numpy(label).to(device).float()
            losses.append(self.update(obs, action, label))
        return sum(losses) / len(losses) if losses else 0.0

    def loss(self, obs, action, label):
        self.eval()
        logits = self.forward(obs, action).squeeze(-1)
        loss = F.binary_cross_entropy_with_logits(logits, label.float())
        super().train()
        return loss

    def rewards(self, obs, action):
        logits = self.forward(obs, action).squeeze(-1)
        logits = torch.clamp(logits, -20, 20)
        return logits
