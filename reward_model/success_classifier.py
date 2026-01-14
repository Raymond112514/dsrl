import torch
import torch.nn as nn
import torch.nn.functional as F
import os
from reward_model import RewardModel

class SuccessClassifier(RewardModel):
    def __init__(self,
                 obs_dim,
                 action_dim,
                 device,
                 hidden_dim=256,
                 num_layers=2,
                 lr=1e-4,
                 clamp_range=20,
                 function_type="default"):
        """
        Function types:
        Suppose p is the probability of success, then
        1. default: r = log(p / (1 - p))
        2. gail: r = log(1 / (1 - p))
        3. prob: r = p
        4. log_prob: r = log(p)
        5. exp_default: r = p / (1 - p)
        6. exp_gail: r = 1 / (1 - p)
        """
        super(SuccessClassifier, self).__init__(obs_dim, action_dim, device=device, shaping_type=None)
        self.obs_dim = obs_dim
        self.action_dim = action_dim
        self.device = device
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.clamp_range = clamp_range
        self.function_type = function_type
        assert function_type in ["default", "gail", "prob", "log_prob", "exp_default", "exp_gail"]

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
      
    def update_batch(self, obs_batch, action_batch, label_batch):
        logits_batch = self.forward(obs_batch, action_batch).squeeze(-1)
        labels_batch = label_batch.float()
        loss = F.binary_cross_entropy_with_logits(logits_batch, labels_batch)
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()
        return loss.item() / len(obs_batch)
      
    def update(self, buffer, batch_size, n_epochs):
        total_loss = 0
        for _ in range(n_epochs):
            obs_batch, action_batch, label_batch = buffer.sample(batch_size)
            obs_batch = torch.tensor(obs_batch).to(self.device).float()
            action_batch = torch.tensor(action_batch).to(self.device).float()
            label_batch = torch.tensor(label_batch).to(self.device).float()
            loss = self.update_batch(obs_batch, action_batch, label_batch)
            total_loss += loss
        return total_loss / n_epochs

    def rewards(self, obs, action):
        logits = self.forward(obs, action).squeeze(-1)
        logits = torch.clamp(logits, -self.clamp_range, self.clamp_range)
        if self.function_type == "default":
            return logits
        elif self.function_type == "gail":
            return F.softplus(logits)
        elif self.function_type == "prob":
            return torch.sigmoid(logits)
        elif self.function_type == "log_prob":
            return -F.softplus(-logits)
        elif self.function_type == "exp_default":
            p = torch.sigmoid(logits)
            return p / (1 - p + 1e-6)
        elif self.function_type == "exp_gail":
            p = torch.sigmoid(logits)
            return 1 / (1 - p + 1e-6)
        else:
            raise ValueError(f"Invalid function type: {self.function_type}")

    def save(self, path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        torch.save(
            {
                "model_state_dict": self.state_dict(),
                "optimizer_state_dict": self.optimizer.state_dict(),
            },
            path
        )

    def load(self, path, device, load_optimizer=True):
        checkpoint = torch.load(path, map_location=device)
        self.load_state_dict(checkpoint["model_state_dict"])
        self.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        return checkpoint
