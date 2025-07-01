import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
import torchvision
import numpy as np
import os
from filelock import FileLock
import sys
sys.path.append("/home/raymond112514/serl/examples/robomimic_drq/preference")
from dataset import *
from utils import *

class RewardNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.feature_extractor, self.ensemble_heads = self.build_reward_nets()
     
    def build_reward_nets(self):
        """
        Builds a reward model with a frozen feature extractor and an ensemble of heads,
        Each head is a feedforward network that takes in a state and outputs a reward estimate, squashed to be between -1 and 1
        """
        resnet = torchvision.models.resnet18(pretrained=True)
        feature_extractor = torch.nn.Sequential(*list(resnet.children())[:-1])
        ensemble_heads = torch.nn.ModuleList([
            torch.nn.Sequential(
                torch.nn.Linear(512, 256),
                torch.nn.LayerNorm(256),
                torch.nn.LeakyReLU(0.1),
                torch.nn.Linear(256, 128),
                torch.nn.LayerNorm(128),
                torch.nn.LeakyReLU(0.1),
                torch.nn.Linear(128, 64),
                torch.nn.LayerNorm(64),
                torch.nn.LeakyReLU(0.1),
                torch.nn.Linear(64, 1),
                torch.nn.Tanh()
            ) for _ in range(3)
        ])
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        feature_extractor = feature_extractor.to(device)
        ensemble_heads = ensemble_heads.to(device)
        return feature_extractor, ensemble_heads

    def forward(self, obs):
        mean = torch.tensor([0.485, 0.456, 0.406], device=obs.device).view(1, 3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225], device=obs.device).view(1, 3, 1, 1)
        obs = (obs - mean) / std
        feature = self.feature_extractor(obs).squeeze(-1).squeeze(-1)
        rewards = torch.stack([network(feature) for network in self.ensemble_heads])
        return rewards

      
class RewardModel(nn.Module):
    def __init__(self, 
                 demo_path, 
                 num_ensemble_heads=3,
                 learning_rate=1e-4, 
                 max_calls=10000,
                 device="cuda:0",
                 trajectory_max_length=100,
                 sampling_rate=2,
                 task_description="pick up the red cube",
                 example_frames_path=None,
                 example_response=None):
        super().__init__()
        self.num_ensemble_heads = num_ensemble_heads

        self.reward_nets = RewardNet().to(device)
        self.optimizer = torch.optim.Adam(self.reward_nets.parameters(), lr=learning_rate)
        self.device = device
        self.dataset = PreferenceDataset(demo_path=demo_path, 
                                         trajectory_max_length=trajectory_max_length, 
                                         sampling_rate=sampling_rate)
        self.preference_model = VLM_Labeler(task_description=task_description,
                                            example_frames_path=example_frames_path,
                                            example_response=example_response)
        self.num_calls = 0
        self.max_calls = max_calls
    
    def build_resnet_reward_model(self):
        from torchvision.models.resnet import ResNet
        from torchvision.models.resnet import BasicBlock
        model = nn.ModuleList([
            ResNet(BasicBlock, [2, 2, 2, 2], num_classes=1) for _ in range(self.num_ensemble_heads)
        ])
        return model

    def forward(self, state):
        rewards = self.reward_nets(state)
        rewards_mean = torch.mean(rewards, dim=0)
        rewards_std = torch.std(rewards, dim=0)
        return rewards_mean, rewards_std
    
    def bradley_terry_probability(self, segment0, segment1):
        r0, _ = self.forward(segment0)
        r1, _ = self.forward(segment1)
        logits = torch.stack([r0, r1], dim=1).squeeze(-1)
        probs = F.softmax(logits, dim=1)
        return probs[:, 1] 
    
    def compute_loss(self, segment0, segment1, preference):
        mask = (preference != -1).float()
        probs = self.bradley_terry_probability(segment0, segment1)
        target_probs = preference.float()
        log_probs = torch.log(probs + 1e-8) * target_probs + \
                    torch.log(1 - probs + 1e-8) * (1 - target_probs)
        loss = -torch.mean(log_probs * mask)
        return loss
      
    def update(self, num_epochs, batch_size, expert_ratio=0.5, save_reward_models=False, save_path=None):
        epoch_loss = 0
        for _ in range(num_epochs):
            segment0, segment1, preference = self.dataset.sample(batch_size, expert_ratio=expert_ratio)
            segment0, segment1, preference = segment0.to(self.device), segment1.to(self.device), preference.to(self.device)
            self.optimizer.zero_grad()
            loss = self.compute_loss(segment0, segment1, preference)
            loss.backward()
            self.optimizer.step()
            epoch_loss += loss.item()
        if save_reward_models:
            self.save_reward_models(save_path)
            self.save_preference_data("/global/scratch/users/r112358")
        return epoch_loss / (num_epochs)
        
    def get_rewards(self, frames, batch_size=16):
        frames = torch.tensor(frames, dtype=torch.float32).div(255.0).permute(0, 3, 1, 2)
        frames = frames.to(self.device)
        rewards = []
        rewards_std = []
        for i in range(0, frames.shape[0], batch_size):
            batch_frames = frames[i:i+batch_size]
            batch_rewards, batch_rewards_std = self.forward(batch_frames)
            rewards.append(batch_rewards.detach().cpu().numpy())
            rewards_std.append(batch_rewards_std.detach().cpu().numpy())
        return np.concatenate(rewards, axis=0).squeeze(-1), np.concatenate(rewards_std, axis=0).squeeze(-1)
    
    def add_preference_data(self, trajectory_buffer, add_preference=False, num_samples=20):
        frames = extract_frames(trajectory_buffer)
        self.dataset.add_frames(frames)
        if add_preference:
            preference_data = self.preference_model.sample_preference(self.dataset.expert_frames, self.dataset.online_frames, num_samples)
            self.dataset.add_preference(preference_data)
        self.dataset.get_preference_distribution(print=True)
        return num_samples if add_preference else 0
    
    def save_reward_models(self, path):
        os.makedirs(path, exist_ok=True)
        model_path = f"{path}/reward_model.pth"
        torch.save(self.reward_nets.state_dict(), model_path)
    
    def load_reward_models(self, path):
        os.makedirs(path, exist_ok=True)
        for i in range(self.num_ensemble_heads):
            model_path = f"{path}/reward_model_{i}.pth"
            lock_path = model_path + ".lock"
            with FileLock(lock_path):
                try:
                    self.reward_networks[i].load_state_dict(torch.load(model_path))
                except Exception as e:
                    print(f"Error loading reward model {i}: {e}")
                    
    def save_preference_data(self, path):
        self.dataset.save_preference_data(path)