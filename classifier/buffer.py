import numpy as np

class LabelBuffer:
    def __init__(self, action_horizon, max_size=100000):
        self.max_size = max_size
        self.obs = np.zeros((max_size, 1024))
        self.action = np.zeros((max_size, 7 * action_horizon))
        self.label = np.zeros((max_size))
        self.size = 0
        self.action_horizon = action_horizon
        
    def add(self, obs, action, result):
        self.obs[self.size] = obs
        self.action[self.size] = action
        self.label[self.size] = result
        self.size += 1
        if self.size >= self.max_size:
            self.size = 0
                
    def __len__(self):
        return self.size
    
    def sample(self, batch_size):
        batch_idx = np.random.randint(0, self.size, batch_size)
        return self.obs[batch_idx], self.action[batch_idx], self.label[batch_idx]