import numpy as np

class LabelBuffer:
    def __init__(self, action_horizon, max_size=10000000):
        self.max_size = max_size
        self.obs = np.zeros((max_size, 1024))
        self.action = np.zeros((max_size, 7 * action_horizon))
        self.label = np.zeros((max_size))
        self.val_obs = np.zeros((max_size, 1024))
        self.val_action = np.zeros((max_size, 7 * action_horizon))
        self.val_label = np.zeros((max_size))
        self.size = 0
        self.val_size = 0
        self.action_horizon = action_horizon
        
    def add(self, obs, action, result):
        self.obs[self.size] = obs
        self.action[self.size] = action
        self.label[self.size] = result
        self.size += 1
        if self.size >= self.max_size:
            self.size = 0

    def add_val(self, obs, action, result):
        self.val_obs[self.val_size] = obs
        self.val_action[self.val_size] = action
        self.val_label[self.val_size] = result
        self.val_size += 1
        if self.val_size >= self.max_size:
            self.val_size = 0
                
    def __len__(self):
        return self.size
    
    def sample(self, batch_size):
        batch_idx = np.random.randint(0, self.size, batch_size)
        return self.obs[batch_idx], self.action[batch_idx], self.label[batch_idx]
