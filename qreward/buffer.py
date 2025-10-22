import numpy as np

class LabelBuffer:
    def __init__(self, max_size=10000000, gamma=1):
        self.max_size = max_size
        self.obs = np.zeros((max_size, 1024))
        self.action = np.zeros((max_size, 28))
        self.label = np.zeros((max_size))
        self.size = 0
        self.gamma = gamma

    def add(self, trajectory):
        T = len(trajectory)
        returns = np.zeros(T)
        G = 0.0
        for t in reversed(range(T)):
            G = trajectory[t]["reward"] + self.gamma * G
            returns[t] = G
        for t in range(T-1):
            self.obs[self.size] = trajectory[t]["obs"]
            self.action[self.size] = trajectory[t]["action"]
            self.label[self.size] = returns[t+1]
            self.size += 1
            if self.size >= self.max_size:
                self.size = 0

    def __len__(self):
        return self.size
    
    def sample(self, batch_size):
        batch_idx = np.random.randint(0, self.size, batch_size)
        return self.obs[batch_idx], self.action[batch_idx], self.label[batch_idx]
