import numpy as np
import torch

def print_green(msg):
    print(f"\033[92m{msg}\033[0m")

class AlphaBuffer:
    def __init__(self, obs_dim, action_dim, alpha, max_size=1_000_000):
        self.max_size = int(max_size)
        self.alpha = float(alpha)

        self.pool1_obs = np.zeros((self.max_size, obs_dim), dtype=np.float32)
        self.pool1_action = np.zeros((self.max_size, action_dim), dtype=np.float32)

        self.pool2_obs = np.zeros((self.max_size, obs_dim), dtype=np.float32)
        self.pool2_action = np.zeros((self.max_size, action_dim), dtype=np.float32)

        self.neg_obs = np.zeros((self.max_size, obs_dim), dtype=np.float32)
        self.neg_action = np.zeros((self.max_size, action_dim), dtype=np.float32)

        self.pool1_ptr = 0
        self.pool2_ptr = 0
        self.neg_ptr = 0

        self.pool1_size = 0
        self.pool2_size = 0
        self.neg_size = 0

    def __len__(self):
        return self.pool1_size + self.pool2_size + self.neg_size

    def sample(self, batch_size):
        batch_size = int(batch_size)
        half = batch_size // 2
        pool2_cap = int(half * self.alpha)

        n_pos = min(self.pool1_size, half)
        n_pool2 = min(self.pool2_size, pool2_cap)
        n_neg = batch_size - n_pos - n_pool2

        if n_pos > 0:
            if n_pos == self.pool1_size:
                idx1 = np.arange(self.pool1_size)
            else:
                idx1 = np.random.choice(self.pool1_size, size=n_pos, replace=False)
            pos_obs = self.pool1_obs[idx1]
            pos_action = self.pool1_action[idx1]
            pos_labels = np.ones(n_pos, dtype=np.float32)
        else:
            pos_obs = self.pool1_obs[:0]
            pos_action = self.pool1_action[:0]
            pos_labels = np.zeros(0, dtype=np.float32)

        if n_pool2 > 0:
            if n_pool2 == self.pool2_size:
                idx2 = np.arange(self.pool2_size)
            else:
                idx2 = np.random.choice(self.pool2_size, size=n_pool2, replace=False)
            pool2_obs = self.pool2_obs[idx2]
            pool2_action = self.pool2_action[idx2]
            pool2_labels = np.zeros(n_pool2, dtype=np.float32)
        else:
            pool2_obs = self.pool2_obs[:0]
            pool2_action = self.pool2_action[:0]
            pool2_labels = np.zeros(0, dtype=np.float32)

        if n_neg > 0:
            if self.neg_size <= 0:
                raise ValueError("neg buffer is empty; expected it to have enough data.")
            idxn = np.random.randint(0, self.neg_size, size=n_neg)
            neg_obs = self.neg_obs[idxn]
            neg_action = self.neg_action[idxn]
            neg_labels = np.zeros(n_neg, dtype=np.float32)
        else:
            neg_obs = self.neg_obs[:0]
            neg_action = self.neg_action[:0]
            neg_labels = np.zeros(0, dtype=np.float32)

        obs_np = np.concatenate([pos_obs, pool2_obs, neg_obs], axis=0)
        action_np = np.concatenate([pos_action, pool2_action, neg_action], axis=0)
        label_np = np.concatenate([pos_labels, pool2_labels, neg_labels], axis=0)
        return obs_np, action_np, label_np

    def add(self, obs, action, label, pool_idx=None):
        obs = np.asarray(obs, dtype=np.float32)
        action = np.asarray(action, dtype=np.float32)

        if label == 1:
            if pool_idx == 1:
                self.pool1_obs[self.pool1_ptr] = obs
                self.pool1_action[self.pool1_ptr] = action
                self.pool1_ptr = (self.pool1_ptr + 1) % self.max_size
                self.pool1_size = min(self.pool1_size + 1, self.max_size)
            else:
                self.pool2_obs[self.pool2_ptr] = obs
                self.pool2_action[self.pool2_ptr] = action
                self.pool2_ptr = (self.pool2_ptr + 1) % self.max_size
                self.pool2_size = min(self.pool2_size + 1, self.max_size)
        else:
            self.neg_obs[self.neg_ptr] = obs
            self.neg_action[self.neg_ptr] = action
            self.neg_ptr = (self.neg_ptr + 1) % self.max_size
            self.neg_size = min(self.neg_size + 1, self.max_size)

