import numpy as np

class LabelBuffer:
    def __init__(self, obs_dim, action_dim, sym=False, max_size=10000000):
        self.max_size = max_size
        self.obs = np.zeros((max_size, obs_dim))
        self.action = np.zeros((max_size, action_dim))
        # initialize to -1 (invalid)
        self.label = -1 * np.ones((max_size,))
        self.size = 0
        self.sym = sym

    def add(self, obs, action, result):
        self.obs[self.size] = obs
        self.action[self.size] = action
        self.label[self.size] = result  # must be 0 or 1
        self.size += 1
        if self.size >= self.max_size:
            self.size = 0
        #print(f"Updated size: {self.size}")

    def __len__(self):
        # only count valid entries
        return np.sum(self.label != -1)

    def sample(self, batch_size):
        valid_idx = np.where(self.label != -1)[0]
        n_valid = len(valid_idx)
        if n_valid == 0:
            raise ValueError("LabelBuffer is empty—no valid samples yet.")

        if not self.sym:
            replace = n_valid < batch_size
            batch_idx = np.random.choice(valid_idx, batch_size, replace=replace)
        else:
            idx_0 = np.where(self.label == 0)[0]
            idx_1 = np.where(self.label == 1)[0]

            if len(idx_0) == 0 and len(idx_1) == 0:
                raise ValueError("No labeled (0/1) samples available.")

            half = batch_size // 2

            if len(idx_0) < half:
                # take all from 0, fill rest with 1
                choice_0 = idx_0
                needed = batch_size - len(choice_0)
                choice_1 = np.random.choice(idx_1, needed, replace=len(idx_1) < needed)
            elif len(idx_1) < half:
                # take all from 1, fill rest with 0
                choice_1 = idx_1
                needed = batch_size - len(choice_1)
                choice_0 = np.random.choice(idx_0, needed, replace=len(idx_0) < needed)
            else:
                # both have enough
                choice_0 = np.random.choice(idx_0, half, replace=False)
                choice_1 = np.random.choice(idx_1, batch_size - half, replace=False)

            batch_idx = np.concatenate([choice_0, choice_1])

        np.random.shuffle(batch_idx)

        return (
            self.obs[batch_idx],
            self.action[batch_idx],
            self.label[batch_idx],
        )

