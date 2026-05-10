import numpy as np

class LabelBuffer:
    def __init__(self, obs_dim=1024, act_dim=28, action_horizon=4, max_size=10000000, gamma=0.5):
        self.max_size = max_size
        self.obs = np.zeros((max_size, obs_dim))
        self.action = np.zeros((max_size, act_dim))
        self.label = np.zeros((max_size))
        self.val_obs = np.zeros((max_size, obs_dim))
        self.val_action = np.zeros((max_size, act_dim))
        self.val_label = np.zeros((max_size))
        self.size = 0
        self.val_size = 0
        self.action_horizon = action_horizon
        self.gamma = gamma  # prob of drawing from negatives in the mixed half
        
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
    
    def _sample_from(self, pool, n):
        """Sample n indices from pool, with replacement only if necessary."""
        if len(pool) == 0:
            return np.array([], dtype=np.int64)
        return np.random.choice(pool, size=n, replace=(n > len(pool)))

    def sample(self, batch_size):
        if self.size == 0:
            raise ValueError("Cannot sample from an empty buffer.")

        labels = self.label[:self.size].astype(np.int64)
        idx1 = np.where(labels == 1)[0]  # positive indices
        idx0 = np.where(labels == 0)[0]  # negative indices
        all_idx = np.concatenate([idx1, idx0])

        # --- First half: always positive ---
        n_pos_half = batch_size // 2
        pos_half = self._sample_from(idx1 if len(idx1) > 0 else all_idx, n_pos_half)

        # --- Second half: per-entry gamma mixing ---
        n_mixed = batch_size - n_pos_half
        # Draw Bernoulli mask: True => sample negative, False => sample positive
        draw_neg = np.random.rand(n_mixed) < self.gamma
        n_neg_needed = int(draw_neg.sum())
        n_pos_needed = n_mixed - n_neg_needed

        neg_samples = self._sample_from(idx0 if len(idx0) > 0 else all_idx, n_neg_needed)
        pos_samples = self._sample_from(idx1 if len(idx1) > 0 else all_idx, n_pos_needed)

        # Interleave according to the mask
        mixed_half = np.empty(n_mixed, dtype=np.int64)
        mixed_half[draw_neg] = neg_samples
        mixed_half[~draw_neg] = pos_samples

        # --- Relabeling ---
        # First half: keep original label (1 for positives, 0 for negatives used as fallback)
        pos_half_labels = self.label[pos_half]
        # Second half: always 0 regardless of source
        mixed_half_labels = np.zeros(n_mixed)

        chosen = np.concatenate([pos_half, mixed_half])
        labels = np.concatenate([pos_half_labels, mixed_half_labels])

        shuffle = np.random.permutation(len(chosen))
        return self.obs[chosen[shuffle]], self.action[chosen[shuffle]], labels[shuffle]
