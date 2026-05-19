import numpy as np

class LabelBuffer:
    def __init__(self, obs_shape, action_shape, max_size=100000):
        self.max_size = max_size
        self.obs = np.zeros((max_size, obs_shape))
        self.action = np.zeros((max_size, action_shape))
        self.label = np.zeros((max_size))
        self.size = 0
        self.action_shape = action_shape
        
    def add(self, obs, action, result):
        self.obs[self.size] = obs
        self.action[self.size] = action
        self.label[self.size] = result
        self.size += 1
        if self.size >= self.max_size:
            self.size = 0
                
    def __len__(self):
        return self.size
    
    # def sample(self, batch_size):
    #     batch_idx = np.random.randint(0, self.size, batch_size)
    #     return self.obs[batch_idx], self.action[batch_idx], self.label[batch_idx]
    
    def sample(self, batch_size):
        # Get indices for positive and negative samples
        positive_idx = np.where(self.label[:self.size] > 0)[0]
        negative_idx = np.where(self.label[:self.size] <= 0)[0]
        
        target_per_class = batch_size // 2
        
        # Sample from positive class
        n_positive = min(len(positive_idx), target_per_class)
        if n_positive > 0:
            positive_samples = np.random.choice(positive_idx, size=n_positive, replace=False)
        else:
            positive_samples = np.array([], dtype=np.int64)
        
        # Sample from negative class
        n_negative = min(len(negative_idx), target_per_class)
        if n_negative > 0:
            negative_samples = np.random.choice(negative_idx, size=n_negative, replace=False)
        else:
            negative_samples = np.array([], dtype=np.int64)
        
        # Fill remaining slots with the other class if needed
        remaining = batch_size - len(positive_samples) - len(negative_samples)
        
        if remaining > 0:
            if len(positive_samples) < target_per_class:
                # Need more positive samples, fill with negative if available
                if len(negative_idx) > n_negative:
                    additional_negative = np.random.choice(
                        np.setdiff1d(negative_idx, negative_samples),
                        size=min(remaining, len(negative_idx) - n_negative),
                        replace=False
                    )
                    negative_samples = np.concatenate([negative_samples, additional_negative])
                    remaining -= len(additional_negative)
            
            if len(negative_samples) < target_per_class:
                # Need more negative samples, fill with positive if available
                if len(positive_idx) > n_positive:
                    additional_positive = np.random.choice(
                        np.setdiff1d(positive_idx, positive_samples),
                        size=min(remaining, len(positive_idx) - n_positive),
                        replace=False
                    )
                    positive_samples = np.concatenate([positive_samples, additional_positive])
                    remaining -= len(additional_positive)
        
        # Combine indices
        batch_idx = np.concatenate([positive_samples, negative_samples])
        
        # If still not enough, randomly sample from remaining indices
        if len(batch_idx) < batch_size:
            all_indices = np.arange(self.size)
            remaining_indices = np.setdiff1d(all_indices, batch_idx)
            if len(remaining_indices) > 0:
                additional = np.random.choice(
                    remaining_indices,
                    size=min(batch_size - len(batch_idx), len(remaining_indices)),
                    replace=False
                )
                batch_idx = np.concatenate([batch_idx, additional])
        
        # Shuffle the batch
        np.random.shuffle(batch_idx)
        
        return self.obs[batch_idx], self.action[batch_idx], self.label[batch_idx]