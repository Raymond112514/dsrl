import torch
import numpy as np
import pickle

class PreferenceBuffer:
    PREFERENCE_MAP = {
        "frame 1": 0,
        "frame 2": 1,
        "indifferent": -1,
    }

    def __init__(self, 
                 max_size=100000,
                 image_shape=(128, 256, 3),
                 dtype=np.float32):
        self.frame1 = np.empty((max_size, *image_shape), dtype=dtype)
        self.frame2 = np.empty((max_size, *image_shape), dtype=dtype)
        self.preference = np.empty((max_size, 1), dtype=np.int64)
        self.size = 0 
        self.max_size = max_size
        self.sample_ptr = 0
        self.add_ptr = 0

    def __len__(self):
        return self.size
    
    def __getitem__(self, idx):
        return self.frame1[idx], self.frame2[idx], self.preference[idx]
    
    def add(self, frame1, frame2, preference):
        self.frame1[self.add_ptr] = frame1
        self.frame2[self.add_ptr] = frame2
        self.preference[self.add_ptr] = self.get_preference(preference)
        self.add_ptr = (self.add_ptr + 1) % self.max_size
        self.size = min(self.size + 1, self.max_size)

    def sample(self, batch_size, random=False):
        assert self.size > 0, "No data loaded in dataset."
        if random:
            expert_indices = np.random.choice(self.size, batch_size, replace=False)
        else:
            expert_indices = [(self.sample_ptr + i) % self.size for i in range(batch_size)]
        self.sample_ptr = (self.sample_ptr + batch_size) % self.size
        frame1 = torch.tensor(
            self.frame1[expert_indices], dtype=torch.float32
        ).permute(0, 3, 1, 2).div(255.0)
        frame2 = torch.tensor(
            self.frame2[expert_indices], dtype=torch.float32
        ).permute(0, 3, 1, 2).div(255.0)
        preference = torch.tensor(
            self.preference[expert_indices], dtype=torch.long
        ).squeeze(-1)
        return frame1, frame2, preference

    def get_preference(self, result):
        if result.lower() in self.PREFERENCE_MAP:
            return self.PREFERENCE_MAP[result.lower()]
        else:
            return -1

    def __iter__(self, batch_size=32):
        idx = 0
        while idx < self.size:
            end = min(idx + batch_size, self.size)
            batch_indices = np.arange(idx, end)
            frame1_batch = torch.from_numpy(self.frame1[batch_indices])
            frame2_batch = torch.from_numpy(self.frame2[batch_indices])
            preference_batch = torch.from_numpy(self.preference[batch_indices])
            yield frame1_batch, frame2_batch, preference_batch
            idx = end
            
    def save(self):
        with open("preference_buffer.pkl", "wb") as f:
            pickle.dump(self, f)
            
if __name__ == "__main__":
    import itertools
    buffer = PreferenceBuffer(max_size=100000, image_shape=(128, 256, 3))
    for i in range(100):
        buffer.add(np.zeros((128, 256, 3)), np.zeros((128, 256, 3)), i)
    buffer_iter = itertools.cycle(buffer)
    
    for i in range(1):
        frame1, frame2, preference = next(buffer_iter)
        print(preference)
        
    for i in range(100, 200):
        buffer.add(np.zeros((128, 256, 3)), np.zeros((128, 256, 3)), i)
        
    for i in range(20):
        frame1, frame2, preference = next(buffer_iter)
        print(preference)
