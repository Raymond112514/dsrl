import torch
import numpy as np
import pickle

class PreferenceBuffer:
    PREFERENCE_MAP = {
        "sequence 1": 0,
        "sequence 2": 1,
        "indifferent": -1,
    }

    def __init__(self, 
                 max_size=100000,
                 obs_shape=(6, 1024),
                 dtype=np.float32):
        self.obs1 = np.empty((max_size, *obs_shape), dtype=dtype)
        self.obs2 = np.empty((max_size, *obs_shape), dtype=dtype)
        self.preference = np.empty((max_size, 1), dtype=np.int64)
        self.size = 0 
        self.max_size = max_size
        self.sample_ptr = 0
        self.add_ptr = 0

    def __len__(self):
        return self.size
    
    def __getitem__(self, idx):
        return self.obs1[idx], self.obs2[idx], self.preference[idx]
    
    def add(self, obs1, obs2, preference):
        self.obs1[self.add_ptr] = obs1
        self.obs2[self.add_ptr] = obs2
        self.preference[self.add_ptr] = self.get_preference(preference)
        print(self.get_preference(preference))
        self.add_ptr = (self.add_ptr + 1) % self.max_size
        self.size = min(self.size + 1, self.max_size)

    def sample(self, batch_size, random=False):
        assert self.size > 0, "No data loaded in dataset."
        if random:
            indices = np.random.choice(self.size, batch_size, replace=False)
        else:
            indices = [(self.sample_ptr + i) % self.size for i in range(batch_size)]
        self.sample_ptr = (self.sample_ptr + batch_size) % self.size
        obs1 = torch.tensor(
            self.obs1[indices], dtype=torch.float32
        )
        obs2 = torch.tensor(
            self.obs2[indices], dtype=torch.float32
        )
        preference = torch.tensor(
            self.preference[indices], dtype=torch.long
        ).squeeze(-1)
        return obs1, obs2, preference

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
            obs1_batch = torch.from_numpy(self.obs1[batch_indices])
            obs2_batch = torch.from_numpy(self.obs2[batch_indices])
            preference_batch = torch.from_numpy(self.preference[batch_indices])
            yield obs1_batch, obs2_batch, preference_batch
            idx = end
            
    def save(self):
        with open("preference_buffer.pkl", "wb") as f:
            pickle.dump(self, f)

class TrajectoryBuffer:
    def __init__(self, max_size=100000):
        self.obs = []
        self.images = []
        self.max_size = max_size
        self.size = 0
        
    def add(self, obs, image):
        self.obs.append(obs)
        self.images.append(image)
        self.size += 1
        
    def sample(self, horizon=6):
        idx = np.random.randint(self.size)
        frame_idx = np.random.randint(len(self.images[idx])-horizon)
        return self.obs[idx][frame_idx:frame_idx+horizon], self.images[idx][frame_idx:frame_idx+horizon]

    def add_traj(self, traj):
        for data in traj:
            obs, images = [], []
            for transition in data:
                obs.append(transition['obs'])
                images.append(transition['image'])
            obs = np.array(obs)
            images = np.array(images)
            #print(obs.shape, images.shape)
            self.add(obs, images)

