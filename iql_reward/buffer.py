import numpy as np
import torch
from torch import Tensor

# Optional: Named tuple for clarity
from typing import List, Tuple, Dict, Any, Union

TensorBatch = List[torch.Tensor]  # You can change this to a NamedTuple if desired

class ReplayBuffer:
    def __init__(
        self,
        state_dim: int,
        action_dim: int,
        buffer_size: int,
        device: str = "cpu",
    ):
        self._buffer_size = buffer_size
        self._pointer = 0
        self._size = 0

        self._states = torch.zeros(
            (buffer_size, state_dim), dtype=torch.float32, device=device
        )
        self._actions = torch.zeros(
            (buffer_size, action_dim), dtype=torch.float32, device=device
        )
        self._rewards = torch.zeros((buffer_size, 1), dtype=torch.float32, device=device)
        self._next_states = torch.zeros(
            (buffer_size, state_dim), dtype=torch.float32, device=device
        )
        self._dones = torch.zeros((buffer_size, 1), dtype=torch.float32, device=device)
        self._device = device

    def __len__(self):
        return self._size
    
    def _to_tensor(self, data: np.ndarray) -> torch.Tensor:
        return torch.tensor(data, dtype=torch.float32, device=self._device)

    def sample(self, batch_size: int) -> TensorBatch:
        def to_torch(x):
            if isinstance(x, np.ndarray):
                return torch.from_numpy(x).to(device=self._device)
            else:
                return torch.tensor(x, device=self._device)
        indices = np.random.randint(0, min(self._size, self._pointer), size=batch_size)
        states = self._states[indices]
        actions = self._actions[indices]
        rewards = self._rewards[indices]
        next_states = self._next_states[indices]
        dones = self._dones[indices]
        return [states, actions, rewards, next_states, dones]

    def load(self, transitions: List[Dict[str, Any]]):
        def to_torch(x):
            if isinstance(x, np.ndarray):
                return torch.from_numpy(x).to(device=self._device, dtype=torch.float32)
            else:
                return torch.tensor(x, device=self._device, dtype=torch.float32)

        for transition in transitions:
            self._states[self._pointer] = to_torch(transition['obs'])
            self._actions[self._pointer] = to_torch(transition['action'])
            self._rewards[self._pointer] = to_torch(transition['reward'])
            self._next_states[self._pointer] = to_torch(transition['next_obs'])
            self._dones[self._pointer] = to_torch(transition['done'])
            self._pointer = (self._pointer + 1) % self._buffer_size
            self._size = min(self._size + 1, self._buffer_size)

    def add(self, trajectory):
        def to_torch(x):
            if isinstance(x, np.ndarray):
                return torch.from_numpy(x).to(device=self._device)
            else:
                return torch.tensor(x, device=self._device)
        for i in range(len(trajectory)):
            data = trajectory[i]
            self._states[self._pointer] = to_torch(data['obs'])
            self._actions[self._pointer] = to_torch(data['action'])
            self._rewards[self._pointer] = to_torch(data['reward'])
            self._next_states[self._pointer] = to_torch(data['next_obs'])
            self._dones[self._pointer] = to_torch(data['done'])
            self._pointer = (self._pointer + 1) % self._buffer_size
            self._size = min(self._size + 1, self._buffer_size)
