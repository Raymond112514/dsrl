import numpy as np
import pickle
from scipy.spatial.distance import cdist
import os

data_good = np.load('/home/ajwagen/research/exploratory_bc/dppo_modified/log/robomimic/square/train.npz')
data_test = np.load('/home/ajwagen/research/exploratory_bc/dppo_modified/log/robomimic/square_traj_data/train.npz')

# norm_good = np.load('/home/ajwagen/research/exploratory_bc/dppo_modified/log/robomimic/can/normalization.npz')
# norm_test = np.load('/home/ajwagen/research/exploratory_bc/dppo_modified/log/robomimic/can_test/normalization.npz')

s_good = data_good['states'][:,0:2]
s_test = data_test['states'][:,0:2]
distances = cdist(s_good, s_test, metric='euclidean')
min_dist = np.min(distances, axis=0)
print(np.max(min_dist))
min_dist_idx = np.argmin(distances, axis=0)
distances[min_dist_idx, np.arange(distances.shape[1])] = 100
print(distances.min())

s_good = data_good['states'][:,0:2]
s_test = data_test['states_next'][:,0:2]
distances = cdist(s_good, s_test, metric='euclidean')
min_dist = np.min(distances, axis=0)
print(np.max(min_dist))
min_dist_idx2 = np.argmin(distances, axis=0)
distances[min_dist_idx2, np.arange(distances.shape[1])] = 100
print(distances.min())

states = data_good['states'][min_dist_idx]
next_states = data_good['states'][min_dist_idx2]
# actions = data_good['actions'][min_dist_idx]
actions = data_test['actions']
traj_lengths = data_test['traj_lengths']

train_save_path = os.path.join("/home/ajwagen/research/exploratory_bc/dppo_modified/log/robomimic/square_traj_data", "train_offline.npz")
np.savez_compressed(
    train_save_path,
    states=states,
    states_next=next_states,
    actions=actions,
    traj_lengths=traj_lengths,
    terminals=data_test['terminals'],
    rewards=data_test['rewards'],
)

