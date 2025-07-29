# Copyright (c) Sudeep Dasari, 2023

# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.


import os
import pickle as pkl
import random
import shutil
import time

import numpy as np
import torch
import tqdm
from robobuf import ReplayBuffer as RB
from tensorflow.io import gfile
from torch.utils.data import Dataset, IterableDataset

from data4robotics.datasets import task_idx, demo_idx

# cache loading from the buffer list to half memory overhead
buf_cache = dict()
BUF_SHUFFLE_RNG = 3904767649
MAX_FUTURE_LEN = 200 #100
MAX_PAST_LEN = 200

# helper functions
_img_to_tensor = (
    lambda x: torch.from_numpy(x.copy()).permute((0, 3, 1, 2)).float() / 255
)
_to_tensor = lambda x: torch.from_numpy(x).float()


def _cached_load(path):
    global buf_cache

    if path in buf_cache:
        return buf_cache[path]

    with gfile.GFile(path, "rb") as f:
        buf = RB.load_traj_list(pkl.load(f))
    buf_cache[path] = buf
    return buf


def _get_imgs(t, cam_idx, past_frames):
    imgs = []
    while len(imgs) < past_frames + 1:
        imgs.append(t.obs.image(cam_idx)[None])

        if t.prev is not None:
            t = t.prev
    return np.concatenate(imgs, axis=0)


class IterableWrapper(IterableDataset):
    def __init__(self, wrapped_dataset, max_count=float("inf")):
        self.wrapped = wrapped_dataset
        self.ctr, self.max_count = 0, max_count

    def __iter__(self):
        self.ctr = 0
        return self

    def __next__(self):
        if self.ctr > self.max_count:
            raise StopIteration

        self.ctr += 1
        idx = int(np.random.choice(len(self.wrapped)))
        return self.wrapped[idx]


class RobobufReplayBuffer(Dataset):
    def __init__(
        self,
        buffer_path,
        transform=None,
        n_test_trans=500,
        mode="train",
        ac_chunk=1,
        cam_indexes=[0],
        goal_indexes=[],
        goal_geom_prob=0.01,
        past_frames=0,
        ac_dim=7,
        buffer_path2='None',
        repeat_buffer2=1,
    ):
        self.s_a_mask = None
        self.load_buffer(buffer_path, 
            transform=transform,
            n_test_trans=n_test_trans,
            mode=mode,
            ac_chunk=ac_chunk,
            cam_indexes=cam_indexes,
            goal_indexes=goal_indexes,
            goal_geom_prob=goal_geom_prob,
            past_frames=past_frames,
            ac_dim=ac_dim,
            repeat=1)
        if buffer_path2 != 'None':
            self.load_buffer(buffer_path2, 
                transform=transform,
                n_test_trans=n_test_trans,
                mode=mode,
                ac_chunk=ac_chunk,
                cam_indexes=cam_indexes,
                goal_indexes=goal_indexes,
                goal_geom_prob=goal_geom_prob,
                past_frames=past_frames,
                ac_dim=ac_dim,
                repeat=repeat_buffer2)
    
    def load_buffer(self,
        buffer_path,
        transform=None,
        n_test_trans=500,
        mode="train",
        ac_chunk=1,
        cam_indexes=[0],
        goal_indexes=[],
        goal_geom_prob=0.01,
        past_frames=0,
        ac_dim=7,
        repeat=1,
    ):
        assert mode in ("train", "test"), "Mode must be train/test"
        buf = _cached_load(buffer_path)
        assert len(buf) > n_test_trans, "Not enough transitions!"

        norm_file = os.path.join(os.path.dirname(buffer_path), "ac_norm.json")
        if os.path.exists(norm_file):
            shutil.copyfile(norm_file, "./ac_norm.json")

        # shuffle the list with the fixed seed
        # rng = random.Random(BUF_SHUFFLE_RNG)
        rng = random.Random(time.time())

        # get and shuffle list of buf indices
        index_list = list(range(len(buf)))
        rng.shuffle(index_list)

        # split data according to mode
        index_list = (
            index_list[n_test_trans:] if mode == "train" else index_list[:n_test_trans]
        )

        self.transform = transform
        if self.s_a_mask is None:
            self.s_a_mask = []

        self.cam_indexes = cam_indexes = list(cam_indexes)
        self.past_frames = past_frames
        print(f"Building {mode} buffer with cam_indexes={cam_indexes}")

        self.goal_geom_prob = goal_geom_prob
        self.goal_indexes = set(goal_indexes)
        assert all([g in self.cam_indexes for g in self.goal_indexes])

        for idx in tqdm.tqdm(index_list):
            t = buf[idx]

            loop_t, chunked_actions, loss_mask = t, [], []
            for _ in range(ac_chunk):
                chunked_actions.append(loop_t.action[None])
                loss_mask.append(1.0)

                if loop_t.next is None:
                    break
                loop_t = loop_t.next

            if len(chunked_actions) < ac_chunk:
                for _ in range(ac_chunk - len(chunked_actions)):
                    chunked_actions.append(chunked_actions[-1])
                    loss_mask.append(0.0)

            a_t = np.concatenate(chunked_actions, 0).astype(np.float32)
            assert ac_dim == a_t.shape[-1]

            loss_mask = np.array(loss_mask, dtype=np.float32)
            for _ in range(repeat):
                self.s_a_mask.append((t, a_t, loss_mask, loop_t))

    def __len__(self):
        return len(self.s_a_mask)

    def __getitem__(self, idx):
        step, a_t, loss_mask, goal = self.s_a_mask[idx]

        if self.goal_indexes:
            while np.random.uniform() > self.goal_geom_prob and goal.next is not None:
                goal = goal.next

        i_t, o_t = dict(), step.obs.state
        for idx, cam_idx in enumerate(self.cam_indexes):
            i_c = _get_imgs(step, cam_idx, self.past_frames)
            if self.goal_indexes:
                g_c = (
                    _get_imgs(goal, cam_idx, 0)
                    if cam_idx in self.goal_indexes
                    else np.zeros_like(i_c[:1])
                )
                i_c = np.concatenate((g_c, i_c), axis=0)

            i_c = _img_to_tensor(i_c)
            if self.transform is not None:
               i_c = self.transform(i_c)

            i_t[f"cam{idx}"] = i_c

        o_t, a_t = _to_tensor(o_t), _to_tensor(a_t)
        idx0 = task_idx[step.obs.obs['task_name']]
        idx1 = demo_idx[step.obs.obs['demo_key']]
        idx_t = step.obs.obs['traj_t']
        # future_t = step.obs.obs['future_states']
        # if future_t.shape[0] > MAX_FUTURE_LEN:
        #     future_t = future_t[0:MAX_FUTURE_LEN,:]
        #     future_len = MAX_FUTURE_LEN
        # else:
        #     future_len = future_t.shape[0]
        #     future_t = np.pad(future_t, ((0, MAX_FUTURE_LEN-future_t.shape[0]), (0,0)), mode='constant', constant_values=0)
        # future_t = _to_tensor(future_t)

        # try:
        #     past_t = step.obs.obs['past_states']
        #     if past_t.shape[0] > MAX_PAST_LEN:
        #         past_t = past_t[0:MAX_PAST_LEN,:]
        #         past_len = MAX_PAST_LEN
        #     else:
        #         past_len = past_t.shape[0]
        #         past_t = np.pad(past_t, ((0, MAX_PAST_LEN-past_t.shape[0]), (0,0)), mode='constant', constant_values=0)
        #     past_t = _to_tensor(past_t)
        # except:
        #     past_t, past_len, traj_t = None, None, None
        
        loss_mask = _to_tensor(loss_mask)[:, None].repeat((1, a_t.shape[-1]))
        assert (
            loss_mask.shape[0] == a_t.shape[0]
        ), "a_t and mask shape must be ac_chunk!"
        return (i_t, o_t), a_t, loss_mask, [idx0, idx1, idx_t] #, (future_t, future_len), (past_t, past_len)
