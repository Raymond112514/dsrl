import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from tqdm import tqdm
import multiprocessing
import time
import hydra
import yaml
from pathlib import Path
    

class FeedforwardNet(nn.Module):
    '''
    Random neural net implementation of feature vector (phi(s) in paper)
    '''
    def __init__(self, state_dim, dim_out, dim_hidden):
        super(FeedforwardNet, self).__init__()
        self.fc1 = nn.Linear(state_dim, dim_hidden).requires_grad_(False)
        self.fc2 = nn.Linear(dim_hidden, dim_hidden).requires_grad_(False)
        self.fc3 = nn.Linear(dim_hidden, dim_out).requires_grad_(False)
        self.dim_hidden = dim_hidden
        self.apply(self._init_weights)

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            module.weight.data.normal_(mean=0.0, std=0.5 / np.sqrt(self.dim_hidden))
            if isinstance(module, nn.Linear) and module.bias is not None:
                module.bias.data.zero_()

    def forward(self, states):
        hidden1 = torch.tanh(self.fc1(states))
        hidden2 = torch.tanh(self.fc2(hidden1))
        out = self.fc3(hidden2)
        return out.detach()
    

class CosineBasis(nn.Module):
    '''
    Random cosine implementation of feature vector (phi(s) in paper)
    '''
    def __init__(self, state_dim, dim_out, dim_hidden, device, exp_state_coords=None):
        super(CosineBasis, self).__init__()
        self.weights = torch.randn(state_dim, dim_out).to(device=device)
        self.biases = torch.rand(dim_out).to(device=device)
        self.exp_state_coords = exp_state_coords

    def forward(self, states):
        if self.exp_state_coords is not None:
            if len(states.shape) == 3:
                states = states[:,:,self.exp_state_coords]
                # norm_states = torch.norm(states, dim=2)
                # norm_states = norm_states[:,:,None].repeat(1,1,len(self.exp_state_coords))
                # states = states / norm_states
            else:
                states = states[:,self.exp_state_coords]
                # norm_states = torch.norm(states, dim=1)
                # norm_states = norm_states[:,None].repeat(1,len(self.exp_state_coords))
                # states = states / norm_states
        feat = states @ self.weights
        return torch.cos(feat + self.biases)
    
    def state_dict(self):
        return dict(weights=self.weights.detach().clone().cpu(), biases=self.biases.detach().clone().cpu())
    


class Identity(nn.Module):
    '''
    Identity map implementation of feature vector (phi(s) in paper)
    '''
    def __init__(self, device):
        self.device = device
        super(Identity, self).__init__()

    def forward(self, states):
        return states
    
    def state_dict(self):
        return dict()
    

class MazeCounts(nn.Module):
    '''
    Count-based implementation of feature vector (phi(s) in paper) for D4RL Antmaze medium or Pointmaze medium.
    Encodes state into one-hot feature vector corresponding to which point in maze "grid" the agent is in.
    '''
    def __init__(self, device, odim=29):
        self.device = device
        super(MazeCounts, self).__init__()

        self.width = 6
        self.feat_dim = self.width**2
        if odim == 29:
            self.min_val = -2
            self.max_val = 22
            self.state_mean = torch.tensor([12.157743, 13.038542]).to(device=device)
            self.state_std = torch.tensor([6.941051, 6.088726]).to(device=device)
        elif odim == 4:
            self.min_val = 0
            self.max_val = 7
            self.state_mean = torch.tensor([3.5092521, 3.4765592]).to(device=device)
            self.state_std = torch.tensor([1.3371089, 1.521021]).to(device=device)

    def forward(self, states):
        if len(states.shape) == 2:
            states = states[:,None]
            output_dim = 2
        else:
            output_dim = 3
        states = states[:,:,0:2]
        states = self.state_std * states + self.state_mean
        state_idx = ((states - self.min_val) / (self.max_val - self.min_val) * self.width).to(dtype=torch.int)
        feat = torch.zeros(states.shape[0], states.shape[1], self.feat_dim).to(device=self.device)
        idx1 = torch.arange(states.shape[0]).unsqueeze(1).expand(-1, states.shape[1]).to(dtype=torch.int)
        idx2 = torch.arange(states.shape[1]).unsqueeze(0).expand(states.shape[0], -1).to(dtype=torch.int)
        on_idx = (state_idx[:,:,0]*self.width + state_idx[:,:,1]).to(dtype=torch.long)
        feat[idx1,idx2,on_idx] = 1
        if output_dim == 2:
            feat = feat[:,0]
        return feat
    
    def state_dict(self):
        return dict()


class LinearExpReward:
    '''
    Class for handling RTG calculation (cov in paper)
    '''
    def __init__(self, d_state, d_hidden=128, d_out=32, state_mean=None, state_std=None, 
                 device='cpu', reward_normalization=[1,100], wst=None, noise_std=0.1,
                 update_stats_traj=True, net_type="nn", rtg_final_coverage=False, exp_state_coords=None,
                 normalize_future_len=-1, num_batch=1, normalize_time=True, reward_lambda=1, dtype=torch.float32,
                 only_final_state=False, rew_hist_type=0):
        if net_type == "nn":
            self.network = FeedforwardNet(d_state, d_out, d_hidden)
            self.network = self.network.eval()
        elif net_type == "cos":
            self.network = CosineBasis(d_state, d_out, d_hidden, device, exp_state_coords=exp_state_coords)
        elif net_type == "identity":
            self.network = Identity(device)
        elif net_type == "maze_counts":
            self.network = MazeCounts(device, d_state)
        self.network.to(device=device)
        self.network.eval()
        if wst is None:
            self.wst = torch.randn(d_out).to(device)
        else:
            self.wst = wst.to(device)
        self.d_state = d_state
        self.d_out = d_out
        self.state_mean = state_mean
        self.state_std = state_std
        self.device = device
        self.reward_normalization = reward_normalization
        self.noise_std = torch.tensor(noise_std, dtype=dtype)
        self.update_stats_traj = update_stats_traj
        self.rtg_final_coverage = rtg_final_coverage
        self.normalize_future_len = torch.tensor(normalize_future_len)
        self.normalize_time = normalize_time
        self.reward_lambda = reward_lambda
        self.dtype = dtype
        self.only_final_state = only_final_state
        self.rew_hist_type = rew_hist_type

        self.cov_inv = torch.eye(d_out).to(device, dtype=dtype)
        self.process = torch.zeros(d_out).to(device, dtype=dtype)
        self.what = torch.zeros(d_out).to(device, dtype=dtype)
        self.hist_cov = torch.zeros(d_out, d_out).to(device, dtype=dtype)
        self.cov = torch.zeros(d_out, d_out).to(device, dtype=dtype)
        self.num_batch = num_batch
        if num_batch > 1:
            self.cov = torch.eye(d_out).to(device, dtype=dtype)
            self.cov = self.cov[None,:,:].repeat(num_batch, 1, 1)
            self.hist_cov = torch.eye(d_out).to(device, dtype=dtype)
            self.hist_cov = self.hist_cov[None,:,:].repeat(num_batch, 1, 1)

    def set_device(self, device):
        self.device = device
        self.network = self.network.to(device=device)
        self.wst = self.wst.to(device=device)
        self.reset_estimate()

    '''
    Following functions are only used in eval code
    '''
    def update_bonus_batch(self, state):
        phi = self.network(state)
        self.count += 1
        phi_outer = torch.einsum('bi,bj->bij', phi, phi)
        self.cov = self.cov + phi_outer
        return 0, phi

    def get_update_bonus(self, state):
        if self.num_batch > 1 or len(state.shape) > 1:
            return self.update_bonus_batch(state)
        if self.state_mean is None:
            normalized_state = state
        else:
            normalized_state = (state - self.state_mean) / self.state_std
        normalized_state = torch.tensor(normalized_state, dtype=torch.float32, device=self.device)
        phi = self.network(normalized_state)
        self.count += 1
        return self.get_update_bonus_phi(phi), phi

    def get_update_bonus_phi(self, phi):
        if self.num_batch == 1:
            reward = torch.abs(self.wst.T @ phi.T - self.what.T @ phi.T)
            y = self.wst.T @ phi.T + self.noise_std*torch.randn(1).to(device=phi.device)
        else:
            reward = torch.abs(self.wst.T @ phi - self.what.T @ phi)
            y = self.wst.T @ phi + self.noise_std*torch.randn(1).to(device=phi.device)
        self.cov += torch.outer(phi, phi)
        cov_inv_phi = self.cov_inv @ phi
        self.cov_inv = self.cov_inv - torch.outer(cov_inv_phi, cov_inv_phi) / (1 + phi.T @ cov_inv_phi)
        self.process = self.process + phi * y
        self.what = self.cov_inv @ self.process
        reward = (reward - self.reward_normalization[0]) / self.reward_normalization[1]        
        return reward
    
    def get_coverage(self):
        if self.num_batch > 1:
            coverage = np.zeros(self.num_batch)
            for i in range(self.num_batch):
                coverage[i] = torch.trace(torch.linalg.inv(self.cov[i])) * torch.tensor(self.count).to(device=self.device)
                coverage[i] = (coverage[i] - self.reward_normalization[0]) / self.reward_normalization[1]
            return coverage
        coverage = torch.trace(self.cov_inv) * torch.tensor(self.count).to(device=self.device)
        coverage = coverage.detach().cpu().numpy()
        return (coverage - self.reward_normalization[0]) / self.reward_normalization[1]
    
    def update_history(self, normalized_state):
        if self.state_mean is None:
            normalized_state = state
        else:
            normalized_state = (state - self.state_mean) / self.state_std
        normalized_state = torch.tensor(normalized_state, dtype=torch.float32, device=self.device)
        phi = self.network(normalized_state)
        self.hist_cov = self.hist_cov + torch.outer(phi, phi)
        # hist_cov_inv = torch.linalg.inv(self.hist_cov + torch.eye(self.d_out).to(device=self.device))
        hist_cov_inv = torch.zeros(self.num_batch, self.d_out**2)
        for i in range(self.num_batch):
            temp = torch.linalg.inv(self.hist_cov[i])
            hist_cov_inv[i,:] = temp.flatten()
        # return self.hist_cov.reshape(self.d_out**2)
        return hist_cov_inv.reshape(self.d_out**2)

    def update_history_d4rl(self, state):
        phi = self.network(state)
        if self.num_batch > 1:
            phi_outer = torch.einsum('bi,bj->bij', phi, phi)
            self.hist_cov_d4rl = self.hist_cov_d4rl + phi_outer
        else:
            self.hist_cov_d4rl = self.hist_cov_d4rl + torch.outer(phi, phi)
        return self.hist_cov_d4rl

    def get_history(self):
        hist_cov_inv = torch.linalg.inv(self.hist_cov + torch.eye(self.d_out).to(device=self.device))
        return hist_cov_inv.reshape(self.d_out**2)

    def get_features(self, states):
        return self.network(states)

    def reset_estimate(self):
        self.cov_inv = torch.eye(self.d_out).to(self.device, dtype=self.dtype)
        self.process = torch.zeros(self.d_out).to(self.device, dtype=self.dtype)
        self.what = torch.zeros(self.d_out).to(self.device, dtype=self.dtype)
        self.hist_cov = torch.zeros(self.d_out, self.d_out).to(self.device, dtype=self.dtype)
        self.hist_cov_d4rl = torch.zeros(self.hist_cov.shape).to(self.device, dtype=self.dtype)
        self.count = 0
        if self.num_batch > 1:
            self.cov = torch.eye(self.d_out).to(self.device, dtype=self.dtype)
            self.cov = self.cov[None,:,:].repeat(self.num_batch, 1, 1)
            self.hist_cov = torch.eye(self.d_out).to(self.device, dtype=self.dtype)
            self.hist_cov = self.hist_cov[None,:,:].repeat(self.num_batch, 1, 1)
            self.hist_cov_d4rl = torch.zeros(self.hist_cov.shape).to(self.device, dtype=self.dtype)
    
    '''
    Functions for computing RTG of batch of data in training
    '''
    def process_batch(self, hist, states, hist_len, traj_len):
        '''
        Process batch of data for Libero. Only main difference with D4RL implementation is the format of the 
        data. See more detailed comments in D4RL implementation below.
        '''
        # state0 = states[:,0,:]
        # hist = hist - state0[:,None].repeat(1,hist.shape[1],1)
        # states = states - state0[:,None].repeat(1,states.shape[1],1)
        B, T, d = states.shape
        phi_states = self.network(states)
        wst_dev = self.wst.clone()
        wst_dev = wst_dev.to(device=self.device, dtype=self.dtype)
        inv_cov = torch.eye(self.d_out).to(device=self.device, dtype=self.dtype)
        inv_cov = inv_cov[None,:,:]
        inv_cov = inv_cov.repeat(B,1,1)
        hist_cov_inv = torch.zeros(inv_cov.shape).to(device=self.device, dtype=self.dtype)
        rtg = torch.zeros(B).to(device=self.device, dtype=self.dtype)
        what = torch.zeros(B,self.d_out).to(device=self.device, dtype=self.dtype)
        process = torch.zeros(B,self.d_out).to(device=self.device, dtype=self.dtype)
        if hist is not None:
            phi_hist = self.network(hist)
            _, T_hist, _ = hist.shape
            for t in range(T_hist):
                on_idx = np.nonzero(hist_len > t)[0]
                off_idx = np.nonzero(hist_len <= t)[0]
                if np.sum(on_idx) == 0:
                    break
                obs = phi_hist[on_idx,t,:] @ wst_dev
                obs = obs + self.noise_std*torch.randn(obs.shape).to(device=self.device, dtype=self.dtype)
                process[on_idx] = process[on_idx] + phi_hist[on_idx,t,:] * obs[:,None]
                phi_t = phi_hist[:,t,:]
                phi_t[off_idx] = 0
                cov_inv_phi = torch.einsum('bij,bj->bi', inv_cov, phi_t)
                cov_inv_phi_outer = torch.einsum('bi,bj->bij', cov_inv_phi, cov_inv_phi)
                denom = torch.einsum('bi,bi->b',cov_inv_phi,phi_t) + torch.ones(B).to(device=self.device, dtype=self.dtype)
                inv_cov = inv_cov - cov_inv_phi_outer / denom[:,None,None]
                what = torch.einsum('bij,bj->bi', inv_cov, process)
        hist_cov_inv = inv_cov
        for t in range(T):
            phi_t = phi_states[:,t,:]
            mask_t = (t <= traj_len)
            mask_t = torch.tensor(mask_t).to(device=self.device)
            phi_t = torch.multiply(phi_t, mask_t[:,None].repeat(1, phi_t.shape[1]))
            if torch.sum(mask_t) == 0:
                break
            # reward = torch.abs(phi_t @ wst_dev - torch.einsum('bi,bi->b', what, phi_t))
            # if t == 0:
                # reward_state = reward
            # reward = torch.mul(reward, mask_t)
            # rtg = rtg + torch.mul((reward - self.reward_normalization[0]) / self.reward_normalization[1], mask_t)
            cov_inv_phi = torch.einsum('bij,bj->bi', inv_cov, phi_t)
            cov_inv_phi_outer = torch.einsum('bi,bj->bij', cov_inv_phi, cov_inv_phi)
            bonus = torch.einsum('bi,bi->b', cov_inv_phi, phi_t)
            if self.only_final_state:
                bonus[t < traj_len] = 0
            rtg += torch.sqrt(bonus)
            if (self.update_stats_traj or self.rtg_final_coverage) and not self.only_final_state:
                # obs = phi_t @ wst_dev
                # obs = obs + self.noise_std*torch.randn(obs.shape).to(device=self.device, dtype=self.dtype)
                # process = process + phi_t * obs[:,None]
                denom = bonus + torch.ones(B).to(device=self.device, dtype=self.dtype)
                inv_cov = inv_cov - cov_inv_phi_outer / denom[:,None,None]
                # what = torch.einsum('bij,bj->bi', inv_cov, process)
        if self.rtg_final_coverage:
            rtg = torch.einsum('bii->b', inv_cov)
            total_len = torch.tensor(hist_len) + traj_len + 1
            rtg = torch.mul(rtg, total_len.to(device=rtg.device, dtype=self.dtype))
            rtg = (rtg - self.reward_normalization[0]) / self.reward_normalization[1]
            rtg = rtg.to(dtype=self.dtype)
        # else:
            # rtg = torch.divide(rtg, traj_len.to(device=self.device, dtype=self.dtype))
        return rtg, torch.zeros(0), hist_cov_inv, phi_states, phi_hist
    
    def process_batch_d4rl(self, hist, states, hist_len, traj_start, traj_stop, compute_features=True):
        B, T, d = states.shape
        idx_all = np.linspace(0, B-1, B).astype(int)

        # compute features for states (if not computed already)
        if compute_features:
            phi_states = self.network(states)
        else:
            phi_states = states

        # initialize covariance to scaled identity
        inv_cov = self.reward_lambda * torch.eye(self.d_out).to(device=self.device, dtype=self.dtype)
        inv_cov = inv_cov[None,:,:]
        inv_cov = inv_cov.repeat(B,1,1)
        hist_cov_inv = torch.zeros(inv_cov.shape).to(device=self.device, dtype=self.dtype)
        rtg = torch.zeros(B).to(device=self.device, dtype=self.dtype)

        # compute covariance for history
        if hist is not None:
            if compute_features:
                phi_hist = self.network(hist)
            else:
                phi_hist = hist
            _, T_hist, _ = hist.shape
            for t in range(T_hist):
                on_idx = np.nonzero(hist_len > t)[0]
                off_idx = np.nonzero(hist_len <= t)[0]
                if np.sum(on_idx) == 0:
                    break
                phi_t = phi_hist[:,t,:]
                phi_t[off_idx] = 0
                
                # vectorized implementation of Sherman-Morrison formula
                cov_inv_phi = torch.einsum('bij,bj->bi', inv_cov, phi_t)
                cov_inv_phi_outer = torch.einsum('bi,bj->bij', cov_inv_phi, cov_inv_phi)
                denom = torch.einsum('bi,bi->b',cov_inv_phi,phi_t) + torch.ones(B).to(device=self.device)
                inv_cov = inv_cov - cov_inv_phi_outer / denom[:,None,None]
        hist_cov_inv = inv_cov
        if self.rew_hist_type == 1:
            rew_hist = torch.einsum('bii->b', hist_cov_inv)
        elif self.rew_hist_type == 2:
            phi_last = phi_states[idx_all, traj_stop]
            cov_inv_phi = torch.einsum('bij,bj->bi', hist_cov_inv, phi_last)
            rew_hist = torch.einsum('bi,bi->b', cov_inv_phi, phi_last)
        # update covariance based on future trajectory
        for t in range(T):
            state_idx_all = traj_start + t
            on_idx = np.nonzero(state_idx_all < traj_stop)[0]
            off_idx = np.nonzero(state_idx_all >= traj_stop)[0]
            state_idx_all[off_idx] = 0

            if np.sum(on_idx) == 0:
                break
            state_idx = state_idx_all[on_idx]
            if self.normalize_future_len > 0:
                phi_t = phi_states[idx_all,state_idx_all,:] * torch.sqrt(self.normalize_future_len)
            else:
                phi_t = phi_states[idx_all,state_idx_all,:]
            phi_t[off_idx] = 0
            cov_inv_phi = torch.einsum('bij,bj->bi', inv_cov, phi_t)
            cov_inv_phi_outer = torch.einsum('bi,bj->bij', cov_inv_phi, cov_inv_phi)
            bonus = torch.einsum('bi,bi->b', cov_inv_phi, phi_t)
            if t == 0 and self.rew_hist_type == 0:
                rew_hist = bonus.clone()
            if self.only_final_state:
                not_final_idx = np.nonzero(state_idx_all != traj_stop - 1)[0]
                bonus[not_final_idx] = 0
                rtg += torch.sqrt(bonus)
            if (self.update_stats_traj or self.rtg_final_coverage) and not self.only_final_state:
                denom = bonus + torch.ones(B).to(device=self.device)
                inv_cov = inv_cov - cov_inv_phi_outer / denom[:,None,None]
        traj_len = traj_stop - traj_start
        if self.normalize_time:
            if self.rtg_final_coverage:
                # compute trace of inverse covariance
                rtg = torch.einsum('bii->b', inv_cov)

                # scale by length of trajectory
                if self.normalize_future_len > 0:
                    total_len = torch.tensor(hist_len) + torch.tensor(traj_len) * self.normalize_future_len
                else:
                    total_len = torch.tensor(hist_len) + traj_len
                rtg = torch.mul(rtg, total_len.to(device=rtg.device))
                rtg = (rtg - self.reward_normalization[0]) / self.reward_normalization[1]
                rtg = rtg.to(dtype=torch.float)
        return rtg, rew_hist, hist_cov_inv, phi_states, phi_hist
    

        




