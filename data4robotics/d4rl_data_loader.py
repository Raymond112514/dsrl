import numpy as np
import torch


class Data:
    '''
    Class to handle data loading for D4RL Antmaze and Pointmaze
    '''
    def __init__(self, 
                 dataset, 
                 exp_reward, 
                 max_ep_len, 
                 device, 
                 max_hist_len,
                 rand_hist_len,
                 use_goals,
                 rtg_conditioning=False,
                 exp_conditioning='linear', 
                 history_data_type='random',
                 history_data_format='statefeat',
                 future_len_mode=0,
                 concat_goal=False,
                 goal_diff=False,
                 normalize_data=True,
                 normalize_rtg_data=True,
                 discrete_actions=False,
                 action_grid_size=8,
                 ac_chunk=1,
                 split_trajectory=False,
                 use_timeouts=True,
            ):
        self.dataset = dataset
        self.max_len = max_ep_len
        self.max_hist_len = max_hist_len
        self.rand_hist_len = rand_hist_len
        self.exp_conditioning = exp_conditioning
        self.rtg_conditioning = rtg_conditioning
        self.exp_reward = exp_reward
        self.feat_dim = exp_reward.d_out
        self.act_dim = dataset['actions'].shape[1]
        self.state_dim = dataset['observations'].shape[1]
        self.goal_dim = 2
        self.device = device
        self.use_goals = use_goals
        self.history_data_type = history_data_type
        self.concat_goal = concat_goal
        self.goal_diff = goal_diff
        self.normalize_data = normalize_data
        self.normalize_rtg_data = normalize_rtg_data
        self.future_len_mode = future_len_mode
        self.ac_chunk = ac_chunk
        self.split_trajectory = split_trajectory
        self.history_data_format = history_data_format
        self.use_timeouts = use_timeouts

        self.states = dataset['observations']
        self.state_mean = np.mean(self.states, axis=0)
        self.state_std = np.std(self.states, axis=0) + 1e-6
        if not self.normalize_data:
            self.state_mean = np.zeros_like(self.state_mean)
            self.state_std = np.ones_like(self.state_std)
        self.discrete_actions = discrete_actions
        if discrete_actions:
            if False:
                self.actions = self.discretize_actions(dataset['actions'][0:5000], action_grid_size, self.act_dim)
            else:
                self.actions = self.discretize_actions(dataset['actions'], action_grid_size, self.act_dim)
        else:
            self.actions = dataset['actions']
        self.num_timesteps = self.actions.shape[0]

        self.split_traj()
        self.compute_features()

        self.train_val_split = True
        self.val_idx = []
        self.train_idx = []
        for i in range(self.states_split.shape[0]):
            if np.mod(i, 100) == 0:
                self.val_idx.append(i)
            else:
                self.train_idx.append(i)

        self.max_loaded = 3*4*4096
        self.loaded_idx = self.max_loaded + 1
        self.loaded_type = 'none'

    
    def compute_features(self):
        '''
        Pre-compute features for all states (phi(s) in the paper). Helpful in particular if using a neural-network for features
        '''
        self.states_split_features = []
        for i in range(self.states_split.shape[0]):
            states = self.states_split[i]
            if self.normalize_rtg_data:
                states = (states - self.state_mean) / self.state_std
            states = torch.tensor(states).to(device=self.device)
            self.states_split_features.append(self.exp_reward.get_features(states))
        self.states_split_features = torch.stack(self.states_split_features, dim=0)
        self.states_features_all = self.states_split_features.reshape(-1, self.states_split_features.shape[-1])

    def get_batch(self, batch_size, train=True):
        '''
        Get fresh batch of data for training. If the data has already been loaded, just return the next batch, otherwise load new data.
        '''
        if (self.loaded_idx + batch_size >= self.max_loaded) or (train and self.loaded_type == 'val') or (not train and self.loaded_type == 'train'):
            if self.split_trajectory:
                self.s_loaded, self.a_loaded, self.a_alt_loaded, self.mask_loaded, self.rtg_loaded, self.g_loaded, self.phi_hist_loaded, \
                    self.hist_len_loaded, self.phi_states_loaded, self.traj_len_loaded, self.hist_cov_inv_loaded, \
                    self.timestep_loaded, self.rew_hist_loaded = self.load_batch(batch_size=self.max_loaded, train=train)
            else:
                self.s_loaded, self.a_loaded, self.a_alt_loaded, self.mask_loaded, self.rtg_loaded, self.g_loaded, self.phi_hist_loaded, \
                    self.hist_len_loaded, self.phi_states_loaded, self.traj_len_loaded, self.hist_cov_inv_loaded, \
                    self.timestep_loaded, self.rew_hist_loaded = self.load_batch_continuous(batch_size=self.max_loaded, train=train)
            self.loaded_idx = 0
            if train:
                self.loaded_type = 'train'
            else:
                self.loaded_type = 'val'
        s = self.s_loaded[self.loaded_idx:self.loaded_idx+batch_size]
        a = self.a_loaded[self.loaded_idx:self.loaded_idx+batch_size]
        a_alt = self.a_alt_loaded[self.loaded_idx:self.loaded_idx+batch_size]
        if self.rtg_conditioning:
            rtg = self.rtg_loaded[self.loaded_idx:self.loaded_idx+batch_size]
            # rew_hist = self.rew_hist_loaded[self.loaded_idx:self.loaded_idx+batch_size]
            # h = self.phi_hist_loaded[self.loaded_idx:self.loaded_idx+batch_size]
            # phi_states = self.phi_states_loaded[self.loaded_idx:self.loaded_idx+batch_size]
            # hist_cov_inv = self.hist_cov_inv_loaded[self.loaded_idx:self.loaded_idx+batch_size]
        else:
            rtg = None
        rew_hist = None
        h = None
        phi_states = None
        hist_cov_inv = None
        g = self.g_loaded[self.loaded_idx:self.loaded_idx+batch_size]
        hist_len = self.hist_len_loaded[self.loaded_idx:self.loaded_idx+batch_size]
        traj_len = self.traj_len_loaded[self.loaded_idx:self.loaded_idx+batch_size]
        mask = self.mask_loaded[self.loaded_idx:self.loaded_idx+batch_size]
        timestep = self.timestep_loaded[self.loaded_idx:self.loaded_idx+batch_size]
        self.loaded_idx += batch_size
        s = torch.cat((s, s), dim=0)
        a = torch.cat((a, a_alt), dim=0)
        rtg = torch.cat((torch.zeros_like(rtg), rtg), dim=0)
        mask = torch.cat((mask, mask), dim=0)
        return s, a, mask, rtg, g, h, hist_len, phi_states, traj_len, hist_cov_inv, timestep, rew_hist
    

    def _get_traj_idx(self, batch_size, train=True):
        if self.train_val_split:
            if train:
                return np.random.choice(self.train_idx, size=batch_size, replace=True)
            else:
                return np.random.choice(self.val_idx, size=batch_size, replace=True)
        else:
            return np.random.choice(np.arange(self.states_split.shape[0]), size=batch_size, replace=True)
    

    def _get_history(self, batch_size, traj_idx, traj_t, train=True):
        '''
        get history for training. 
        '''

        # set length of history (seems to work best to use a fixed history length)
        if self.rand_hist_len:
            hist_len = np.random.randint(1, self.max_hist_len, size=batch_size)
        else:
            hist_len = np.ones(batch_size) * self.max_hist_len
        
        # traj: sample a single trajectory at random for each batch element, set history to random sampling of states from that batch
        if self.history_data_type == 'traj':
            traj_idx_rand = self._get_traj_idx(batch_size, train=train)
            hist_idx = np.random.choice(np.arange(self.states_split_features.shape[1]), size=(batch_size, self.max_hist_len), replace=True)
            h = self.states_split_features[traj_idx_rand[:,None].repeat(self.max_hist_len, 1), hist_idx]
        # random: sample history uniformly at random from all states
        elif self.history_data_type == 'random':
            hist_idx = np.random.choice(np.arange(self.states_features_all.shape[0]), size=(batch_size, self.max_hist_len), replace=True)
            h = self.states_features_all[hist_idx, :]
            # traj_idx_rand = self._get_traj_idx(batch_size, train=train)
            # hist_idx = np.random.choice(np.arange(self.states_split.shape[1]), size=(batch_size, self.max_hist_len), replace=True)
            # h = self.states_split[traj_idx_rand[:,None].repeat(self.max_hist_len, 1), hist_idx]
        # traj_random: sample history from a mix of random sampling from a single trajectory, from the current trajectory, and from all states
        elif self.history_data_type == 'traj_random':
            hist_type = np.random.randint(0, 3, size=batch_size)

            hist_idx = np.random.choice(np.arange(self.states_split_features.shape[1]), size=(batch_size, self.max_hist_len), replace=True)
            h_traj = self.states_split_features[traj_idx[:,None].repeat(self.max_hist_len, 1), hist_idx]

            traj_idx_rand = self._get_traj_idx(batch_size, train=train)
            hist_idx = np.random.choice(np.arange(self.states_split_features.shape[1]), size=(batch_size, self.max_hist_len), replace=True)
            h_rand = self.states_split_features[traj_idx_rand[:,None].repeat(self.max_hist_len, 1), hist_idx]

            hist_idx = np.random.choice(np.arange(self.states_features_all.shape[0]), size=(batch_size, self.max_hist_len), replace=True)
            h_rand_all = self.states_features_all[hist_idx, :]

            h = torch.zeros((batch_size, self.max_hist_len, self.feat_dim)).to(device=self.device)
            h[np.nonzero(hist_type == 0)[0]] = h_rand_all[np.nonzero(hist_type == 0)[0]]
            h[np.nonzero(hist_type == 1)[0]] = h_traj[np.nonzero(hist_type == 1)[0]]
            h[np.nonzero(hist_type == 2)[0]] = h_rand[np.nonzero(hist_type == 2)[0]]
        # traj_random2: sample history from a mix of random sampling from a single trajectory and random sampling from all states
        elif self.history_data_type == 'traj_random2':
            hist_type = np.random.randint(0, 2, size=batch_size)

            traj_idx_rand = self._get_traj_idx(batch_size, train=train)
            hist_idx = np.random.choice(np.arange(self.states_split_features.shape[1]), size=(batch_size, self.max_hist_len), replace=True)
            h_rand = self.states_split_features[traj_idx_rand[:,None].repeat(self.max_hist_len, 1), hist_idx]

            hist_idx = np.random.choice(np.arange(self.states_features_all.shape[0]), size=(batch_size, self.max_hist_len), replace=True)
            h_rand_all = self.states_features_all[hist_idx, :]

            h = torch.zeros((batch_size, self.max_hist_len, self.feat_dim)).to(device=self.device)
            h[np.nonzero(hist_type == 0)[0]] = h_rand_all[np.nonzero(hist_type == 0)[0]]
            h[np.nonzero(hist_type == 1)[0]] = h_rand[np.nonzero(hist_type == 1)[0]]
        # multitraj: sample up to max_types trajectories, and set history to be random mix of states from these trajectories
        elif self.history_data_type == 'multitraj':
            max_types = 6
            number_of_types = np.random.randint(1, max_types+1, size=batch_size)
            # number_of_types = 4*np.ones_like(number_of_types)
            type_len = (1 / number_of_types * self.max_hist_len).astype(int)
            hist_idx = np.tile(np.arange(self.max_hist_len), (batch_size, 1))
            random_indices = np.argsort(np.random.rand(batch_size, self.max_hist_len), axis=1)
            shuffled_hist_idx = np.take_along_axis(hist_idx, random_indices, axis=1)
            hist = torch.zeros((batch_size, self.max_hist_len, self.feat_dim)).to(device=self.device)
            updated_idx = np.zeros((batch_size, self.max_hist_len, self.feat_dim))
            all_ones = np.ones((batch_size, self.max_hist_len, self.feat_dim))
            for i in range(max_types):
                update_hist = (i < number_of_types)
                update_idx = np.nonzero(update_hist)[0]
                step_idx_start = type_len * i
                step_idx_stop = type_len * (i + 1)
                step_idx_stop[number_of_types == i + 1] = self.max_hist_len
                # update_type = np.random.randint(0, 4, size=update_hist.sum())
                update_type = np.random.randint(1, 4, size=update_hist.sum())

                rand_idx = np.random.choice(np.arange(self.states_features_all.shape[0]), size=batch_size*self.max_hist_len, replace=True)
                rand_hist = self.states_features_all[rand_idx, :].reshape(batch_size, self.max_hist_len, self.feat_dim)
                traj_idx = np.random.randint(1, len(self.states_split_features), size=batch_size)
                traj_idx = np.outer(traj_idx, np.ones(self.max_hist_len).astype(int))
                idx_rand = np.random.rand(batch_size, self.max_hist_len)
                t_idx = np.multiply(idx_rand, self.split_len[traj_idx]).astype(int)
                scene_hist = self.states_split_features[traj_idx, t_idx]
                
                on_idx = np.tile(np.arange(self.max_hist_len), (batch_size, 1)) >= step_idx_start[:,None]
                on_idx = np.multiply(on_idx, np.tile(np.arange(self.max_hist_len), (batch_size, 1)) < step_idx_stop[:,None]).astype(int)
                # on_idx = on_idx[:,:,None].repeat(1, 1, self.state_dim)
                on_idx = np.repeat(on_idx[:,:,None], self.feat_dim, axis=2)
                on_idx_torch = torch.from_numpy(on_idx).to(device=self.device)
                hist[update_idx[np.nonzero(update_type == 0)[0]]] += torch.multiply(rand_hist[update_idx[np.nonzero(update_type == 0)[0]]], on_idx_torch[update_idx[np.nonzero(update_type == 0)[0]]])
                hist[update_idx[np.nonzero(update_type > 0)[0]]] += torch.multiply(scene_hist[update_idx[np.nonzero(update_type > 0)[0]]], on_idx_torch[update_idx[np.nonzero(update_type > 0)[0]]])
                updated_idx[update_idx[np.nonzero(update_type == 0)[0]]] += np.multiply(all_ones[update_idx[np.nonzero(update_type == 0)[0]]], on_idx[update_idx[np.nonzero(update_type == 0)[0]]])
                updated_idx[update_idx[np.nonzero(update_type > 0)[0]]] += np.multiply(all_ones[update_idx[np.nonzero(update_type > 0)[0]]], on_idx[update_idx[np.nonzero(update_type > 0)[0]]])
            b_idx = np.outer(np.arange(batch_size), np.ones(self.max_hist_len)).astype(int)
            t_idx = np.outer(np.ones(batch_size), np.arange(self.max_hist_len)).astype(int)
            hist[b_idx,t_idx,:] = hist[b_idx,shuffled_hist_idx,:]
            h = hist
        # chunk: should only be used when the data is a continuous trajectory (e.g. pointmaze). Samples a random subtrajectory, and then randomly
        # samples a history from this trajectory
        elif self.history_data_type == 'chunk':
            p_chunk_size = np.linspace(100, 1, num=2500-20)
            chunk_size = np.random.choice(np.linspace(20, 2500, 2500-20).astype(int), p=p_chunk_size/np.sum(p_chunk_size), size=batch_size)
            hist_idx = np.random.rand(self.max_hist_len, batch_size) * chunk_size
            chunk_start = np.random.randint(0, len(self.states)-2500, size=batch_size)
            hist_idx = np.repeat(chunk_start[:,None], self.max_hist_len, axis=1) + hist_idx.astype(int).T
            h = self.states_features_all[hist_idx]
        return h, hist_len
    

    def load_batch(self, batch_size=256, train=True):
        '''
        Main data loading function. To speed up the computation of RTG ("cov" in the paper), it works best to load a large batch of data
        first, then compute RTG on this batch (via a fast vectorized implementation), then sample from this batch for the actual training
        '''

        # first sample trajectory indices randomly
        traj_idx = self._get_traj_idx(batch_size, train=train)

        # sample timestep within trajectory as the current step
        if self.future_len_mode == 0 or self.future_len_mode == 1:
            traj_t = np.random.randint(0, self.states_split.shape[1]-self.ac_chunk, size=batch_size)
        elif self.future_len_mode == 2:
            traj_t = np.random.randint(0, self.states_split.shape[1]-np.max([self.max_len, self.ac_chunk]), size=batch_size)

        # sample history
        history, hist_len = self._get_history(batch_size, traj_idx, traj_t, train=train)

        # set endpoint of trajectory for calculating RTG
        if self.future_len_mode == 1:
            goal_t = np.random.randint(1, self.max_len, size=batch_size)
        elif self.future_len_mode == 0 or self.future_len_mode == 2:
            goal_t = self.max_len
        goal_t = goal_t + traj_t
        goal_t[goal_t >= self.states_split.shape[1]] = self.states_split.shape[1] - 1
        exp_t = goal_t
        traj_len = (goal_t - traj_t) #/ self.max_len
        traj_len = traj_len[:,None]
        s = self.states_split[traj_idx, traj_t, :]
        s = (s - self.state_mean) / self.state_std
        traj_idx2 = np.repeat(traj_idx[:,None], self.ac_chunk, axis=1)
        traj_t2 = np.repeat(traj_t[:,None], self.ac_chunk, axis=1) + np.arange(self.ac_chunk)
        a = self.actions_split[traj_idx2, traj_t2, :]
        # a = self.actions_split[traj_idx, traj_t, :]
        # a = a[:, None, :]
        g = self.states_split[traj_idx, goal_t, 0:2]
        g = (g - self.state_mean[0:2]) / self.state_std[0:2]
        if self.goal_diff:
            g = g - s[:,0:2]
        if self.concat_goal:
            s = np.concatenate((s, g), axis=1)
        # exp_t = goal_t
        # exp_t[exp_t >= self.states_split.shape[1]] = self.states_split.shape[1] - 1
        # if self.normalize_rtg_data:
            # history = (history - self.state_mean) / self.state_std
        s = torch.from_numpy(s).to(dtype=torch.float32, device=self.device)
        if self.discrete_actions:
            a = torch.from_numpy(a).to(dtype=torch.long, device=self.device)
        else:
            a = torch.from_numpy(a).to(dtype=torch.float32, device=self.device)
        g = torch.from_numpy(g).to(dtype=torch.float32, device=self.device)
        mask = torch.from_numpy(np.ones(a.shape)).to(device=self.device)
        # history = torch.from_numpy(history).to(dtype=torch.float32, device=self.device)
        traj_len = torch.from_numpy(traj_len).to(dtype=torch.long, device=self.device)
        # traj_len = torch.from_numpy(exp_t - traj_t).to(dtype=torch.float32, device=self.device)
        # traj_len = traj_len

        if self.rtg_conditioning:
            a_alt_idx = np.random.randint(0, batch_size, size=batch_size)
            a_alt = a[a_alt_idx]
            s_diff_start = self.states_split[traj_idx, traj_t, :]
            s_diff_end = self.states_split[traj_idx, traj_t + self.ac_chunk, :]
            delta_s = torch.from_numpy(s_diff_end - s_diff_start).to(device=self.device)
            delta_s_alt = delta_s[a_alt_idx]

            # difference between actions measured by difference in XY coordinates they lead to
            rtg = torch.linalg.norm(delta_s[:, 0:2] - delta_s_alt[:, 0:2], axis=1)
            # difference between actions measured by difference in state they lead to
            # rtg = torch.linalg.norm(delta_s - delta_s[a_alt_idx], axis=1)
            # difference between actions measured just be the l2 norm between actions
            # rtg = torch.linalg.norm(a_alt - a, axis=(1,2))
            phi_states = None
            phi_hist = None
            hist_cov_inv = None
            rew_hist = None
        else:
            rtg = None
            phi_states = None
            phi_hist = None
            hist_cov_inv = None
            rew_hist = None
    
        timestep = torch.from_numpy(traj_t).to(dtype=torch.long, device=self.device)
        return s, a, a_alt, mask, rtg, g, phi_hist, hist_len, phi_states, traj_len, hist_cov_inv, timestep, rew_hist
    
    def load_batch_continuous(self, batch_size=256, train=True):
        '''
        Basically does the same thing as load_batch, but for the setting where the data is a continuous trajectory (e.g. pointmaze).
        This may be somewhat out-of-date so its operation should be checked before being used.
        '''
        traj_start_idx = np.random.randint(0, self.actions.shape[0] - np.max([self.max_len, self.ac_chunk]), size=batch_size)
        history, hist_len = self._get_history(batch_size, None, None, train=train)

        if self.future_len_mode == 1:
            goal_t = np.random.randint(1, self.max_len, size=batch_size)
        elif self.future_len_mode == 0 or self.future_len_mode == 2:
            goal_t = self.max_len * np.ones(batch_size).astype(int)
        traj_len = goal_t[:,None]
        exp_t = goal_t
        goal_t = goal_t + traj_start_idx

        s = self.states[traj_start_idx, :]
        s = (s - self.state_mean) / self.state_std
        traj_idx2 = np.repeat(traj_start_idx[:,None], self.ac_chunk, axis=1) + np.arange(self.ac_chunk)
        a = self.actions[traj_idx2, :]

        g = self.states[goal_t, 0:2]
        g = (g - self.state_mean[0:2]) / self.state_std[0:2]
        if self.goal_diff:
            g = g - s[:,0:2]
        if self.concat_goal:
            s = np.concatenate((s, g), axis=1)
        if self.normalize_rtg_data:
            history = (history - self.state_mean) / self.state_std
        s = torch.from_numpy(s).to(dtype=torch.float32, device=self.device)
        if self.discrete_actions:
            a = torch.from_numpy(a).to(dtype=torch.long, device=self.device)
        else:
            a = torch.from_numpy(a).to(dtype=torch.float32, device=self.device)
        g = torch.from_numpy(g).to(dtype=torch.float32, device=self.device)
        mask = torch.from_numpy(np.ones(a.shape)).to(device=self.device)
        # history = torch.from_numpy(history).to(dtype=torch.float32, device=self.device)
        traj_len = torch.from_numpy(traj_len).to(dtype=torch.long, device=self.device)
        # if self.exp_conditioning == 'linear' and self.rtg_conditioning:
        #     traj_idx_rtg = np.repeat(traj_start_idx[:,None], self.max_len, axis=1) + np.arange(self.max_len)
        #     s_rtg = self.states[traj_idx_rtg]
        #     if self.normalize_rtg_data:
        #         s_rtg = (s_rtg - self.state_mean) / self.state_std
        #     s_rtg = torch.from_numpy(s_rtg).to(dtype=torch.float32, device=self.device)
        #     with torch.no_grad():
        #         rtg, rew_hist, hist_cov_inv, phi_states, phi_hist = self.exp_reward.process_batch_d4rl(history, s_rtg, hist_len, np.zeros_like(exp_t), exp_t)
        #     phi_states = phi_states[:,0]
        #     if self.history_data_format == 'state' or self.history_data_format == 'state_encoder':
        #         phi_hist = history
        if self.rtg_conditioning:
            a_alt_idx = np.random.randint(0, batch_size, size=batch_size)
            a_alt = a[a_alt_idx]
            rtg = torch.linalg.norm(a_alt - a, axis=(1,2))
            phi_states = None
            phi_hist = None
            hist_cov_inv = None
            rew_hist = None
        else:
            rtg = None
            phi_states = None
            phi_hist = None
            hist_cov_inv = None
            rew_hist = None
        timestep = torch.from_numpy(traj_start_idx).to(dtype=torch.long, device=self.device)
        return s, a, a_alt, mask, rtg, g, phi_hist, hist_len, phi_states, traj_len, hist_cov_inv, timestep, rew_hist
    
    def normalize_state(self, state):
        return (state - self.state_mean) / self.state_std
    
    def split_traj(self):
        '''
        D4RL data is loaded as a single continuous trajectory, while in practice for Antmaze this trajectory is made
        up of many smaller trajectories. This function splits the data into these smaller trajectories.
        '''
        states = []
        actions = []
        split_len = []
        traj_start = 0
        for t in range(self.num_timesteps):
            if self.split_trajectory:
                if self.use_timeouts and self.dataset['timeouts'][t]:
                    states.append(self.states[traj_start:t])
                    actions.append(self.actions[traj_start:t])
                    split_len.append(t - traj_start)
                    traj_start = t+1
                elif not self.use_timeouts and self.dataset['terminals'][t]:
                    states.append(self.states[traj_start:t])
                    actions.append(self.actions[traj_start:t])
                    split_len.append(t - traj_start)
                    traj_start = t+1
                    print('here')
            elif not self.split_trajectory and t - traj_start == 1000:
                states.append(self.states[traj_start:t])
                actions.append(self.actions[traj_start:t])
                traj_start = t+1
        if self.use_timeouts:
            states = np.array(states)
            actions = np.array(actions)
        else:
            states = np.concatentate(states)
            actions = np.concatentate(actions)
        self.states_split = states
        self.actions_split = actions
        self.split_len = np.array(split_len).astype(int)

    def discretize_actions(self, actions, num_bins, act_dim):
        '''
        When using the GPT policy, I generally used discrete actions. This function discretizes all actions
        '''
        new_actions = np.zeros((actions.shape[0], act_dim))
        bin_width = 2 / num_bins
        for t in range(actions.shape[0]):
            for j in range(act_dim):
                for i in range(num_bins):
                    if actions[t,j] >= bin_width * i - 1 and actions[t,j] <= bin_width * (i+1) - 1:
                        idx0 = i
                new_actions[t,j] = idx0
        return new_actions








class DataKitchen:
    '''
    This more or less is doing the same thing as Data, just for the D4RL Kitchen dataset
    '''
    def __init__(self, 
                 dataset, 
                 exp_reward, 
                 max_ep_len, 
                 device, 
                 max_hist_len,
                 rand_hist_len,
                 use_goals,
                 rtg_conditioning=False,
                 exp_conditioning='linear', 
                 history_data_type='random',
                 history_data_format='statefeat',
                 future_len_mode=0,
                 concat_goal=False,
                 goal_diff=False,
                 normalize_data=True,
                 normalize_rtg_data=True,
                 discrete_actions=False,
                 action_grid_size=8,
                 ac_chunk=1,
                 split_trajectory=False,
            ):
        self.dataset = dataset
        self.max_len = max_ep_len
        self.max_hist_len = max_hist_len
        self.rand_hist_len = rand_hist_len
        self.exp_conditioning = exp_conditioning
        self.rtg_conditioning = rtg_conditioning
        self.exp_reward = exp_reward
        self.feat_dim = exp_reward.d_out
        self.act_dim = dataset['actions'].shape[1]
        dataset['observations'] = dataset['observations'][:, :30]
        self.state_dim = dataset['observations'].shape[1]
        self.goal_dim = 2
        self.device = device
        self.use_goals = use_goals
        self.history_data_type = history_data_type
        self.concat_goal = concat_goal
        self.goal_diff = goal_diff
        self.normalize_data = normalize_data
        self.normalize_rtg_data = normalize_rtg_data
        self.future_len_mode = future_len_mode
        self.ac_chunk = ac_chunk
        self.split_trajectory = split_trajectory
        self.history_data_format = history_data_format
        self.states = dataset['observations']
        self.state_mean = np.mean(self.states, axis=0)
        self.state_std = np.std(self.states, axis=0) + 1e-6
        if not self.normalize_data:
            self.state_mean = np.zeros_like(self.state_mean)
            self.state_std = np.ones_like(self.state_std)
        self.discrete_actions = discrete_actions
        if discrete_actions:
            if False:
                self.actions = self.discretize_actions(dataset['actions'][0:5000], action_grid_size, self.act_dim)
            else:
                self.actions = self.discretize_actions(dataset['actions'], action_grid_size, self.act_dim)
        else:
            self.actions = dataset['actions']
        self.num_timesteps = self.actions.shape[0]

        self.split_traj()
        self.compute_features()

        self.train_val_split = True
        self.val_idx = []
        self.train_idx = []
        for i in range(self.states_split.shape[0]):
            if np.mod(i, 100) == 0:
                self.val_idx.append(i)
            else:
                self.train_idx.append(i)

        self.max_loaded = 4*4096
        self.loaded_idx = self.max_loaded + 1
        self.loaded_type = 'none'

    
    def compute_features(self):
        self.states_split_features = []
        for i in range(self.states_split.shape[0]):
            states = self.states_split[i]
            if self.normalize_rtg_data:
                states = (states - self.state_mean) / self.state_std
            states = torch.tensor(states).to(device=self.device, dtype=torch.float32)
            self.states_split_features.append(self.exp_reward.get_features(states))
        self.states_split_features = torch.stack(self.states_split_features, dim=0)
        self.states_features_all = self.states_split_features.reshape(-1, self.states_split_features.shape[-1])

    def get_batch(self, batch_size, train=True):
        if (self.loaded_idx + batch_size >= self.max_loaded) or (train and self.loaded_type == 'val') or (not train and self.loaded_type == 'train'):
            if self.split_trajectory:
                self.s_loaded, self.a_loaded, self.mask_loaded, self.rtg_loaded, self.g_loaded, self.phi_hist_loaded, \
                    self.hist_len_loaded, self.phi_states_loaded, self.traj_len_loaded, self.hist_cov_inv_loaded, \
                    self.timestep_loaded, self.rew_hist_loaded = self.load_batch(batch_size=self.max_loaded, train=train)
            else:
                self.s_loaded, self.a_loaded, self.mask_loaded, self.rtg_loaded, self.g_loaded, self.phi_hist_loaded, \
                    self.hist_len_loaded, self.phi_states_loaded, self.traj_len_loaded, self.hist_cov_inv_loaded, \
                    self.timestep_loaded, self.rew_hist_loaded = self.load_batch_continuous(batch_size=self.max_loaded, train=train)
            self.loaded_idx = 0
            if train:
                self.loaded_type = 'train'
            else:
                self.loaded_type = 'val'
        s = self.s_loaded[self.loaded_idx:self.loaded_idx+batch_size]
        a = self.a_loaded[self.loaded_idx:self.loaded_idx+batch_size]
        if self.rtg_conditioning:
            rtg = self.rtg_loaded[self.loaded_idx:self.loaded_idx+batch_size]
            rew_hist = self.rew_hist_loaded[self.loaded_idx:self.loaded_idx+batch_size]
            h = self.phi_hist_loaded[self.loaded_idx:self.loaded_idx+batch_size]
            phi_states = self.phi_states_loaded[self.loaded_idx:self.loaded_idx+batch_size]
            hist_cov_inv = self.hist_cov_inv_loaded[self.loaded_idx:self.loaded_idx+batch_size]
            hist_len = self.hist_len_loaded[self.loaded_idx:self.loaded_idx+batch_size]
        else:
            rtg = None
            rew_hist = None
            h = None
            phi_states = None
            hist_cov_inv = None
            hist_len = None
        g = None
        # g = self.g_loaded[self.loaded_idx:self.loaded_idx+batch_size]
        traj_len = self.traj_len_loaded[self.loaded_idx:self.loaded_idx+batch_size]
        mask = self.mask_loaded[self.loaded_idx:self.loaded_idx+batch_size]
        timestep = self.timestep_loaded[self.loaded_idx:self.loaded_idx+batch_size]
        self.loaded_idx += batch_size
        return s, a, mask, rtg, g, h, hist_len, phi_states, traj_len, hist_cov_inv, timestep, rew_hist
    

    def _get_traj_idx(self, batch_size, train=True):
        if self.train_val_split:
            if train:
                return np.random.choice(self.train_idx, size=batch_size, replace=True)
            else:
                return np.random.choice(self.val_idx, size=batch_size, replace=True)
        else:
            return np.random.choice(np.arange(self.states_split.shape[0]), size=batch_size, replace=True)
    

    def _get_history(self, batch_size, traj_idx, traj_t, train=True):
        if self.rand_hist_len:
            hist_len = np.random.randint(1, self.max_hist_len, size=batch_size)
        else:
            hist_len = np.ones(batch_size) * self.max_hist_len
        if self.history_data_type == 'traj':
            traj_idx_rand = self._get_traj_idx(batch_size, train=train)
            hist_idx = np.random.choice(np.arange(self.states_split_features.shape[1]), size=(batch_size, self.max_hist_len), replace=True)
            h = self.states_split_features[traj_idx_rand[:,None].repeat(self.max_hist_len, 1), hist_idx]
        elif self.history_data_type == 'random':
            hist_idx = np.random.choice(np.arange(self.states_features_all.shape[0]), size=(batch_size, self.max_hist_len), replace=True)
            h = self.states_features_all[hist_idx, :]
            # traj_idx_rand = self._get_traj_idx(batch_size, train=train)
            # hist_idx = np.random.choice(np.arange(self.states_split.shape[1]), size=(batch_size, self.max_hist_len), replace=True)
            # h = self.states_split[traj_idx_rand[:,None].repeat(self.max_hist_len, 1), hist_idx]
        elif self.history_data_type == 'traj_random':
            hist_type = np.random.randint(0, 3, size=batch_size)

            hist_idx = np.random.choice(np.arange(self.states_split_features.shape[1]), size=(batch_size, self.max_hist_len), replace=True)
            h_traj = self.states_split_features[traj_idx[:,None].repeat(self.max_hist_len, 1), hist_idx]

            traj_idx_rand = self._get_traj_idx(batch_size, train=train)
            hist_idx = np.random.choice(np.arange(self.states_split_features.shape[1]), size=(batch_size, self.max_hist_len), replace=True)
            h_rand = self.states_split_features[traj_idx_rand[:,None].repeat(self.max_hist_len, 1), hist_idx]

            hist_idx = np.random.choice(np.arange(self.states_features_all.shape[0]), size=(batch_size, self.max_hist_len), replace=True)
            h_rand_all = self.states_features_all[hist_idx, :]

            h = torch.zeros((batch_size, self.max_hist_len, self.feat_dim)).to(device=self.device)
            h[np.nonzero(hist_type == 0)[0]] = h_rand_all[np.nonzero(hist_type == 0)[0]]
            h[np.nonzero(hist_type == 1)[0]] = h_traj[np.nonzero(hist_type == 1)[0]]
            h[np.nonzero(hist_type == 2)[0]] = h_rand[np.nonzero(hist_type == 2)[0]]
        elif self.history_data_type == 'traj_random2':
            hist_type = np.random.randint(0, 2, size=batch_size)

            traj_idx_rand = self._get_traj_idx(batch_size, train=train)
            hist_idx = np.random.choice(np.arange(self.states_split_features.shape[1]), size=(batch_size, self.max_hist_len), replace=True)
            h_rand = self.states_split_features[traj_idx_rand[:,None].repeat(self.max_hist_len, 1), hist_idx]

            hist_idx = np.random.choice(np.arange(self.states_features_all.shape[0]), size=(batch_size, self.max_hist_len), replace=True)
            h_rand_all = self.states_features_all[hist_idx, :]

            h = torch.zeros((batch_size, self.max_hist_len, self.feat_dim)).to(device=self.device)
            h[np.nonzero(hist_type == 0)[0]] = h_rand_all[np.nonzero(hist_type == 0)[0]]
            h[np.nonzero(hist_type == 1)[0]] = h_rand[np.nonzero(hist_type == 1)[0]]
        elif self.history_data_type == 'multitraj':
            max_types = 6
            number_of_types = np.random.randint(1, max_types+1, size=batch_size)
            # number_of_types = 4*np.ones_like(number_of_types)
            type_len = (1 / number_of_types * self.max_hist_len).astype(int)
            hist_idx = np.tile(np.arange(self.max_hist_len), (batch_size, 1))
            random_indices = np.argsort(np.random.rand(batch_size, self.max_hist_len), axis=1)
            shuffled_hist_idx = np.take_along_axis(hist_idx, random_indices, axis=1)
            hist = torch.zeros((batch_size, self.max_hist_len, self.feat_dim)).to(device=self.device)
            updated_idx = np.zeros((batch_size, self.max_hist_len, self.feat_dim))
            all_ones = np.ones((batch_size, self.max_hist_len, self.feat_dim))
            for i in range(max_types):
                update_hist = (i < number_of_types)
                update_idx = np.nonzero(update_hist)[0]
                step_idx_start = type_len * i
                step_idx_stop = type_len * (i + 1)
                step_idx_stop[number_of_types == i + 1] = self.max_hist_len
                # update_type = np.random.randint(0, 4, size=update_hist.sum())
                update_type = np.random.randint(1, 4, size=update_hist.sum())

                rand_idx = np.random.choice(np.arange(self.states_features_all.shape[0]), size=batch_size*self.max_hist_len, replace=True)
                rand_hist = self.states_features_all[rand_idx, :].reshape(batch_size, self.max_hist_len, self.feat_dim)
                traj_idx = np.random.randint(1, len(self.states_split_features), size=batch_size)
                traj_idx = np.outer(traj_idx, np.ones(self.max_hist_len).astype(int))
                idx_rand = np.random.rand(batch_size, self.max_hist_len)
                t_idx = np.multiply(idx_rand, self.split_len[traj_idx]).astype(int)
                scene_hist = self.states_split_features[traj_idx, t_idx]
                
                on_idx = np.tile(np.arange(self.max_hist_len), (batch_size, 1)) >= step_idx_start[:,None]
                on_idx = np.multiply(on_idx, np.tile(np.arange(self.max_hist_len), (batch_size, 1)) < step_idx_stop[:,None]).astype(int)
                # on_idx = on_idx[:,:,None].repeat(1, 1, self.state_dim)
                on_idx = np.repeat(on_idx[:,:,None], self.feat_dim, axis=2)
                on_idx_torch = torch.from_numpy(on_idx).to(device=self.device)
                hist[update_idx[np.nonzero(update_type == 0)[0]]] += torch.multiply(rand_hist[update_idx[np.nonzero(update_type == 0)[0]]], on_idx_torch[update_idx[np.nonzero(update_type == 0)[0]]])
                hist[update_idx[np.nonzero(update_type > 0)[0]]] += torch.multiply(scene_hist[update_idx[np.nonzero(update_type > 0)[0]]], on_idx_torch[update_idx[np.nonzero(update_type > 0)[0]]])
                updated_idx[update_idx[np.nonzero(update_type == 0)[0]]] += np.multiply(all_ones[update_idx[np.nonzero(update_type == 0)[0]]], on_idx[update_idx[np.nonzero(update_type == 0)[0]]])
                updated_idx[update_idx[np.nonzero(update_type > 0)[0]]] += np.multiply(all_ones[update_idx[np.nonzero(update_type > 0)[0]]], on_idx[update_idx[np.nonzero(update_type > 0)[0]]])
            b_idx = np.outer(np.arange(batch_size), np.ones(self.max_hist_len)).astype(int)
            t_idx = np.outer(np.ones(batch_size), np.arange(self.max_hist_len)).astype(int)
            hist[b_idx,t_idx,:] = hist[b_idx,shuffled_hist_idx,:]
            h = hist
        elif self.history_data_type == 'chunk':
            p_chunk_size = np.linspace(100, 1, num=2500-20)
            chunk_size = np.random.choice(np.linspace(20, 2500, 2500-20).astype(int), p=p_chunk_size/np.sum(p_chunk_size), size=batch_size)
            hist_idx = np.random.rand(self.max_hist_len, batch_size) * chunk_size
            chunk_start = np.random.randint(0, len(self.states)-2500, size=batch_size)
            hist_idx = np.repeat(chunk_start[:,None], self.max_hist_len, axis=1) + hist_idx.astype(int).T
            h = self.states_features_all[hist_idx]
        return h, hist_len
    

    def load_batch(self, batch_size=256, train=True):
        traj_idx = self._get_traj_idx(batch_size, train=train)
        # if self.future_len_mode == 0 or self.future_len_mode == 1:
            # traj_t = np.random.randint(0, self.states_split.shape[1]-self.ac_chunk, size=batch_size)
        # elif self.future_len_mode == 2:
            # traj_t = np.random.randint(0, self.states_split.shape[1]-np.max([self.max_len, self.ac_chunk]), size=batch_size)
        idx_rand = np.random.rand(batch_size)
        traj_t = np.multiply(idx_rand, self.split_len[traj_idx] - self.ac_chunk).astype(int)

        if self.future_len_mode == 1:
            goal_t = np.random.randint(1, self.max_len, size=batch_size)
        elif self.future_len_mode == 0 or self.future_len_mode == 2:
            goal_t = self.max_len
        goal_t = goal_t + traj_t
        goal_t[goal_t >= self.split_len[traj_idx]] = self.split_len[traj_idx][goal_t >= self.split_len[traj_idx]] - 1
        exp_t = goal_t
        traj_len = (goal_t - traj_t) #/ self.max_len
        traj_len = traj_len[:,None]
        s = self.states_split[traj_idx, traj_t, :]
        s = (s - self.state_mean) / self.state_std
        traj_idx2 = np.repeat(traj_idx[:,None], self.ac_chunk, axis=1)
        traj_t2 = np.repeat(traj_t[:,None], self.ac_chunk, axis=1) + np.arange(self.ac_chunk)
        a = self.actions_split[traj_idx2, traj_t2, :]
        # a = self.actions_split[traj_idx, traj_t, :]
        # a = a[:, None, :]
        # g = self.states_split[traj_idx, goal_t, 0:2]
        # g = (g - self.state_mean[0:2]) / self.state_std[0:2]
        # if self.goal_diff:
            # g = g - s[:,0:2]
        g = None
        # if self.concat_goal:
            # s = np.concatenate((s, g), axis=1)
        # exp_t = goal_t
        # exp_t[exp_t >= self.states_split.shape[1]] = self.states_split.shape[1] - 1
        # if self.normalize_rtg_data:
            # history = (history - self.state_mean) / self.state_std
        s = torch.from_numpy(s).to(dtype=torch.float32, device=self.device)
        if self.discrete_actions:
            a = torch.from_numpy(a).to(dtype=torch.long, device=self.device)
        else:
            a = torch.from_numpy(a).to(dtype=torch.float32, device=self.device)
        # g = torch.from_numpy(g).to(dtype=torch.float32, device=self.device)
        mask = torch.from_numpy(np.ones(a.shape)).to(device=self.device)
        # history = torch.from_numpy(history).to(dtype=torch.float32, device=self.device)
        traj_len = torch.from_numpy(traj_len).to(dtype=torch.long, device=self.device)
        # traj_len = torch.from_numpy(exp_t - traj_t).to(dtype=torch.float32, device=self.device)
        # traj_len = traj_len
        if self.exp_conditioning == 'linear' and self.rtg_conditioning:
            # s_rtg = self.states_split[traj_idx]
            # if self.normalize_rtg_data:
                # s_rtg = (s_rtg - self.state_mean) / self.state_std
            # s_rtg = torch.from_numpy(s_rtg).to(dtype=torch.float32, device=self.device)
            history, hist_len = self._get_history(batch_size, traj_idx, traj_t, train=train)
            s_rtg = self.states_split_features[traj_idx]
            with torch.no_grad():
                rtg, rew_hist, hist_cov_inv, phi_states, phi_hist = self.exp_reward.process_batch_d4rl(history, s_rtg, hist_len, traj_t, exp_t, compute_features=False)
            all_idx = torch.linspace(0, batch_size-1, batch_size).to(dtype=torch.long)
            phi_states = phi_states[all_idx,traj_t]
            # hist_cov_inv = hist_cov_inv.reshape((-1, hist_cov_inv.shape[1]**2))
            if self.history_data_format == 'state' or self.history_data_format == 'state_encoder':
                phi_hist = history
        else:
            rtg = None
            phi_states = None
            phi_hist = None
            hist_cov_inv = None
            rew_hist = None
            history = None
            hist_len = None
        timestep = torch.from_numpy(traj_t).to(dtype=torch.long, device=self.device)
        return s, a, mask, rtg, g, phi_hist, hist_len, phi_states, traj_len, hist_cov_inv, timestep, rew_hist
    
    def normalize_state(self, state):
        return (state - self.state_mean) / self.state_std
    
    def split_traj(self):
        states = []
        actions = []
        split_len = []
        traj_start = 0
        for t in range(self.num_timesteps):
            if self.split_trajectory:
                if self.dataset['terminals'][t]:
                    states.append(self.states[traj_start:t])
                    actions.append(self.actions[traj_start:t])
                    split_len.append(t - traj_start)
                    traj_start = t+1
            elif not self.split_trajectory and t - traj_start == 1000:
                states.append(self.states[traj_start:t])
                actions.append(self.actions[traj_start:t])
                traj_start = t+1
        max_len = np.max(split_len)
        states_out = np.zeros((len(states), max_len, self.state_dim))
        actions_out = np.zeros((len(states), max_len, self.act_dim))
        for i in range(len(states)):
            states_out[i, :split_len[i]] = states[i]
            actions_out[i, :split_len[i]] = actions[i]
        self.states_split = states_out
        self.actions_split = actions_out
        self.split_len = np.array(split_len).astype(int)

    def discretize_actions(self, actions, num_bins, act_dim):
        new_actions = np.zeros((actions.shape[0], act_dim))
        bin_width = 2 / num_bins
        for t in range(actions.shape[0]):
            for j in range(act_dim):
                for i in range(num_bins):
                    if actions[t,j] >= bin_width * i - 1 and actions[t,j] <= bin_width * (i+1) - 1:
                        idx0 = i
                new_actions[t,j] = idx0
        return new_actions

