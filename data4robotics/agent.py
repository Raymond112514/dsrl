# Copyright (c) Sudeep Dasari, 2023

# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.


import copy

import torch
from torch import nn
from data4robotics.models.history_encoder import HistoryTrainer, torch_load_model, DeterministicHead
from collections import OrderedDict
from data4robotics.models.decision_transformer.models.decision_transformer import StateEncoderDT



class _BatchNorm1DHelper(nn.BatchNorm1d):
    def forward(self, x):
        if len(x.shape) == 3:
            x = x.transpose(1, 2)
            x = super().forward(x)
            return x.transpose(1, 2)
        return super().forward(x)


class BaseAgent(nn.Module):
    def __init__(
        self,
        odim,
        features,
        n_cams,
        imgs_per_cam,
        use_obs=False,
        share_cam_features=False,
        early_fusion=False,
        dropout=0,
        feat_norm=None,
        token_dim=None,
        rtg_conditioning=False,
        history_type='state',
        exp_reward_d_out=32,
        hist_encoder_d_hidden=2048,
        hist_encoder_num_layer=2,
        task_conditioning=True,
        encoder_dim=None,
        use_traj_len=False,
        trajlen_conditioning=False,
        discrete_rtg=-1,
        scene_task=False,
        timestep_conditioning=False,
        history_conditioning=False,
        randmaskprob_conditioning=False,
        d4rl_pos_token=False,
        state_conditioning=True,
        use_readout_token=False,
        use_film=False,
        split_obs_tokens=False,
    ):
        super().__init__()

        # store visual features (duplicate weights if shared)
        self._share_cam_features = share_cam_features
        self._n_cams = n_cams
        if n_cams > 0:
            if self._share_cam_features:
                self.visual_features = features
            else:
                feat_list = [features] + [copy.deepcopy(features) for _ in range(1, n_cams)]
                self.visual_features = nn.ModuleList(feat_list)

            self.early_fusion = early_fusion
            imgs_per_cam = 1 if early_fusion else imgs_per_cam
            self._token_dim = features.embed_dim
            self._n_tokens = imgs_per_cam * n_cams * features.n_tokens
        else:
            self._token_dim = token_dim
            self._n_tokens = 0

        # set the task encoding dimension based on the environment (just using the state dimension as an identifier
        # for the environment for now)
        if odim == 9: # libero
            if scene_task == 0:
                self.task_text_dim = 23
            elif scene_task == 1:
                self.task_text_dim = 90
            elif scene_task == 2:
                self.task_text_dim = 768
        elif odim == 29: # d4rl antmaze
            self.task_text_dim = 2
        elif odim == 7: # bridge
            self.task_text_dim = 768
        elif odim == 4: # d4rl pointmaze
            self.task_text_dim = 2
        elif odim == 60 or odim == 30: # d4rl kitchen
            self.task_text_dim = 2
        else:
            self.task_text_dim = 2
        self.odim = odim
        self.rtg_conditioning = rtg_conditioning
        self.history_conditioning = history_conditioning
        self.trajlen_conditioning = trajlen_conditioning
        self.history_type = history_type
        self.task_conditioning = task_conditioning
        self.use_traj_len = use_traj_len
        self.discrete_rtg = discrete_rtg
        self.timestep_conditioning = timestep_conditioning
        self.randmaskprob_conditioning = randmaskprob_conditioning
        self.state_conditioning = state_conditioning
        self.d4rl_pos_token = d4rl_pos_token
        self.use_readout_token = use_readout_token
        self.use_film = use_film
        self.split_obs_tokens = split_obs_tokens

        # handle obs tokenization strategies
        print(self._token_dim)
        if use_obs == "add_token":
            self._obs_strat = "add_token"
            self._n_tokens += 1
            if self.state_conditioning:
                if self.d4rl_pos_token == 0:
                    self._obs_proc = nn.Sequential(
                        nn.Dropout(p=0.2), nn.Linear(odim, self._token_dim)
                    )
                elif self.d4rl_pos_token > 0:
                    self._obs_proc = nn.Sequential(
                        nn.Dropout(p=0.2), nn.Linear(odim-2, self._token_dim)
                    )
            if self.task_text_dim > 0 and task_conditioning:
                self._n_tokens += 1
                self._task_text_proc = nn.Sequential(
                    nn.Dropout(p=0.), nn.Linear(self.task_text_dim, self._token_dim)
                )
                # self._task_text_proc = nn.Sequential(nn.Linear(self.task_text_dim, self._token_dim))
        elif use_obs == "pad_img_tokens":
            self._obs_strat = "pad_img_tokens"
            self._token_dim += odim
            self._obs_proc = nn.Dropout(p=0.2)
            if self.task_text_dim > 0:
                self._token_dim += self.task_text_dim
        else:
            assert not use_obs
            self._obs_strat = None

        if d4rl_pos_token == 1:
            self._n_tokens += 1
            self._pos_proc = nn.Linear(2, self._token_dim)
        if trajlen_conditioning:
            # self._trajlen_proc = nn.Linear(1, self._token_dim)
            self._trajlen_proc = nn.Embedding(1001, self._token_dim)
            self._n_tokens += 1
        if timestep_conditioning:
            if odim == 29:
                self._timestep_proc = nn.Embedding(1001, self._token_dim)
            elif odim == 4:
                self._timestep_proc = nn.Embedding(2001, self._token_dim)
            else:
                self._timestep_proc = nn.Embedding(400, self._token_dim)
            self._n_tokens += 1
        if rtg_conditioning:
            if self.discrete_rtg > 0:
                self._rtg_proc = nn.Embedding(self.discrete_rtg, self._token_dim)
            else:
                # self._rtg_proc = nn.Sequential(nn.Dropout(p=0.2), nn.Linear(1, self._token_dim))
                self._rtg_proc = nn.Linear(1, self._token_dim)
            self._n_tokens += 1
        if randmaskprob_conditioning:
            self._randmaskprob_proc = nn.Linear(1, self._token_dim)
            self._n_tokens += 1
        if history_conditioning:
            self._n_tokens += 1
            if history_type == 'state':
                # try:
                #     _, hist_cfg, _ = torch_load_model('../../../libero_params/example_libero_config.pth', map_location=torch.device('cpu'))
                # except:
                #     _, hist_cfg, _ = torch_load_model('/home/ajwagen/research/dpt/dit-policy/libero_params/example_libero_config.pth', map_location=torch.device('cpu'))
                # if encoder_dim is None:
                #     hist_cfg.policy.embed_size = self._token_dim
                # shape_meta = {'ac_dim': 7, 'all_shapes': OrderedDict([('agentview_rgb', [3, 128, 128]), ('eye_in_hand_rgb', [3, 128, 128]), ('gripper_states', [2]), ('joint_states', [7])]), 'all_obs_keys': ['agentview_rgb', 'eye_in_hand_rgb', 'gripper_states', 'joint_states'], 'use_images': True}
                # self.history_encoder = HistoryTrainer(hist_cfg, shape_meta)
                # if encoder_dim is None:
                #     self._hist_proc = nn.Linear(self._token_dim, self._token_dim)
                # else:
                #     self._hist_proc = nn.Linear(encoder_dim, self._token_dim)
                self._hist_proc = nn.Linear(self.odim, self._token_dim)
            elif history_type == 'expstate':
                if encoder_dim is None:
                    encoder_dim = self._token_dim
                d_in = exp_reward_d_out**2 + exp_reward_d_out
                if self.use_traj_len:
                    d_in += 1
                self._hist_proc = DeterministicHead(d_in, encoder_dim, hidden_size=hist_encoder_d_hidden, num_layers=hist_encoder_num_layer)
                self._hist_encode = nn.Linear(encoder_dim, self._token_dim)
                self._hist_proc_state_feat = nn.Linear(exp_reward_d_out, self._token_dim)
            elif history_type == 'expstate_diag':
                self._hist_proc = nn.Linear(exp_reward_d_out, self._token_dim)
                self._hist_proc_state_feat = nn.Linear(exp_reward_d_out, self._token_dim)
            elif history_type == 'statefeat':
                # self._hist_proc = nn.Sequential(nn.Dropout(p=0.2), nn.Linear(exp_reward_d_out, self._token_dim))
                # self._hist_proc_state_feat = nn.Sequential(nn.Dropout(p=0.2), nn.Linear(exp_reward_d_out, self._token_dim))
                self._hist_proc = nn.Linear(exp_reward_d_out, self._token_dim)
                self._hist_proc_state_feat = nn.Linear(exp_reward_d_out, self._token_dim)
            elif history_type == 'statefeat_encoder':
                try:
                    _, hist_cfg, _ = torch_load_model('../../../libero_params/example_libero_config.pth', map_location=torch.device('cpu'))
                except:
                    _, hist_cfg, _ = torch_load_model('/home/ajwagen/research/dpt/dit-policy/libero_params/example_libero_config.pth', map_location=torch.device('cpu'))
                hist_cfg.policy.embed_size = self._token_dim
                hist_cfg.data.use_gripper = False
                shape_meta = {'ac_dim': 7, 'all_shapes': OrderedDict([('agentview_rgb', [3, 128, 128]), ('eye_in_hand_rgb', [3, 128, 128]), ('gripper_states', [2]), ('joint_states', [32])]), 'all_obs_keys': ['agentview_rgb', 'eye_in_hand_rgb', 'gripper_states', 'joint_states'], 'use_images': True}
                self.history_encoder = HistoryTrainer(hist_cfg, shape_meta)
                self._hist_proc = nn.Linear(self._token_dim, self._token_dim)
            elif history_type == 'state_encoder':
                self.history_encoder = StateEncoderDT(
                            state_dim=odim,
                            act_dim=None,
                            hidden_size=self._token_dim,
                            use_current_state=True,
                            n_layer=4, #6, #3, #4,
                            n_head=2, #4, #1, #2,
                            n_inner=self._token_dim,
                            n_positions=1024,
                            train_encoder=True
                        )
                self._hist_proc = nn.Linear(self._token_dim, self._token_dim)
        if self.use_readout_token:
            self._n_tokens += 1
            self._readout_proc = nn.Embedding(1, self._token_dim)

        # build (optional) token feature projection layer
        linear_proj = nn.Identity()
        if token_dim is not None and token_dim != self._token_dim:
            linear_proj = nn.Linear(self._token_dim, token_dim)
            self._token_dim = token_dim

        # build feature normalization layers
        if feat_norm == "batch_norm":
            norm = _BatchNorm1DHelper(self._token_dim)
        elif feat_norm == "layer_norm":
            norm = nn.LayerNorm(self._token_dim)
        else:
            assert feat_norm is None
            norm = nn.Identity()

        # final token post proc network
        self.post_proc = nn.Sequential(linear_proj, norm, nn.Dropout(dropout))

    def forward(self, imgs, obs, ac_flat, mask_flat):
        raise NotImplementedError

    def get_actions(self, img, obs):
        raise NotImplementedError

    def tokenize_obs(self, data, flatten=False):
        '''
        Embeds all conditioning modalities into common embedding space to be processed by 
        transformer base
        '''
        obs = data['obs']
        if self._n_cams > 0:
            # start by getting image tokens
            if data['imfeat'] is None:
                imgs = data['imgs']
                tokens = self.embed(imgs, data['task'])
                im_feat = tokens
            else:
                tokens = data['imfeat']
                im_feat = tokens
            token_names = []
            for i in range(self._n_cams):
                token_names += [f"im{i}"]
        else:
            tokens = None
            im_feat = None
            token_names = []

        if self._obs_strat == "add_token":
            if self.task_text_dim > 0:
                # obs_task_text = obs[:,self.odim:]
                if self.state_conditioning:
                    if self.d4rl_pos_token == 0:
                        obs_state = obs[:,0:self.odim]
                    elif self.d4rl_pos_token > 0:
                        obs_state = obs[:,2:self.odim]
                    if self.split_obs_tokens:
                        obs_state = torch.diag_embed(obs_state)
                        obs_state_token = self._obs_proc(obs_state)
                    else:
                        obs_state_token = self._obs_proc(obs_state)[:, None]
                    if tokens is not None:
                        tokens = torch.cat((tokens, obs_state_token), 1)
                    else:
                        tokens = obs_state_token
                    token_names.append('state')
                if self.task_conditioning:
                    obs_task_text = data['task']
                    #print(obs_task_text.shape)
                    #print(self._task_text_proc)
                    obs_task_text_token = self._task_text_proc(obs_task_text)[:, None]
                    #print(obs_task_text_token.shape)
                    if tokens is not None:
                        tokens = torch.cat((tokens, obs_task_text_token), 1)
                    else:
                        tokens = obs_task_text_token
                    token_names.append('task')
            elif self.state_conditioning:
                obs_token = self._obs_proc(obs)[:, None]
                tokens = torch.cat((tokens, obs_token), 1)
                token_names.append('state')
            if self.d4rl_pos_token == 1:
                pos = obs[:,0:2]
                pos_token = self._pos_proc(pos)[:, None]
                tokens = torch.cat((tokens, pos_token), 1)
                token_names.append('pos')
            if self.trajlen_conditioning:
                trajlen_token = self._trajlen_proc(data['traj_len'])
                tokens = torch.cat((tokens, trajlen_token), 1)
                token_names.append('trajlen')
            if self.timestep_conditioning:
                timestep_token = self._timestep_proc(data['timestep'])
                tokens = torch.cat((tokens, timestep_token[:,None]), 1)
                token_names.append('timestep')
            if self.rtg_conditioning:
                rtg = data['rtg']
                rtg_token = self._rtg_proc(rtg[:, None])[:, None]
                if self.discrete_rtg > 0:
                    rtg_token = rtg_token[:,0]
                token_names.append('rtg')
                tokens = torch.cat((tokens, rtg_token), 1)
            if self.randmaskprob_conditioning:
                randmaskprob = data['randmaskprob']
                randmaskprob_token = self._randmaskprob_proc(randmaskprob[:, None])[:, None]
                token_names.append('randmaskprob')
                tokens = torch.cat((tokens, randmaskprob_token), 1)
            if self.history_conditioning:
                hist_feat = data['hist_feat']
                if self.history_type == 'state':
                    # hist_len = data['hist_len']
                    # hist_data = dict(gripper_states=obs[:,None,0:2], joint_states=obs[:,None,2:9], gripper_states_hist=hist_feat[:,:,0:2], \
                    #                  joint_states_hist=hist_feat[:,:,2:9], hist_len=hist_len)
                    # # hist_data = dict(joint_states=data['state_feat'][:,None], joint_states_hist=data['hist_feat'], hist_len=hist_len)
                    # hist_token = self.history_encoder.forward_features(hist_data)
                    # B, T = obs.shape[0], 1
                    # B_idx = torch.linspace(0,B-1,B).to(dtype=torch.long)
                    # B_idx = torch.outer(B_idx, torch.ones(T).to(dtype=torch.long))
                    # T_idx = torch.linspace(0,T-1,T).to(dtype=torch.long)
                    # T_idx = torch.outer(hist_len.cpu(), torch.ones(T).to(dtype=torch.long)) + torch.outer(torch.ones(B).to(dtype=torch.long), T_idx)
                    # hist_token = hist_token[B_idx,T_idx]
                    # hist_token = self._hist_proc(hist_token)
                    # token_names.append('hist')
                    hist_token = self._hist_proc(hist_feat)
                    token_names.append('hist')
                elif self.history_type == 'expstate':
                    state_feat = data['state_feat']
                    hist_feat = torch.cat((hist_feat, state_feat), dim=1)
                    if self.use_traj_len:
                        hist_feat = torch.cat((hist_feat, data['traj_len']), dim=1)
                    hist_token = self._hist_encode(self._hist_proc(hist_feat))[:, None]
                    hist_token = torch.cat((self._hist_proc_state_feat(state_feat[:,None]), hist_token), dim=1)
                    # hist_token = self._hist_proc(hist_feat)[:, None]
                    token_names.append('statefeat')
                    token_names.append('hist')
                elif self.history_type == 'expstate_diag':
                    state_feat = data['state_feat']
                    hist_token = torch.cat((self._hist_proc_state_feat(state_feat[:,None]), self._hist_proc(hist_feat)[:, None]), dim=1)
                    token_names.append('statefeat')
                    token_names.append('hist')
                elif self.history_type == 'statefeat':
                    state_feat = data['state_feat']
                    hist_token = torch.cat((self._hist_proc_state_feat(state_feat[:,None]), self._hist_proc(hist_feat)), dim=1)
                    # hist_token = self._hist_proc(hist_feat)
                    # hist_feat = torch.cat((hist_feat, state_feat[:,None]), dim=1)
                    # hist_token = self._hist_proc(hist_feat)
                    token_names.append('statefeat')
                    token_names.append('hist')
                elif self.history_type == 'statefeat_encoder':
                    hist_len = data['hist_len']
                    hist_data = dict(joint_states=data['state_feat'][:,None], joint_states_hist=data['hist_feat'], hist_len=hist_len, gripper_states_hist=None)
                    hist_token = self.history_encoder.forward_features(hist_data)
                    B, T = obs.shape[0], 1
                    B_idx = torch.linspace(0,B-1,B).to(dtype=torch.long)
                    B_idx = torch.outer(B_idx, torch.ones(T).to(dtype=torch.long))
                    T_idx = torch.linspace(0,T-1,T).to(dtype=torch.long)
                    T_idx = torch.outer(hist_len.cpu(), torch.ones(T).to(dtype=torch.long)) + torch.outer(torch.ones(B).to(dtype=torch.long), T_idx)
                    hist_token = hist_token[B_idx,T_idx]
                    hist_token = self._hist_proc(hist_token)
                    token_names.append('hist')
                elif self.history_type == 'state_encoder':
                    history = data['hist_feat']
                    hist_len = data['hist_len']
                    history_feat = self.history_encoder(history, hist_len=hist_len, current_state=obs)
                    hist_token = self._hist_proc(history_feat)[:,None]
                    token_names.append('hist')
                tokens = torch.cat((tokens, hist_token), 1)
            else:
                hist_token = None
        elif self._obs_strat == "pad_img_tokens":
            obs = self._obs_proc(obs)
            obs = obs[:, None].repeat((1, tokens.shape[1], 1))
            tokens = torch.cat((obs, tokens), 2)
        else:
            assert self._obs_strat is None
        if self.use_readout_token:
            readout_token = self._readout_proc.weight[None].repeat(tokens.shape[0], 1, 1)
            tokens = torch.cat((tokens, readout_token), 1)
            token_names.append('readout')

        tokens = self.post_proc(tokens)
        if flatten:
            return tokens.reshape((tokens.shape[0], -1))
        return tokens, hist_token, token_names, im_feat

    def embed(self, imgs, task=None):
        def embed_helper(net, im, task=None):
            if self.early_fusion and len(im.shape) == 5:
                T = im.shape[1]
                im = torch.cat([im[:, t] for t in range(T)], 1)
                if self.use_film:
                    embeds = net(im, cond=task)
                else:
                    embeds = net(im)
                return embeds
            elif len(im.shape) == 5:
                B, T, C, H, W = im.shape
                if self.use_film:
                    embeds = net(im.reshape((B * T, C, H, W)), cond=task)
                else:
                    embeds = net(im.reshape((B * T, C, H, W)))
                embeds = embeds.reshape((B, -1, net.embed_dim))
                return embeds

            assert len(im.shape) == 4
            if self.use_film:
                return net(im, cond=task)
            return net(im)

        if self._share_cam_features:
            embeds = [
                embed_helper(self.visual_features, imgs[f"cam{i}"], task=task)
                for i in range(self._n_cams)
            ]
        else:
            embeds = [
                embed_helper(net, imgs[f"cam{i}"], task=task)
                for i, net in enumerate(self.visual_features)
            ]
        return torch.cat(embeds, dim=1)

    @property
    def n_cams(self):
        return self._n_cams

    @property
    def ac_chunk(self):
        raise NotImplementedError

    @property
    def token_dim(self):
        return self._token_dim

    @property
    def n_tokens(self):
        return self._n_tokens
    
    def freeze_hist_encoder(self):
        if self.history_type == 'statefeat_encoder' or self.history_type == 'state_encoder':
            for param in self.history_encoder.parameters():
                param.requires_grad = False
            self.history_encoder.train(False)
        else:
            for param in self._hist_proc.parameters():
                param.requires_grad = False

   

        


class MLPAgent(BaseAgent):
    def __init__(
        self,
        features,
        policy,
        shared_mlp,
        odim,
        n_cams,
        use_obs,
        imgs_per_cam=1,
        dropout=0,
        share_cam_features=False,
        early_fusion=False,
        feat_norm="layer_norm",
        token_dim=None,
    ):

        # initialize obs and img tokenizers
        super().__init__(
            odim=odim,
            features=features,
            n_cams=n_cams,
            imgs_per_cam=imgs_per_cam,
            use_obs=use_obs,
            share_cam_features=share_cam_features,
            early_fusion=early_fusion,
            dropout=dropout,
            feat_norm=feat_norm,
            token_dim=token_dim,
        )

        # assign policy class
        self._policy = policy

        mlp_in = self.n_tokens * self.token_dim
        mlp_def = [mlp_in] + shared_mlp
        layers = []
        for i, o in zip(mlp_def[:-1], mlp_def[1:]):
            layers.append(nn.Linear(i, o))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(dropout))
        self._mlp = nn.Sequential(*layers)

    def forward(self, imgs, obs, ac_flat, mask_flat):
        s_t = self._mlp_forward(imgs, obs)
        action_dist = self._policy(s_t)
        loss = (
            -torch.mean(action_dist.masked_log_prob(ac_flat, mask_flat))
            if hasattr(action_dist, "masked_log_prob")
            else -(action_dist.log_prob(ac_flat) * mask_flat).sum() / mask_flat.sum()
        )
        return loss

    def get_actions(self, img, obs, zero_std=True):
        policy_in = self._mlp_forward(img, obs)
        return self._policy.get_actions(policy_in, zero_std=zero_std)

    def _mlp_forward(self, imgs, obs):
        tokens_flat = self.tokenize_obs(imgs, obs, flatten=True)
        return self._mlp(tokens_flat)

    @property
    def ac_chunk(self):
        return self._policy.ac_chunk
