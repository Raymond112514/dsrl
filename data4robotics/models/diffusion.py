# Copyright (c) Sudeep Dasari, 2023
# Heavy inspiration taken from DETR by Meta AI (Carion et. al.): https://github.com/facebookresearch/detr
# and DiT by Meta AI (Peebles and Xie): https://github.com/facebookresearch/DiT

# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.


import copy
import yaml
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from diffusers.schedulers.scheduling_ddim import DDIMScheduler
from diffusers.schedulers.scheduling_ddim_inverse import DDIMInverseScheduler
from data4robotics.models.history_encoder import DeterministicHead, RTGPredictor

from data4robotics.agent import BaseAgent


def _get_activation_fn(activation):
    """Return an activation function given a string"""
    if activation == "relu":
        return F.relu
    if activation == "gelu":
        return nn.GELU(approximate="tanh")
    if activation == "glu":
        return F.glu
    raise RuntimeError(f"activation should be relu/gelu/glu, not {activation}.")


def _with_pos_embed(tensor, pos=None):
    return tensor if pos is None else tensor + pos


class _PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=5000):
        super().__init__()
        # Compute the positional encodings once in log space
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2, dtype=torch.float)
            * -(np.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0).transpose(0, 1)
        self.register_buffer("pe", pe)

    def forward(self, x):
        """
        Args:
            x: Tensor of shape (seq_len, batch_size, d_model)

        Returns:
            Tensor of shape (seq_len, batch_size, d_model) with positional encodings added
        """
        pe = self.pe[: x.shape[0]]
        pe = pe.repeat((1, x.shape[1], 1))
        return pe.detach().clone()


class _TimeNetwork(nn.Module):
    def __init__(self, time_dim, out_dim, learnable_w=False):
        assert time_dim % 2 == 0, "time_dim must be even!"
        half_dim = int(time_dim // 2)
        super().__init__()

        w = np.log(10000) / (half_dim - 1)
        w = torch.exp(torch.arange(half_dim) * -w).float()
        self.register_parameter("w", nn.Parameter(w, requires_grad=learnable_w))

        self.out_net = nn.Sequential(
            nn.Linear(time_dim, out_dim), nn.SiLU(), nn.Linear(out_dim, out_dim)
        )

    def forward(self, x):
        assert len(x.shape) == 1, "assumes 1d input timestep array"
        x = x[:, None] * self.w[None]
        x = torch.cat((torch.cos(x), torch.sin(x)), dim=1)
        return self.out_net(x)


class _SelfAttnEncoder(nn.Module):
    def __init__(
        self, d_model, nhead=8, dim_feedforward=2048, dropout=0.1, activation="gelu"
    ):
        super().__init__()
        self.self_attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout)
        # Implementation of Feedforward model
        self.linear1 = nn.Linear(d_model, dim_feedforward)
        self.linear2 = nn.Linear(dim_feedforward, d_model)

        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)

        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)
        self.dropout3 = nn.Dropout(dropout)

        self.activation = _get_activation_fn(activation)

    def forward(self, src, pos):
        q = k = _with_pos_embed(src, pos)
        src2, _ = self.self_attn(q, k, value=src, need_weights=False)
        src = src + self.dropout1(src2)
        src = self.norm1(src)
        src2 = self.linear2(self.dropout2(self.activation(self.linear1(src))))
        src = src + self.dropout3(src2)
        src = self.norm2(src)
        return src

    def reset_parameters(self):
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)


class _ShiftScaleMod(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.act = nn.SiLU()
        self.scale = nn.Linear(dim, dim)
        self.shift = nn.Linear(dim, dim)

    def forward(self, x, c):
        c = self.act(c)
        return x * self.scale(c)[None] + self.shift(c)[None]

    def reset_parameters(self):
        nn.init.xavier_uniform_(self.scale.weight)
        nn.init.xavier_uniform_(self.shift.weight)
        nn.init.zeros_(self.scale.bias)
        nn.init.zeros_(self.shift.bias)


class _ZeroScaleMod(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.act = nn.SiLU()
        self.scale = nn.Linear(dim, dim)

    def forward(self, x, c):
        c = self.act(c)
        return x * self.scale(c)[None]

    def reset_parameters(self):
        nn.init.zeros_(self.scale.weight)
        nn.init.zeros_(self.scale.bias)


class _DiTDecoder(nn.Module):
    def __init__(
        self, d_model, nhead, dim_feedforward=2048, dropout=0.1, activation="gelu"
    ):
        super().__init__()
        self.self_attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout)
        # Implementation of Feedforward model
        self.linear1 = nn.Linear(d_model, dim_feedforward)
        self.linear2 = nn.Linear(dim_feedforward, d_model)

        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)

        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)
        self.dropout3 = nn.Dropout(dropout)

        self.activation = _get_activation_fn(activation)

        # create modulation layers
        self.attn_mod1 = _ShiftScaleMod(d_model)
        self.attn_mod2 = _ZeroScaleMod(d_model)
        self.mlp_mod1 = _ShiftScaleMod(d_model)
        self.mlp_mod2 = _ZeroScaleMod(d_model)

    def forward(self, x, t, cond):
        # process the conditioning vector first
        cond = torch.mean(cond, axis=0)
        cond = cond + t

        x2 = self.attn_mod1(self.norm1(x), cond)
        x2, _ = self.self_attn(x2, x2, x2, need_weights=False)
        x = self.attn_mod2(self.dropout1(x2), cond) + x

        x2 = self.mlp_mod1(self.norm2(x), cond)
        x2 = self.linear2(self.dropout2(self.activation(self.linear1(x2))))
        x2 = self.mlp_mod2(self.dropout3(x2), cond)
        return x + x2

    def reset_parameters(self):
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)

        for s in (self.attn_mod1, self.attn_mod2, self.mlp_mod1, self.mlp_mod2):
            s.reset_parameters()


class _FinalLayer(nn.Module):
    def __init__(self, hidden_size, out_size):
        super().__init__()
        self.norm_final = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        self.linear = nn.Linear(hidden_size, out_size, bias=True)
        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(), nn.Linear(hidden_size, 2 * hidden_size, bias=True)
        )

    def forward(self, x, t, cond):
        # process the conditioning vector first
        cond = torch.mean(cond, axis=0)
        cond = cond + t

        shift, scale = self.adaLN_modulation(cond).chunk(2, dim=1)
        x = x * scale[None] + shift[None]
        x = self.linear(x)
        return x.transpose(0, 1)

    def reset_parameters(self):
        for p in self.parameters():
            nn.init.zeros_(p)


class _TransformerEncoder(nn.Module):
    def __init__(self, base_module, num_layers):
        super().__init__()
        self.layers = nn.ModuleList(
            [copy.deepcopy(base_module) for _ in range(num_layers)]
        )

        for l in self.layers:
            l.reset_parameters()

    def forward(self, src, pos):
        x, outputs = src, []
        for layer in self.layers:
            x = layer(x, pos)
            outputs.append(x)
        return outputs


class _TransformerDecoder(_TransformerEncoder):
    def forward(self, src, t, all_conds):
        x = src
        for layer, cond in zip(self.layers, all_conds):
            x = layer(x, t, cond)
        return x


class _DiTNoiseNet(nn.Module):
    def __init__(
        self,
        ac_dim,
        ac_chunk,
        time_dim=256,
        hidden_dim=512,
        num_blocks=6,
        dropout=0.1,
        dim_feedforward=2048,
        nhead=8,
        activation="gelu",
        use_readout_token=False,
    ):
        super().__init__()
        self.use_readout_token = use_readout_token

        # positional encoding blocks
        self.enc_pos = _PositionalEncoding(hidden_dim)
        self.register_parameter(
            "dec_pos",
            nn.Parameter(torch.empty(ac_chunk, 1, hidden_dim), requires_grad=True),
        )
        nn.init.xavier_uniform_(self.dec_pos.data)

        # input encoder mlps
        self.time_net = _TimeNetwork(time_dim, hidden_dim)
        self.ac_proj = nn.Sequential(
            nn.Linear(ac_dim, ac_dim),
            nn.GELU(approximate="tanh"),
            nn.Linear(ac_dim, hidden_dim),
        )

        # encoder blocks
        encoder_module = _SelfAttnEncoder(
            hidden_dim,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            activation=activation,
        )
        self.encoder = _TransformerEncoder(encoder_module, num_blocks)
        
        # decoder blocks
        decoder_module = _DiTDecoder(
            hidden_dim,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            activation=activation,
        )
        self.decoder = _TransformerDecoder(decoder_module, num_blocks)

        # turns predicted tokens into epsilons
        self.eps_out = _FinalLayer(hidden_dim, ac_dim)

        print(
            "number of diffusion parameters: {:e}".format(
                sum(p.numel() for p in self.parameters())
            )
        )

    def forward(self, noise_actions, time, obs_enc, enc_cache=None):
        if enc_cache is None:
            enc_cache = self.forward_enc(obs_enc)
        return enc_cache, self.forward_dec(noise_actions, time, enc_cache)
    
    def forward_enc(self, obs_enc):
        obs_enc = obs_enc.transpose(0, 1)
        pos = self.enc_pos(obs_enc)
        enc_cache = self.encoder(obs_enc, pos)
        if self.use_readout_token:
            for i in range(len(enc_cache)):
                enc = enc_cache[i][-1]
                enc_cache[i] = enc[None]
        return enc_cache

    def forward_dec(self, noise_actions, time, enc_cache):
        time_enc = self.time_net(time)
        
        ac_tokens = self.ac_proj(noise_actions)
        ac_tokens = ac_tokens.transpose(0, 1)
        dec_in = ac_tokens + self.dec_pos

        # apply decoder
        dec_out = self.decoder(dec_in, time_enc, enc_cache)

        # apply final epsilon prediction layer
        return self.eps_out(dec_out, time_enc, enc_cache[-1])


class MLP(nn.Module):
    def __init__(self, input_dim, output_dim, n_layer, hidden_size=-1, dropout=0.1, final_tanh=False, activation='tanh', use_film=False):
        super().__init__()

        self.hidden_size = hidden_size
        if activation == 'tanh':
            activation_fn = nn.Tanh()
        elif activation == 'silu':
            activation_fn = nn.SiLU()

        if n_layer == 1:
            layers = [nn.Linear(input_dim, output_dim)]
        else:
            layers = [nn.Linear(input_dim, hidden_size)]
            for _ in range(n_layer-2):
                layers.extend([
                    activation_fn,
                    nn.Dropout(dropout),
                    nn.Linear(hidden_size, hidden_size)
                ])
            layers.extend([
                    activation_fn,
                    nn.Dropout(dropout),
                    nn.Linear(hidden_size, output_dim)
                ])
        if final_tanh:
            layers.append(activation_fn)
        self.model = nn.Sequential(*layers)
        # self.apply(self.init_weights_to_zero)

    def init_weights_to_zero(self, m):
        if isinstance(m, nn.Linear):
            nn.init.zeros_(m.weight)
            if m.bias is not None:
                nn.init.zeros_(m.bias)

    def forward(self, inputs):
        return self.model(inputs)
    



class FiLMLayer(nn.Module):
    """
    Feature-wise Linear Modulation (FiLM) layer
    Takes main inputs x and conditioning vector c
    Applies: gamma * x + beta (with gamma and beta generated from c)
    """
    def __init__(self, feature_dim, condition_dim, use_bias=True):
        super().__init__()
        self.use_bias = use_bias
        
        # Network that predicts gamma (scale) and beta (shift)
        self.film_generator = nn.Linear(condition_dim, 2 * feature_dim if use_bias else feature_dim)
        
        # Initialize gamma to 1 and beta to 0 for stable training start
        with torch.no_grad():
            if use_bias:
                self.film_generator.weight.data.zero_()
                self.film_generator.bias.data.zero_()
                self.film_generator.bias.data[feature_dim:] = 1.0  # Set gamma part to 1
            else:
                self.film_generator.weight.data.zero_()
                self.film_generator.bias.data = 1.0  # Set all gamma to 1
                
    def forward(self, x, condition):
        """
        Args:
            x: Input features [batch_size, feature_dim]
            condition: Conditioning vector [batch_size, condition_dim]
        """
        film_params = self.film_generator(condition)
        
        if self.use_bias:
            # Split into gamma and beta
            gamma_beta = film_params
            gamma = gamma_beta[..., :x.shape[-1]]
            beta = gamma_beta[..., x.shape[-1]:]
            
            # Apply FiLM: gamma * x + beta
            return gamma * x + beta
        else:
            # Only scale, no shift
            gamma = film_params
            return gamma * x


class FiLMConditionedMLP(nn.Module):
    def __init__(
        self, 
        input_dim, 
        output_dim, 
        condition_dim,
        n_layers=3, 
        hidden_size=256, 
        dropout=0.1, 
        final_tanh=False,
        activation='relu',
        use_bias_in_film=True,
        log_std_min=-10.0,
        log_std_max=2.0,
        std_activation='exp'
    ):
        """
        MLP with FiLM conditioning after each hidden layer
        
        Args:
            input_dim: Dimension of input features
            output_dim: Dimension of output
            condition_dim: Dimension of conditioning vector
            n_layers: Number of layers (including output layer)
            hidden_size: Hidden dimension size
            dropout: Dropout rate
            final_tanh: Whether to apply tanh to final output
            activation: Activation function ('relu', 'tanh', 'silu')
            use_bias_in_film: Whether to use shift (beta) in FiLM layers
        """
        super().__init__()
        
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.condition_dim = condition_dim
        self.n_layers = n_layers
        self.hidden_size = hidden_size
        self.final_tanh = final_tanh
        self.log_std_min = log_std_min
        self.log_std_max = log_std_max
        self.std_activation = std_activation
        
        # Choose activation function
        if activation == 'relu':
            self.activation = nn.ReLU()
        elif activation == 'tanh':
            self.activation = nn.Tanh()
        elif activation == 'silu':
            self.activation = nn.SiLU()
        else:
            raise ValueError(f"Unknown activation {activation}")
            
        # Build network
        self.layers = nn.ModuleList()
        self.film_layers = nn.ModuleList()
        self.dropout_layers = nn.ModuleList()
        
        # Input layer
        if n_layers == 1:
            self.layers.append(nn.Linear(input_dim, output_dim))
        else:
            self.layers.append(nn.Linear(input_dim, hidden_size))
            self.film_layers.append(FiLMLayer(hidden_size, condition_dim, use_bias_in_film))
            self.dropout_layers.append(nn.Dropout(dropout))
            
            # Hidden layers
            for i in range(n_layers - 2):
                self.layers.append(nn.Linear(hidden_size, hidden_size))
                self.film_layers.append(FiLMLayer(hidden_size, condition_dim, use_bias_in_film))
                self.dropout_layers.append(nn.Dropout(dropout))
                
            # Output layer
            # self.layers.append(nn.Linear(hidden_size, output_dim))
            self.mean_layer = nn.Linear(hidden_size, output_dim)
            self.log_std_layer = nn.Linear(hidden_size, output_dim)
        
            
    def forward(self, x, condition):
        """
        Forward pass with conditioning
        
        Args:
            x: Input tensor [batch_size, input_dim]
            condition: Conditioning tensor [batch_size, condition_dim]
            
        Returns:
            Output tensor [batch_size, output_dim]
        """
        # Single layer case
        # if self.n_layers == 1:
            # return self.layers[0](x)
        
        # Multi-layer case with FiLM
        for i in range(self.n_layers - 1):
            x = self.layers[i](x)
            x = self.activation(x)
            x = self.film_layers[i](x, condition)
            x = self.dropout_layers[i](x)
            
        # Final layer
        # x = self.layers[-1](x)
        mean = self.mean_layer(x)
        log_std = self.log_std_layer(x)

        log_std = torch.clamp(log_std, self.log_std_min, self.log_std_max)
        
        if self.std_activation == 'exp':
            std = torch.exp(log_std)
        elif self.std_activation == 'softplus':
            std = F.softplus(log_std)
        else:
            raise ValueError(f"Unknown std_activation: {self.std_activation}")
        # if self.final_tanh:
            # x = torch.tanh(x)
            
        return mean, std
    
    def sample(self, x, condition):
        """
        Sample from the Gaussian distribution
        
        Args:
            x: Input tensor [batch_size, input_dim]
            condition: Conditioning tensor [batch_size, condition_dim]
            
        Returns:
            action: Sampled action [batch_size, output_dim]
        """
        mean, std = self.forward(x, condition)
        normal = torch.distributions.Normal(mean, std)
        action = normal.rsample()  # rsample uses reparameterization trick
        return action
    
    def log_prob(self, x, condition, action):
        """
        Compute log probability of action under the Gaussian distribution
        
        Args:
            x: Input tensor [batch_size, input_dim]
            condition: Conditioning tensor [batch_size, condition_dim]
            action: Action tensor [batch_size, output_dim]
            
        Returns:
            log_prob: Log probability of action [batch_size]
        """
        mean, std = self.forward(x, condition)
        normal = torch.distributions.Normal(mean, std)
        log_prob = normal.log_prob(action).sum(dim=-1)
        return log_prob


class DiffusionTransformerAgent(BaseAgent):
    def __init__(
        self,
        features,
        odim,
        n_cams,
        use_obs,
        ac_dim,
        ac_chunk,
        train_diffusion_steps,
        eval_diffusion_steps,
        imgs_per_cam=1,
        dropout=0,
        share_cam_features=False,
        early_fusion=False,
        feat_norm=None,
        token_dim=None,
        noise_net_kwargs=dict(),
        rtg_conditioning=False,
        history_type='state',
        exp_reward_d_out=32,
        hist_encoder_d_hidden=2048,
        hist_encoder_num_layer=2,
        learned_history_encoder=None,
        task_conditioning=True,
        encoder_dim=None,
        use_traj_len=False,
        trajlen_conditioning=False,
        discrete_rtg=-1,
        scene_task=False,
        compute_r_pred=False,
        timestep_conditioning=False,
        mask_probability=0,
        mask_dimensions=[],
        random_masking=False,
        noise_obs=False,
        history_conditioning=None,
        randmaskprob_conditioning=False,
        d4rl_pos_token=False,
        state_conditioning=True,
        imfeat=False,
        imfeat_dim=-1,
        exp_net_type='cos',
        num_action_bins=-1,
        use_readout_token=False,
        use_mask_embed=False,
        use_film=False,
        noise_policy=False,
        task_text_dim=0,
        hist_data_type=None,
        split_obs_tokens=False,
    ):
        if imfeat:
            if imfeat_dim > 0:
                d_exp = imfeat_dim
            else:
                d_exp = 512
            if exp_net_type != 'identity':
                d_exp = exp_reward_d_out
        else:
            d_exp = exp_reward_d_out
        if history_conditioning is None:
            history_conditioning = rtg_conditioning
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
            rtg_conditioning=rtg_conditioning,
            history_type=history_type,
            exp_reward_d_out=d_exp,
            hist_encoder_d_hidden=hist_encoder_d_hidden,
            hist_encoder_num_layer=hist_encoder_num_layer,
            task_conditioning=task_conditioning,
            encoder_dim=encoder_dim,
            use_traj_len=use_traj_len,
            trajlen_conditioning=trajlen_conditioning,
            discrete_rtg=discrete_rtg,
            scene_task=scene_task,
            timestep_conditioning=timestep_conditioning,
            history_conditioning=history_conditioning,
            randmaskprob_conditioning=randmaskprob_conditioning,
            d4rl_pos_token=d4rl_pos_token,
            state_conditioning=state_conditioning,
            use_readout_token=use_readout_token,
            use_film=use_film,
            split_obs_tokens=split_obs_tokens,
        )

        self.noise_net = _DiTNoiseNet(
            ac_dim=ac_dim,
            ac_chunk=ac_chunk,
            use_readout_token=use_readout_token,
            **noise_net_kwargs,
        )
        self._ac_dim, self._ac_chunk = ac_dim, ac_chunk
        print(f"Loading diffusion transformer with action chunk: {self._ac_chunk}")
        assert (
            eval_diffusion_steps <= train_diffusion_steps
        ), "Can't eval with more steps!"
        self._train_diffusion_steps = train_diffusion_steps
        self._eval_diffusion_steps = eval_diffusion_steps
        self.diffusion_schedule = DDIMScheduler(
            num_train_timesteps=train_diffusion_steps,
            beta_start=0.0001,
            beta_end=0.02,
            beta_schedule="squaredcos_cap_v2",
            clip_sample=True,
            set_alpha_to_one=True,
            steps_offset=0,
            prediction_type="epsilon",
        )
        self.diffusion_schedule_inverse = DDIMInverseScheduler(
            num_train_timesteps=self._train_diffusion_steps,
            beta_start=0.0001,
            beta_end=0.02,
            beta_schedule="squaredcos_cap_v2",
            clip_sample=True,
            set_alpha_to_one=True,
            steps_offset=0,
            prediction_type="epsilon",
        )
        self.diffusion_guidance = False
        self.history_type = history_type
        self.compute_r_pred = compute_r_pred
        self.mask_probability = mask_probability
        self.mask_dimensions = mask_dimensions
        self.random_masking = random_masking
        self.noise_obs = noise_obs
        self.odim = odim
        self.use_readout_token = use_readout_token
        self.use_mask_embed = use_mask_embed
        self.use_noise_policy = noise_policy

        if use_mask_embed:
            self.mask_embedding = nn.Embedding(1, token_dim)
        # if (self.history_type != 'statefeat' and self.history_type != 'state') and rtg_conditioning:
        #     self._r_pred = DeterministicHead(features.embed_dim, 1, hidden_size=features.embed_dim, num_layers=2)
        # elif compute_r_pred:
        #     # self._r_pred = DeterministicHead(noise_net_kwargs['hidden_dim'], 1, hidden_size=noise_net_kwargs['hidden_dim'], num_layers=2)
        #     self._r_pred = DeterministicHead(noise_net_kwargs['hidden_dim'], 90, hidden_size=noise_net_kwargs['hidden_dim'], num_layers=2)
        if compute_r_pred:
            self._r_pred = DeterministicHead(token_dim, 5, hidden_size=token_dim, num_layers=2)

    def set_noise_policy(self, use_film=False, use_noise_policy=True, use_predicted_noise=False, mean_weight=1):
        self.use_noise_policy = use_noise_policy
        self.noise_policy_film = use_film
        self.use_predicted_noise = use_predicted_noise
        self.mean_weight = mean_weight
        for param in self.parameters():
            param.requires_grad = False
        for module in self.modules():
            if isinstance(module, nn.Dropout):
                module.p = 0.0
        if use_film:
            # self.task_embedding = nn.Embedding(90, 16)
            self.noise_policy = FiLMConditionedMLP(
                input_dim=2*512 + 9,         # Input feature dimension
                output_dim=self.ac_dim*self.ac_chunk,        # Output dimension
                condition_dim=90,     # Condition vector dimension
                n_layers=3,           # 3 layers total (2 hidden + 1 output)
                hidden_size=512,      # Hidden layer size
                dropout=0.1,          # Dropout probability
                final_tanh=False,      # Apply tanh to output
                activation='silu',    # Use SiLU/Swish activation
                use_bias_in_film=True, # Use both scale and shift in FiLM
                log_std_min=-5.0,
                log_std_max=2.0,
            )
        else:
            # self.noise_policy = MLP(2*512 + 9, 2*self.ac_dim*self.ac_chunk, 3, hidden_size=512, dropout=0.1, final_tanh=False, activation='silu')
            self.noise_policy_encoder = MLP(2*512 + 9, 128, 2, hidden_size=256, dropout=0.1, final_tanh=True, activation='silu')
            # self.noise_policy = MLP(128 + self.ac_dim*self.ac_chunk, self.ac_dim*self.ac_chunk, 2, hidden_size=256, dropout=0.1, final_tanh=False, activation='silu')
            self.noise_policy = MLP(128, self.ac_dim*self.ac_chunk, 2, hidden_size=256, dropout=0.1, final_tanh=False, activation='silu')

    # def forward(self, imgs, obs, ac_flat, mask_flat, rtg=None, hist_feat=None, hist_len=None):
    def forward(self, data, verbose=False):
        if self.use_noise_policy:
            if self.noise_policy_film:
                return self.forward_noise_film(data, verbose=verbose)
            else:
                return self.forward_noise(data, verbose=verbose)
        # get observation encoding and sample noise/timesteps
        obs = data['obs']
        mask_flat = data['mask']
        ac_flat = data['actions']
        data['imfeat'] = None
        B, device = obs.shape[0], obs.device
        dtype = obs.dtype

        # add noise to observations. With Libero, this seemed to help with getting it to pay attention to the history. Did not use for D4RL
        if self.noise_obs:
            noise_weight = torch.rand(B,1).to(device=device, dtype=dtype)
            data['obs'][:,0:self.odim] += noise_weight * torch.randn(data['obs'][:,0:self.odim].shape).to(device=device, dtype=dtype)
            noise_weight = torch.rand(B,1).to(device=device, dtype=dtype)
            data['state_feat'] += noise_weight * torch.randn(data['state_feat'].shape).to(device=device, dtype=dtype)
            if 'imgs' in data.keys():
                noise_weight = torch.rand(B,1,1,1,1).to(device=device, dtype=dtype)
                data['imgs']['cam0'] += noise_weight * torch.randn(data['imgs']['cam0'].shape).to(device=device, dtype=dtype)
                noise_weight = torch.rand(B,1,1,1,1).to(device=device, dtype=dtype)
                if 'cam1' in data['imgs'].keys():
                    data['imgs']['cam1'] += noise_weight * torch.randn(data['imgs']['cam1'].shape).to(device=device, dtype=dtype)
                noise_weight = torch.rand(B).to(device=device, dtype=dtype)

        s_t, hist_token, token_names = self.tokenize_obs(data)
        timesteps = torch.randint(
            low=0, high=self._train_diffusion_steps, size=(B,), device=device
        ).long()

        # randomly mask certain tokens. With Libero, this seemed to help with getting it to pay attention to the history. Did not use for D4RL
        if self.mask_probability > 0 and self.random_masking:
            mask = torch.ones(s_t.shape).to(device=device, dtype=dtype)
            if self.use_mask_embed:
                mask_embed = self.mask_embedding(torch.zeros((1), dtype=torch.long).to(device=device))
            for i in range(len(token_names)):
                mask_idx = (np.random.rand(mask.shape[0]) > (1 - self.mask_probability))
                if token_names[i] in self.mask_dimensions:
                    if self.use_mask_embed:
                        s_t[mask_idx, i] = mask_embed
                    else:
                        mask[mask_idx, i] = 0
            if not self.use_mask_embed:
                s_t = torch.multiply(s_t, mask)
        elif self.mask_probability > 0:
            mask = torch.ones(s_t.shape).to(device=device, dtype=dtype)
            mask_idx = (np.random.rand(mask.shape[0]) > (1 - self.mask_probability))
            if self.use_mask_embed:
                mask_embed = self.mask_embedding(torch.zeros((1), dtype=torch.long).to(device=device))
            for i in range(len(token_names)):
                if token_names[i] in self.mask_dimensions:
                    if self.use_mask_embed:
                        s_t[mask_idx, i] = mask_embed
                    else:
                        mask[mask_idx, i] = 0
            if not self.use_mask_embed:
                s_t = torch.multiply(s_t, mask)
        elif self.randmaskprob_conditioning:
            mask = torch.ones(s_t.shape).to(device=device, dtype=dtype)
            if self.use_mask_embed:
                mask_embed = self.mask_embedding(torch.zeros((1), dtype=torch.long).to(device=device))
            for i in range(len(token_names)):
                mask_idx = (torch.rand(mask.shape[0]).to(device=device) > (1 - data['randmaskprob']))
                if token_names[i] in self.mask_dimensions:
                    if self.use_mask_embed:
                        s_t[mask_idx, i] = mask_embed
                    else:
                        mask[mask_idx, i] = 0
            if not self.use_mask_embed:
                s_t = torch.multiply(s_t, mask)

        # diffusion unet logic assumes [B, T, adim]
        mask = mask_flat.reshape((B, self.ac_chunk, self.ac_dim))
        actions = ac_flat.reshape((B, self.ac_chunk, self.ac_dim))
        noise = torch.randn_like(actions).to(dtype=dtype)

        # construct noise actions given real actions, noise, and diffusion schedule
        noise_acs = self.diffusion_schedule.add_noise(actions, noise, timesteps)
        enc_cache, noise_pred = self.noise_net(noise_acs, timesteps, s_t)

        # calculate loss for noise net
        loss = nn.functional.mse_loss(noise_pred, noise, reduction="none")
        loss = (loss * mask).sum(1)  # mask the loss to only consider "real" acs

        # if compute_r_pred is true, trains a small classifier on top of the encoded history to predict RTG, with the hope that
        # this helps learn better features for the history. In general did not find this helped, however.
        if self.compute_r_pred:
            r_pred = self._r_pred(hist_token)
            # loss_r_pred = torch.mean((r_pred.flatten() - data['exp_r_t'].flatten())**2)
            loss_r_pred = F.cross_entropy(r_pred[:,0], data['rtg_bins'])
            classes = torch.argmax(r_pred[:,0], dim=1)
            correct = torch.sum(classes==data['rtg_bins']) / classes.shape[0]
        else:
            loss_r_pred = None
            correct = None
        # if hist_token is not None and self.history_type != 'statefeat':
        #     r_pred = self._r_pred(hist_token)
        #     loss_r_pred = torch.mean((r_pred.flatten() - data['exp_r_t'].flatten())**2)
        # else:
        #     loss_r_pred = None
        # if self.compute_r_pred:
        #     # encoder_embedding = torch.mean(enc_cache[-1], axis=0)
        #     import pdb; pdb.set_trace()
        #     encoder_embedding = hist_token
        #     r_pred = self._r_pred(encoder_embedding)
        #     # loss_r_pred = torch.mean((r_pred.flatten() - data['exp_r_t'].flatten())**2)
        #     loss_r_pred = F.cross_entropy(r_pred, data['oracle_task'])
        #     classes = torch.argmax(r_pred, dim=1)
        #     correct = torch.sum(classes==data['oracle_task']) / classes.shape[0]
        #     import pdb; pdb.set_trace()
        # else:
        #     loss_r_pred = None
        #     correct = None
        return loss.mean(), loss_r_pred, correct

    def forward_noise(self, data, verbose=False):
         # get observation encoding and sample noise/timesteps
        obs = data['obs']
        mask_flat = data['mask']
        ac_flat = data['actions']
        B, device = obs.shape[0], obs.device
        dtype = obs.dtype

        s_t, hist_token, token_names, imfeat = self.tokenize_obs(data)
        timesteps = torch.randint(
            low=0, high=self._train_diffusion_steps, size=(B,), device=device
        ).long()

        mask = mask_flat.reshape((B, self.ac_chunk, self.ac_dim))
        actions = ac_flat.reshape((B, self.ac_chunk, self.ac_dim))
        noise_actions = torch.randn_like(actions).to(dtype=dtype)

        input_feat = torch.cat((obs[:,0:9], imfeat.reshape(-1, 2*512)), dim=1)
        # noise_filter = self.noise_policy(input_feat)
        # noise_mean = noise_filter[:,0:self.ac_chunk*self.ac_dim].reshape(-1, self.ac_chunk, self.ac_dim)
        # noise_std = noise_filter[:,self.ac_chunk*self.ac_dim:].reshape(-1, self.ac_chunk, self.ac_dim)
        # noise_actions = noise_mean + (noise_std + torch.ones_like(noise_actions)) * noise_actions

        noise_policy_features = self.noise_policy_encoder(input_feat)
        noise_delta = self.noise_policy(noise_policy_features)
        # noise_delta = self.noise_policy(torch.cat((noise_policy_features, noise_actions.reshape(-1, self.ac_chunk*self.ac_dim)), dim=1))
        # noise_actions = noise_actions + noise_delta.reshape(-1, self.ac_chunk, self.ac_dim)        
        noise_actions = noise_delta.reshape(-1, self.ac_chunk, self.ac_dim)        

        # set number of steps
        eval_steps = self._eval_diffusion_steps
        enc_cache = self.noise_net.forward_enc(s_t)

        # begin diffusion process
        self.diffusion_schedule.set_timesteps(eval_steps)
        self.diffusion_schedule.alphas_cumprod = (
            self.diffusion_schedule.alphas_cumprod.to(device)
        )
        
        for timestep in self.diffusion_schedule.timesteps:
            # predict noise given timestep
            batched_timestep = timestep.unsqueeze(0).repeat(B).to(device)
            #print(noise_actions.shape, batched_timestep.shape, enc_cache.shape)
            noise_pred = self.noise_net.forward_dec(noise_actions, batched_timestep, enc_cache)

            # take diffusion step
            noise_actions = self.diffusion_schedule.step(
                model_output=noise_pred, timestep=timestep, sample=noise_actions
            ).prev_sample

        # calculate loss for noise net
        loss = nn.functional.mse_loss(noise_actions, actions, reduction="none")
        loss = (loss * mask).sum(1)  # mask the loss to only consider "real" acs
        return loss.mean(), None, None
    
    def forward_noise_film(self, data, verbose=False):
        actions = data['actions'].reshape(-1, self.ac_chunk, self.ac_dim)        
        latent_actions, imfeat = self.invert_action(actions, data['imgs'], data['obs'], task=data['task'], timestep=data['timestep'])
        latent_actions = latent_actions.reshape(-1, self.ac_chunk*self.ac_dim).detach()
        # s_t, hist_token, token_names, imfeat = self.tokenize_obs(data)
        input_feat = torch.cat((data['obs'][:,0:9], imfeat.detach().reshape(-1, 2*512)), dim=1)
        # task_condition = self.task_embedding(data['oracle_task'])
        #noise_actions = self.noise_policy(input_feat, task_condition)
        #loss = nn.functional.mse_loss(noise_actions, latent_actions, reduction="none")
        mean, std = self.noise_policy(input_feat, data['condition_task'])
        normal = torch.distributions.Normal(mean, std)
        log_prob = normal.log_prob(latent_actions).sum(dim=-1)
        loss = -log_prob.mean()
        return loss, None, None

    def get_actions(self, imgs, obs, noise=None, n_steps=None, rtg=None, hist_feat=None, hist_len=None, state_feat=None, 
                    use_guidance=False, hist_dg=None, state_feat_dg=None, traj_len=None, task=None,
                    timestep=None, mask_obs=False, randmaskprob=None, guidance_func=None, guidance_weight=None, imfeat=None):
        # get observation encoding and sample noise
        B, device = obs.shape[0], obs.device
        if mask_obs:
            if state_feat is not None:
                state_feat = torch.zeros(state_feat.shape).to(device=state_feat.device, dtype=obs.dtype)
            obs = torch.zeros(obs.shape).to(device=obs.device, dtype=obs.dtype)
            for k in imgs.keys():
                imgs[k] = torch.zeros(imgs[k].shape).to(device=obs.device, dtype=obs.dtype)
        if randmaskprob is None:
            randmaskprob = torch.rand(B).to(device=device, dtype=obs.dtype)
        data = dict(imgs=imgs, obs=obs, rtg=rtg, hist_feat=hist_feat, hist_len=hist_len, state_feat=state_feat, 
                    hist_dg=hist_dg, state_feat_dg=state_feat_dg, traj_len=traj_len, task=task, timestep=timestep,
                    randmaskprob=randmaskprob, imfeat=imfeat)
        s_t, _, _, imfeat = self.tokenize_obs(data)
        # s_t = self.tokenize_obs(imgs, obs, rtg=rtg, hist_feat=hist_feat, hist_len=hist_len)
        enc_cache = None
        if noise is None:
            noise_actions = torch.randn(B, self.ac_chunk, self.ac_dim, device=device).to(dtype=obs.dtype)
        else:
            noise_actions = noise
        
        # set number of steps
        eval_steps = self._eval_diffusion_steps
        if n_steps is not None:
            assert (
                n_steps <= self._train_diffusion_steps
            ), f"can't be > {self._train_diffusion_steps}"
            eval_steps = n_steps

        enc_cache = self.noise_net.forward_enc(s_t)

        # begin diffusion process
        self.diffusion_schedule.set_timesteps(eval_steps)
        self.diffusion_schedule.alphas_cumprod = (
            self.diffusion_schedule.alphas_cumprod.to(device)
        )
        for timestep in self.diffusion_schedule.timesteps:
            # predict noise given timestep
            batched_timestep = timestep.unsqueeze(0).repeat(B).to(device)
            noise_pred = self.noise_net.forward_dec(noise_actions, batched_timestep, enc_cache)
            #print(f"Noise pref shape: {noise_pred.shape}")

            if use_guidance and guidance_func is not None:
                with torch.enable_grad():
                    alpha = self.diffusion_schedule.alphas_cumprod[timestep]
                    guidance_obs = imfeat.reshape(B, -1)
                    guidance_action = noise_actions.reshape(B, -1)
                    guidance = guidance_func.get_grad(guidance_obs, guidance_action)
                    guidance = guidance.reshape(B, self.ac_chunk, self.ac_dim)
                    noise_pred = noise_pred - 2 * torch.sqrt(1 - alpha) * guidance_weight * guidance


            # take diffusion step
            noise_actions = self.diffusion_schedule.step(
                model_output=noise_pred, timestep=timestep, sample=noise_actions
            ).prev_sample

        # return final action post diffusion
        return noise_actions

    def get_actions_with_filter(self, 
                    imgs, 
                    obs, 
                    q_func,
                    n_samples_per_action=1,
                    n_steps=None, 
                    rtg=None, 
                    hist_feat=None, 
                    hist_len=None, 
                    state_feat=None, 
                    use_guidance=False, 
                    hist_dg=None, 
                    state_feat_dg=None, 
                    traj_len=None, 
                    task=None,
                    timestep=None, 
                    mask_obs=False, 
                    randmaskprob=None, 
                    guidance_func=None,
                    guidance_weight=None,
                    noise_policy_task=None,
                    imfeat=None,
                    mode="random"):
        # get observation encoding and sample noise
        B, device = obs.shape[0], obs.device
        if mask_obs:
            if state_feat is not None:
                state_feat = torch.zeros(state_feat.shape).to(device=state_feat.device, dtype=obs.dtype)
            obs = torch.zeros(obs.shape).to(device=obs.device, dtype=obs.dtype)
            for k in imgs.keys():
                imgs[k] = torch.zeros(imgs[k].shape).to(device=obs.device, dtype=obs.dtype)
        if randmaskprob is None:
            randmaskprob = torch.rand(B).to(device=device, dtype=obs.dtype)
        data = dict(imgs=imgs, obs=obs, rtg=rtg, hist_feat=hist_feat, hist_len=hist_len, state_feat=state_feat, 
                    hist_dg=hist_dg, state_feat_dg=state_feat_dg, traj_len=traj_len, task=task, timestep=timestep,
                    randmaskprob=randmaskprob, imfeat=imfeat)
        s_t, _, _, imfeat = self.tokenize_obs(data)
        s_t = torch.repeat_interleave(s_t, n_samples_per_action, dim=0) 
        imfeat = torch.repeat_interleave(imfeat, n_samples_per_action, dim=0)
        enc_cache = None
        noise_actions = torch.randn(B * n_samples_per_action, self.ac_chunk, self.ac_dim, device=device).to(dtype=obs.dtype) 
        ## s_t shape: (B * n_samples_per_action, 2, 256)
        ## noise_actions shape: (B * n_samples_per_action, chunk_size, 7)
        ## imfeat shape: (B * n_samples_per_action, 2, 512)
        #print(f"s_t shape: {s_t.shape}, noise_actions shape: {noise_actions.shape}, imfeat shape: {imfeat.shape}")

        # set number of steps
        eval_steps = self._eval_diffusion_steps
        if n_steps is not None:
            assert (
                n_steps <= self._train_diffusion_steps
            ), f"can't be > {self._train_diffusion_steps}"
            eval_steps = n_steps

        enc_cache = self.noise_net.forward_enc(s_t)

        # begin diffusion process
        self.diffusion_schedule.set_timesteps(eval_steps)
        self.diffusion_schedule.alphas_cumprod = (
            self.diffusion_schedule.alphas_cumprod.to(device)
        )
        for timestep in self.diffusion_schedule.timesteps:
            # predict noise given timestep
            batched_timestep = timestep.unsqueeze(0).repeat(B * n_samples_per_action).to(device)
            noise_pred = self.noise_net.forward_dec(noise_actions, batched_timestep, enc_cache)

            # take diffusion step
            noise_actions = self.diffusion_schedule.step(
                model_output=noise_pred, timestep=timestep, sample=noise_actions
            ).prev_sample
        q_val = q_func(imfeat.reshape(B * n_samples_per_action, -1), noise_actions.reshape(B * n_samples_per_action, -1))
        #q_val, _ = torch.min(q_val, dim=1, keepdim=True) ## (B * n_samples_per_action, 1)
        q_val_reshaped = q_val.reshape(B, n_samples_per_action)  # (B, n_samples_per_action)
        best_indices = torch.argmax(q_val_reshaped, dim=1)  # (B,) - index of best sample for each batch
        noise_actions_reshaped = noise_actions.reshape(B, n_samples_per_action, self.ac_chunk, self.ac_dim)
        best_actions = noise_actions_reshaped[torch.arange(B), best_indices]  # (B, ac_chunk, ac_dim)
        all_indices = torch.arange(n_samples_per_action, device=best_indices.device)
        mask = all_indices.unsqueeze(0).expand(B, n_samples_per_action) != best_indices.unsqueeze(1)
        bad_actions = noise_actions_reshaped[mask].reshape(B, n_samples_per_action - 1, self.ac_chunk, self.ac_dim)
        return best_actions, bad_actions #(B, n_samples_per_action, ac_chunk, ac_dim)


    def get_actions_perturb(self, imgs, obs, n_steps=None, rtg=None, hist_feat=None, hist_len=None, state_feat=None, 
                    use_guidance=False, hist_dg=None, state_feat_dg=None, traj_len=None, task=None,
                    timestep=None, mask_obs=False, randmaskprob=None, perturbation_idx=0, use_noise_filter=True,
                    noise_policy_task=None):
        # get observation encoding and sample noise
        # print(timestep[0])
        B, device = obs.shape[0], obs.device
        if mask_obs:
            if state_feat is not None:
                state_feat = torch.zeros(state_feat.shape).to(device=state_feat.device, dtype=obs.dtype)
            obs = torch.zeros(obs.shape).to(device=obs.device, dtype=obs.dtype)
            for k in imgs.keys():
                imgs[k] = torch.zeros(imgs[k].shape).to(device=obs.device, dtype=obs.dtype)
        if randmaskprob is None:
            randmaskprob = torch.rand(B).to(device=device, dtype=obs.dtype)
        data = dict(imgs=imgs, obs=obs, rtg=rtg, hist_feat=hist_feat, hist_len=hist_len, state_feat=state_feat, 
                    hist_dg=hist_dg, state_feat_dg=state_feat_dg, traj_len=traj_len, task=task, timestep=timestep,
                    randmaskprob=randmaskprob, imfeat=None)
        s_t, _, _, imfeat = self.tokenize_obs(data)
        # s_t = self.tokenize_obs(imgs, obs, rtg=rtg, hist_feat=hist_feat, hist_len=hist_len)
        enc_cache = None
        noise_actions = torch.randn(B, self.ac_chunk, self.ac_dim, device=device).to(dtype=obs.dtype)
        # noise_actions = torch.rand(B, self.ac_chunk, self.ac_dim, device=device).to(dtype=obs.dtype)
        # noise_actions = torch.zeros_like(noise_actions)

        # if self.use_noise_policy and use_noise_filter:
        if self.use_noise_policy and False:
            input_feat = torch.cat((obs[:,0:9], imfeat.reshape(-1, 2*512)), dim=1)
            if self.noise_policy_film:
                # task_encoding = self.task_embedding(noise_policy_task)
                # noise_actions = self.noise_policy(input_feat, task_encoding[None])
                # noise_actions = noise_actions.reshape(-1, self.ac_chunk, self.ac_dim)
                
                task_encoding = torch.zeros(B, 90).to(device=device, dtype=torch.float32)
                idx = torch.linspace(0, B-1, B).to(dtype=torch.long)
                task_encoding[idx, noise_policy_task] = 1
                # Sample from the Gaussian distribution
                mean, std = self.noise_policy(input_feat, task_encoding)
                # if deterministic:
                    # noise_actions = mean  # Use mean for deterministic actions
                # else:
                    # Sample using reparameterization trick
                eps = torch.randn_like(mean)
                if self.use_predicted_noise:
                    noise_actions = self.mean_weight*mean + eps * std
                else:
                    noise_actions = self.mean_weight*mean
                noise_actions = noise_actions.reshape(-1, self.ac_chunk, self.ac_dim)
            else:
                # noise_filter = self.noise_policy(input_feat)
                # noise_mean = noise_filter[:,0:self.ac_chunk*self.ac_dim].reshape(-1, self.ac_chunk, self.ac_dim)
                # noise_std = noise_filter[:,self.ac_chunk*self.ac_dim:].reshape(-1, self.ac_chunk, self.ac_dim)
                # noise_actions = noise_mean + (noise_std + torch.ones_like(noise_actions)) * noise_actions
                noise_policy_features = self.noise_policy_encoder(input_feat)
                noise_delta = self.noise_policy(noise_policy_features)
                # noise_delta = self.noise_policy(torch.cat((noise_policy_features, noise_actions.reshape(-1, self.ac_chunk*self.ac_dim)), dim=1))
                # print(noise_delta.flatten()[0:10], noise_policy_features.flatten()[0:10])
                #print(torch.sum(torch.abs(noise_actions)), torch.sum(torch.abs(noise_delta)))
                # noise_actions = noise_actions + noise_delta.reshape(-1, self.ac_chunk, self.ac_dim)    
                noise_actions = self.mean_weight*noise_delta.reshape(-1, self.ac_chunk, self.ac_dim)    

        # set number of steps
        eval_steps = self._eval_diffusion_steps
        if n_steps is not None:
            assert (
                n_steps <= self._train_diffusion_steps
            ), f"can't be > {self._train_diffusion_steps}"
            eval_steps = n_steps

        enc_cache = self.noise_net.forward_enc(s_t)

        # begin diffusion process
        self.diffusion_schedule.set_timesteps(eval_steps)
        self.diffusion_schedule.alphas_cumprod = (
            self.diffusion_schedule.alphas_cumprod.to(device)
        )
        
        start = True
        # use_perturb = (timestep[0] < 50)
        use_perturb = False

        # timestep = self.diffusion_schedule.timesteps[0]
        # batched_timestep = timestep.unsqueeze(0).repeat(B).to(device)
        # perturbation = self.diffusion_map_grad(noise_actions, batched_timestep, enc_cache, 
        #                                         self.diffusion_schedule.alphas_cumprod[timestep], rank_idx=0)

        # noise_pred1 = self.noise_net.forward_dec(noise_actions + 1*perturbation, batched_timestep, enc_cache)
        # noise_pred2 = self.noise_net.forward_dec(noise_actions, batched_timestep, enc_cache)
        # noise_pred = noise_pred1 - noise_pred2
        # noise_actions = noise_pred * torch.linalg.norm(noise_actions) / torch.linalg.norm(noise_pred)
        for timestep in self.diffusion_schedule.timesteps:
            # predict noise given timestep
            batched_timestep = timestep.unsqueeze(0).repeat(B).to(device)
            # if start:
            # import pdb; pdb.set_trace()
            # if timestep == 48 and use_perturb:
            if start and use_perturb:
                # noise_actions = torch.randn(B, self.ac_chunk, self.ac_dim, device=device).to(dtype=obs.dtype)
                perturbation = self.diffusion_map_grad(noise_actions, batched_timestep, enc_cache, 
                                                self.diffusion_schedule.alphas_cumprod[timestep], rank_idx=[0])
                # perturbation = self.diffusion_map_grad(noise_actions, batched_timestep, enc_cache, self.diffusion_schedule.alphas_cumprod[timestep], rank_idx=perturbation_idx)
                noise_actions = noise_actions + 5*perturbation
                # noise_actions = 5*perturbation
                # start = False

                # noise_pred1 = self.noise_net.forward_dec(noise_actions + 1*perturbation, batched_timestep, enc_cache)
                # noise_pred2 = self.noise_net.forward_dec(noise_actions, batched_timestep, enc_cache)
                # noise_pred = noise_pred1 - noise_pred2
                # noise_actions = noise_actions + 20*noise_pred
                # noise_pred_original = self.noise_net.forward_dec(noise_actions, batched_timestep, enc_cache)
                # import pdb; pdb.set_trace()
            # else:
            # else:
            noise_pred = self.noise_net.forward_dec(noise_actions, batched_timestep, enc_cache)

            # print(timestep)
            # if timestep == 84:
            #     perturbation = self.diffusion_map_grad(noise_pred, batched_timestep, enc_cache, self.diffusion_schedule.alphas_cumprod[timestep], rank_idx=1)
            #     import pdb; pdb.set_trace()
            #     noise_actions = noise_actions + 25*perturbation
                # noise_actions = perturbation / torch.max(torch.abs(perturbation))

            if self.diffusion_guidance and use_guidance:
                with torch.enable_grad():
                    guidance, max_bin = self.rtg_predictor.get_grad(data, noise_actions, 2)
                alpha = self.diffusion_schedule.alphas_cumprod[timestep]
                # print(torch.linalg.norm(torch.sqrt(1 - alpha) * guidance), torch.linalg.norm(noise_pred), max_bin)
                noise_pred = noise_pred - 2 * torch.sqrt(1 - alpha) * guidance

            # take diffusion step
            noise_actions = self.diffusion_schedule.step(
                model_output=noise_pred, timestep=timestep, sample=noise_actions
            ).prev_sample

        # return final action post diffusion
        return noise_actions

    def get_imfeat(self, imgs):
        tokens = self.embed(imgs, None)
        return tokens

    def diffuse_noise(self, noise_actions, imgs, obs, n_steps=None, rtg=None, hist_feat=None, hist_len=None, state_feat=None, 
                    use_guidance=False, hist_dg=None, state_feat_dg=None, traj_len=None, task=None,
                    timestep=None, mask_obs=False, randmaskprob=None, perturbation_idx=0, use_noise_filter=True,
                    imfeat=None):
        if obs is not None:
            B, device = obs.shape[0], obs.device
        else:
            B, device = imfeat.shape[0], imfeat.device
        #import pdb; pdb.set_trace()
        data = dict(imgs=imgs, obs=obs, rtg=rtg, hist_feat=hist_feat, hist_len=hist_len, state_feat=state_feat, 
                    hist_dg=hist_dg, state_feat_dg=state_feat_dg, traj_len=traj_len, task=task, timestep=timestep,
                    randmaskprob=randmaskprob, imfeat=imfeat)
        #print(task)
        s_t, _, _, imfeat = self.tokenize_obs(data)

        # set number of steps
        eval_steps = self._eval_diffusion_steps
        if n_steps is not None:
            assert (
                n_steps <= self._train_diffusion_steps
            ), f"can't be > {self._train_diffusion_steps}"
            eval_steps = n_steps

        enc_cache = self.noise_net.forward_enc(s_t)

        # begin diffusion process
        self.diffusion_schedule.set_timesteps(eval_steps)
        self.diffusion_schedule.alphas_cumprod = (
            self.diffusion_schedule.alphas_cumprod.to(device)
        )
        for timestep in self.diffusion_schedule.timesteps:
            batched_timestep = timestep.unsqueeze(0).repeat(B).to(device)
            noise_pred = self.noise_net.forward_dec(noise_actions, batched_timestep, enc_cache)

            # take diffusion step
            noise_actions = self.diffusion_schedule.step(
                model_output=noise_pred, timestep=timestep, sample=noise_actions
            ).prev_sample

        # return final action post diffusion
        return noise_actions

    def invert_action(self, actions, imgs, obs, n_steps=None, rtg=None, hist_feat=None, hist_len=None, state_feat=None, 
                    use_guidance=False, hist_dg=None, state_feat_dg=None, traj_len=None, task=None,
                    timestep=None, mask_obs=False, randmaskprob=None, perturbation_idx=0, use_noise_filter=True):
        B, device = obs.shape[0], obs.device
        data = dict(imgs=imgs, obs=obs, rtg=rtg, hist_feat=hist_feat, hist_len=hist_len, state_feat=state_feat, 
                    hist_dg=hist_dg, state_feat_dg=state_feat_dg, traj_len=traj_len, task=task, timestep=timestep,
                    randmaskprob=randmaskprob)
        s_t, _, _, imfeat = self.tokenize_obs(data)

        enc_cache = self.noise_net.forward_enc(s_t)

        eval_steps = self._eval_diffusion_steps
        # eval_steps = 100
        # begin diffusion process
        self.diffusion_schedule_inverse.set_timesteps(eval_steps)
        self.diffusion_schedule_inverse.alphas_cumprod = (
            self.diffusion_schedule_inverse.alphas_cumprod.to(device)
        )

        for timestep in self.diffusion_schedule_inverse.timesteps:
            batched_timestep = timestep.unsqueeze(0).repeat(B).to(device)
            noise_pred = self.noise_net.forward_dec(actions, batched_timestep, enc_cache)

            actions = self.diffusion_schedule_inverse.step(
                model_output=noise_pred, timestep=timestep, sample=actions
            ).prev_sample

        return actions, imfeat

    
    def load_rtg_predictor(self, device, ac_chunk=20):
        '''
        Loads classifier for use with diffusion guidance. Did not end up using diffusion guidance in the final paper, so
        can mostly ignore this.
        '''
        if ac_chunk == 20:
            # file_name = 'rtg_classifier_ac/wandb_rtg_classifier_ac_libero_resnet_gn_2024-11-14_23-46-46'
            file_name = 'rtg_classifier_ac_bin2/wandb_rtg_classifier_ac_bin2_libero_resnet_gn_2024-11-15_03-39-59'
            # file_name = 'rtg_classifier_ac_nostate/wandb_rtg_classifier_ac_nostate_libero_resnet_gn_2024-11-15_17-18-47'
            iter = '20000'
        elif ac_chunk == 5:
            file_name = 'rtg_classifier_ac5/wandb_rtg_classifier_ac5_libero_resnet_gn_2024-11-27_02-56-36'
            iter = '30000'
        with open(f"/home/ajwagen/research/dpt/dit-policy/bc_finetune/{file_name}/exp_config.yaml", "r") as f:
            config_yaml = f.read()
            obs_config = yaml.safe_load(config_yaml)
        rtg_predictor = RTGPredictor(obs_config['params'])
        rtg_predictor = rtg_predictor.to(device=device)
        save_dict = torch.load(f"/home/ajwagen/research/dpt/dit-policy/bc_finetune/{file_name}/model{iter}_pthist.ckpt", map_location=device)
        # save_dict = torch.load(f"/home/ajwagen/research/dpt/dit-policy/bc_finetune/{file_name}/model10000_pthist.ckpt", map_location=device)
        rtg_predictor.load_state_dict(save_dict["model"])
        self.rtg_predictor = rtg_predictor.eval()
        self.diffusion_guidance = True

    def load_rtg_predictor_d4rl_pointmaze(self, device):
        file_name = 'rtgpredictor_ac10_chunkhist_futlen100_histlen200_finalonly/wandb_rtgpredictor_ac10_chunkhist_futlen100_histlen200_finalonly_d4rl_pointmaze_resnet_gn_2025-01-10_22-07-34'
        with open(f"/home/ajwagen/research/dpt/dit-policy/d4rl_pointmaze_models/{file_name}/exp_config.yaml", "r") as f:
            config_yaml = f.read()
            obs_config = yaml.safe_load(config_yaml)
        rtg_predictor = RTGPredictor(obs_config['params'])
        rtg_predictor = rtg_predictor.to(device=device)
        save_dict = torch.load(f"/home/ajwagen/research/dpt/dit-policy/d4rl_pointmaze_models/{file_name}/model.ckpt", map_location=device)
        rtg_predictor.load_state_dict(save_dict["model"])
        self.rtg_predictor = rtg_predictor.eval()
        self.diffusion_guidance = True

    def diffusion_map_grad(self, x, batched_timestep, enc_cache, alpha, rank_idx=0):
        from torch.autograd.functional import jacobian
        with torch.enable_grad():
            x = torch.tensor(x.clone().detach(), requires_grad=True)
            def diffusion_map_func(x_):
            # def diffusion_map_func(z):
                # y = (x_ - torch.sqrt(1-alpha) * self.noise_net.forward_dec(x_, batched_timestep, enc_cache)) / torch.sqrt(alpha)
                y = self.noise_net.forward_dec(x_, batched_timestep, enc_cache)
                return y
            grad = jacobian(diffusion_map_func, x)
        perturbation = None
        for i in range(x.shape[0]):
            grad_i = grad[i,:,:,i]
            grad_i = grad_i.reshape((grad_i.shape[0]*grad_i.shape[1], grad_i.shape[0]*grad_i.shape[1]))
            U, S, V = torch.linalg.svd(grad_i)

            # grad_i2 = torch.zeros_like(grad_i)
            # for i1 in range(10):
            #     for j1 in range(8):
            #         for i2 in range(10):
            #             for j2 in range(8):
            #                 grad_i2[i1*8+j1, i2*8+j2] = grad[0,i1,j1,0,i2,j2]
            for j in range(len(rank_idx)):
                idx = rank_idx[j]
                if idx != 0:
                    sign_multiplier = np.sign(idx)
                    idx = np.abs(idx)
                else:
                    sign_multiplier = 1
                if j == 0:
                    perturbation_i = sign_multiplier * V[:,idx].reshape((x.shape[1], x.shape[2]))
                else:
                    perturbation_i += sign_multiplier * V[:,idx].reshape((x.shape[1], x.shape[2]))
            # perturbation_i = U[:,rank_idx[0]].reshape((x.shape[1], x.shape[2]))
            perturbation_i = perturbation_i[None,:,:] / len(rank_idx)
            if perturbation is None:
                perturbation = perturbation_i
            else:
                perturbation = torch.cat((perturbation, perturbation_i), dim=0)
        return perturbation

        

    @property
    def ac_chunk(self):
        return self._ac_chunk

    @property
    def ac_dim(self):
        return self._ac_dim
