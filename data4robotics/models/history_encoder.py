# import robomimic.utils.tensor_utils as TensorUtils
import torch
import torch.nn as nn
from torch.nn import functional as F

# from libero.lifelong.models.modules.rgb_modules import *
# from libero.lifelong.models.modules.language_modules import *
from data4robotics.models.transformer_modules import *
# from libero.lifelong.models.base_policy import BasePolicy
# from libero.lifelong.models.policy_head import *

# from libero.lifelong.history_encoder.decision_transformer import StateEncoderDT
# from libero.lifelong.utils import torch_load_model
from diffusers.schedulers.scheduling_ddim import DDIMScheduler
import collections


###############################################################################
#
# A model handling extra input modalities besides images at time t.
#
###############################################################################


def torch_load_model(model_path, map_location=None):
    model_dict = torch.load(model_path, map_location=map_location)
    cfg = None
    if "cfg" in model_dict:
        cfg = model_dict["cfg"]
    if "previous_masks" in model_dict:
        previous_masks = model_dict["previous_masks"]
    return model_dict["state_dict"], cfg, previous_masks


def recursive_dict_list_tuple_apply(x, type_func_dict):
    """
    Recursively apply functions to a nested dictionary or list or tuple, given a dictionary of 
    {data_type: function_to_apply}.

    Args:
        x (dict or list or tuple): a possibly nested dictionary or list or tuple
        type_func_dict (dict): a mapping from data types to the functions to be 
            applied for each data type.

    Returns:
        y (dict or list or tuple): new nested dict-list-tuple
    """
    assert(list not in type_func_dict)
    assert(tuple not in type_func_dict)
    assert(dict not in type_func_dict)

    if isinstance(x, (dict, collections.OrderedDict)):
        new_x = collections.OrderedDict() if isinstance(x, collections.OrderedDict) else dict()
        for k, v in x.items():
            new_x[k] = recursive_dict_list_tuple_apply(v, type_func_dict)
        return new_x
    elif isinstance(x, (list, tuple)):
        ret = [recursive_dict_list_tuple_apply(v, type_func_dict) for v in x]
        if isinstance(x, tuple):
            ret = tuple(ret)
        return ret
    else:
        for t, f in type_func_dict.items():
            if isinstance(x, t):
                return f(x)
        else:
            raise NotImplementedError(
                'Cannot handle data type %s' % str(type(x)))
        
def reshape_dimensions_single(x, begin_axis, end_axis, target_dims):
    """
    Reshape selected dimensions in a tensor to a target dimension.

    Args:
        x (torch.Tensor): tensor to reshape
        begin_axis (int): begin dimension
        end_axis (int): end dimension (inclusive)
        target_dims (tuple or list): target shape for the range of dimensions
            (@begin_axis, @end_axis)

    Returns:
        y (torch.Tensor): reshaped tensor
    """
    assert(begin_axis <= end_axis)
    assert(begin_axis >= 0)
    assert(end_axis < len(x.shape))
    assert(isinstance(target_dims, (tuple, list)))
    s = x.shape
    final_s = []
    for i in range(len(s)):
        if i == begin_axis:
            final_s.extend(target_dims)
        elif i < begin_axis or i > end_axis:
            final_s.append(s[i])
    return x.reshape(*final_s)
        
def join_dimensions(x, begin_axis, end_axis):
    """
    Joins all dimensions between dimensions (@begin_axis, @end_axis) into a flat dimension, for
    all tensors in nested dictionary or list or tuple.

    Args:
        x (dict or list or tuple): a possibly nested dictionary or list or tuple
        begin_axis (int): begin dimension
        end_axis (int): end dimension

    Returns:
        y (dict or list or tuple): new nested dict-list-tuple
    """
    return recursive_dict_list_tuple_apply(
        x,
        {
            torch.Tensor: lambda x, b=begin_axis, e=end_axis: reshape_dimensions_single(
                x, begin_axis=b, end_axis=e, target_dims=[-1]),
            np.ndarray: lambda x, b=begin_axis, e=end_axis: reshape_dimensions_single(
                x, begin_axis=b, end_axis=e, target_dims=[-1]),
            type(None): lambda x: x,
        }
    )


# class DeterministicHead(nn.Module):
#     def __init__(self, input_size, output_size, hidden_size=1024, num_layers=2):

#         super().__init__()
#         sizes = [input_size] + [hidden_size] * num_layers + [output_size]
#         layers = []
#         for i in range(num_layers):
#             layers += [nn.Linear(sizes[i], sizes[i + 1]), nn.ReLU()]
#         layers += [nn.Linear(sizes[-2], sizes[-1])]

#         # if self.action_squash:
#         #     layers += [nn.Tanh()]

#         self.net = nn.Sequential(*layers)

#     def forward(self, x):
#         y = self.net(x)
#         return y

class DeterministicHead(nn.Module):

    """
    Simple MLP that predicts next action a from past states s.
    """

    def __init__(self, input_dim, output_dim, hidden_size, n_layer, dropout=0.1, final_layer_activation=None, all_layers_relu=False):
        super().__init__()

        self.hidden_size = hidden_size

        layers = [nn.Linear(input_dim, hidden_size)]
        for _ in range(n_layer-1):
            layers.extend([
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_size, hidden_size)
            ])
        if all_layers_relu:
            layers.extend([
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_size, output_dim),
            ])
        else:
            layers.extend([
                nn.Linear(hidden_size, output_dim),
            ])
        if final_layer_activation == 'tanh':
            layers.append(nn.Tanh())
        self.model = nn.Sequential(*layers)

    def forward(self, inputs):
        return self.model(inputs)
    


class ExtraModalityTokens(nn.Module):
    def __init__(
        self,
        use_joint=False,
        use_gripper=False,
        use_ee=False,
        use_rtg=False,
        use_traj_len=False,
        extra_num_layers=0,
        extra_hidden_size=64,
        extra_embedding_size=32,
        joint_states_dim=7
    ):
        """
        This is a class that maps all extra modality inputs into tokens of the same size
        """
        super().__init__()
        self.use_joint = use_joint
        self.use_gripper = use_gripper
        self.use_ee = use_ee
        self.use_rtg = use_rtg
        self.use_traj_len = use_traj_len
        self.extra_embedding_size = extra_embedding_size

        gripper_states_dim = 2
        ee_dim = 3

        self.num_extra = int(use_joint) + int(use_gripper) + int(use_ee)

        extra_low_level_feature_dim = (
            int(use_joint) * joint_states_dim
            + int(use_gripper) * gripper_states_dim
            + int(use_ee) * ee_dim
        )

        assert extra_low_level_feature_dim > 0, "[error] no extra information"

        self.extra_encoders = {}

        def generate_proprio_mlp_fn(modality_name, extra_low_level_feature_dim):
            assert extra_low_level_feature_dim > 0  # we indeed have extra information
            if extra_num_layers > 0:
                layers = [nn.Linear(extra_low_level_feature_dim, extra_hidden_size)]
                for i in range(1, extra_num_layers):
                    layers += [
                        nn.Linear(extra_hidden_size, extra_hidden_size),
                        nn.ReLU(inplace=True),
                    ]
                layers += [nn.Linear(extra_hidden_size, extra_embedding_size)]
            else:
                layers = [nn.Linear(extra_low_level_feature_dim, extra_embedding_size)]

            self.proprio_mlp = nn.Sequential(*layers)
            self.extra_encoders[modality_name] = {"encoder": self.proprio_mlp}

        for (proprio_dim, use_modality, modality_name) in [
            (joint_states_dim, self.use_joint, "joint_states"),
            (gripper_states_dim, self.use_gripper, "gripper_states"),
            (ee_dim, self.use_ee, "ee_states"),
            (1, self.use_rtg, "rtg_states"),
            (1, self.use_traj_len, "traj_len")
        ]:

            if use_modality:
                generate_proprio_mlp_fn(modality_name, proprio_dim)

        self.encoders = nn.ModuleList(
            [x["encoder"] for x in self.extra_encoders.values()]
        )

    def forward(self, obs_dict):
        """
        obs_dict: {
            (optional) joint_stats: (B, T, 7),
            (optional) gripper_states: (B, T, 2),
            (optional) ee: (B, T, 3)
        }
        map above to a latent vector of shape (B, T, H)
        """
        tensor_list = []

        for (use_modality, modality_name) in [
            (self.use_joint, "joint_states"),
            (self.use_gripper, "gripper_states"),
            (self.use_ee, "ee_states"),
            (self.use_rtg, "rtg_states"),
            (self.use_traj_len, "traj_len")
        ]:

            if use_modality:
                tensor_list.append(
                    self.extra_encoders[modality_name]["encoder"](
                        obs_dict[modality_name]
                    )
                )

        x = torch.stack(tensor_list, dim=-2)
        return x


class BasePolicy(nn.Module):
    def __init__(self, cfg, shape_meta):
        super().__init__()
        self.cfg = cfg
        self.device = cfg.device
        self.shape_meta = shape_meta

        policy_cfg = cfg.policy

        # add data augmentation for rgb inputs
        # color_aug = eval(policy_cfg.color_aug.network)(
            # **policy_cfg.color_aug.network_kwargs
        # )

        # try:
        #     policy_cfg.translation_aug.network_kwargs["input_shape"] = shape_meta[
        #         "all_shapes"
        #     ][cfg.data.obs.modality.rgb[0]]
        #     translation_aug = eval(policy_cfg.translation_aug.network)(
        #         **policy_cfg.translation_aug.network_kwargs
        #     )
        #     self.img_aug = DataAugGroup((color_aug, translation_aug))
        # except:
        #     self.img_aug = None

    def forward(self, data):
        """
        The forward function for training.
        """
        raise NotImplementedError

    def get_action(self, data):
        """
        The api to get policy's action.
        """
        raise NotImplementedError

    def _get_img_tuple(self, data):
        img_tuple = tuple(
            [data["obs"][img_name] for img_name in self.image_encoders.keys()]
        )
        return img_tuple

    def _get_aug_output_dict(self, out):
        img_dict = {
            img_name: out[idx]
            for idx, img_name in enumerate(self.image_encoders.keys())
        }
        return img_dict

    def compute_loss(self, data, reduction="mean"):
        data = self.preprocess_input(data, train_mode=True)
        dist = self.forward(data)
        loss = self.policy_head.loss_fn(dist, data["actions"], reduction)
        return loss

    def reset(self):
        """
        Clear all "history" of the policy if there exists any.
        """
        pass



class HistoryTrainer(BasePolicy):
    """
    Input: (o_{t-H}, ... , o_t)
    Output: a_t or distribution of a_t
    """

    def __init__(self, cfg, shape_meta, p_dropout=None):
        super().__init__(cfg, shape_meta)
        policy_cfg = cfg.policy
        self.joint_dim = shape_meta['all_shapes']['joint_states'][0] #32

        ### 1. encode image
        embed_size = policy_cfg.embed_size

        ### 3. encode extra information (e.g. gripper, joint_state)
        self.extra_encoder = ExtraModalityTokens(
            use_joint=cfg.data.use_joint,
            use_gripper=cfg.data.use_gripper,
            use_ee=cfg.data.use_ee,
            use_rtg=False,
            use_traj_len=False,
            extra_num_layers=policy_cfg.extra_num_layers,
            extra_hidden_size=policy_cfg.extra_hidden_size,
            extra_embedding_size=embed_size,
            joint_states_dim=self.joint_dim
        )

        ### 4. define temporal transformer
        policy_cfg.temporal_position_encoding.network_kwargs.input_size = embed_size
        self.temporal_position_encoding_fn = eval(
            policy_cfg.temporal_position_encoding.network
        )(**policy_cfg.temporal_position_encoding.network_kwargs)

        if p_dropout is None:
            p_dropout = policy_cfg.transformer_dropout
        self.temporal_transformer = TransformerDecoder(
            input_size=embed_size,
            num_layers=policy_cfg.transformer_num_layers,
            num_heads=policy_cfg.transformer_num_heads,
            head_output_size=policy_cfg.transformer_head_output_size,
            mlp_hidden_size=policy_cfg.transformer_mlp_hidden_size,
            dropout=p_dropout,
        )

        self.regression_head = DeterministicHead(embed_size, 1, hidden_size=1024, num_layers=2)

        self.latent_queue = []
        self.max_seq_len = policy_cfg.transformer_max_seq_len
        

    def temporal_encode(self, x):
        pos_emb = self.temporal_position_encoding_fn(x)
        x = x + pos_emb.unsqueeze(1)  # (B, T, num_modality, E)
        sh = x.shape
        self.temporal_transformer.compute_mask(x.shape)
        # x = TensorUtils.join_dimensions(x, 1, 2)  # (B, T*num_modality, E)
        x = join_dimensions(x, 1, 2)
        x = self.temporal_transformer(x)
        x = x.reshape(*sh)
        return x[:, :, 0]  # (B, T, E)

    def spatial_encode(self, data):
        # 1. encode extra
        B,T,_ = data['joint_states'].shape
        device = data['joint_states'].device
        hist_len = data['hist_len']
        joint_states = torch.cat((data['joint_states_hist'], torch.zeros(B,T,self.joint_dim).to(device=device)),dim=1)
        B_idx = torch.linspace(0,B-1,B).to(dtype=torch.long)
        B_idx = torch.outer(B_idx, torch.ones(T).to(dtype=torch.long))
        T_idx = torch.linspace(0,T-1,T).to(dtype=torch.long)
        T_idx = torch.outer(hist_len.cpu(), torch.ones(T).to(dtype=torch.long)) + torch.outer(torch.ones(B).to(dtype=torch.long), T_idx)
        joint_states[B_idx,T_idx] = data['joint_states']
        data['joint_states'] = joint_states
        
        try:
            if data['gripper_states_hist'] is not None:
                gripper_states = torch.cat((data['gripper_states_hist'], torch.zeros(B,T,2).to(device=device)),dim=1)
                gripper_states[B_idx,T_idx] = data['gripper_states']
                data['gripper_states'] = gripper_states
        except:
            data['gripper_states'] = None

        # data['obs']['traj_len'] = torch.outer(data['obs']['traj_len'], torch.ones(joint_states.shape[1]).to(device=joint_states.device, dtype=torch.long))
        # data['obs']['traj_len'] = data['obs']['traj_len'][:,:,None]
        extra = self.extra_encoder(data)  # (B, T, num_extra, E)
        return extra

    def forward(self, data):
        x = self.spatial_encode(data)
        x = self.temporal_encode(x)
        dist = self.regression_head(x)
        return dist
    
    def forward_features(self, data):
        x = self.spatial_encode(data)
        x = self.temporal_encode(x)
        return x
    
    
    
   
class RTGPredictor(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.num_bins = cfg['rtg_predictor']['num_bins']
        self.exp_reward_d_out = cfg['exp_reward']['d_out']
        self.max_rtg = cfg['rtg_predictor']['max_rtg']
        self.discrete_prediction = cfg['rtg_predictor']['discrete_prediction']
        self.noisy_actions = cfg['rtg_predictor']['noisy_actions']
        self.use_actions = cfg['rtg_predictor']['use_actions']
        self.use_traj_len = cfg['rtg_predictor']['use_traj_len']
        self.use_hist_len = cfg['rtg_predictor']['use_hist_len']
        self.use_step = cfg['rtg_predictor']['use_step']
        self.use_history = cfg['rtg_predictor']['use_history']
        self.use_im = cfg['rtg_predictor']['use_im']
        self.use_noise_step = cfg['rtg_predictor']['use_noise_step']
        try:
            self.use_state = cfg['rtg_predictor']['use_state']
        except:
            self.use_state = True
        self.pred_type = cfg['rtg_predictor']['pred_type']
        if self.pred_type == 'rtg':
            self.supervise_key = 'rtg'
        elif self.pred_type == 'reward':
            self.supervise_key = 'exp_r_t'
        self.min_rtg = 0
        self.bin_boundaries = torch.linspace(self.min_rtg, self.max_rtg, self.num_bins)

        d_out = self.num_bins if self.discrete_prediction else 1
        d_in = 0
        if self.use_history:
            d_in += self.exp_reward_d_out**2
        if self.use_state:
            d_in += self.exp_reward_d_out
            # d_in += cfg['task']['obs_dim']
        if self.use_actions:
            d_in += cfg['task']['ac_dim']*cfg['ac_chunk']
        if self.use_traj_len:
            d_in += 1
        if self.use_hist_len:
            d_in += 1
        if self.use_step:
            d_in += 1
        if self.use_im:
            d_in += 512
        if self.use_noise_step:
            d_in += 1
        
        # self.hist_net = DeterministicHead(2*self.exp_reward_d_out, 64, 1024, 2)
        # self.act_net = DeterministicHead(self.exp_reward_d_out+cfg['task']['ac_dim']*cfg['ac_chunk'], 64, 1024, 2)
        # self.final_net = DeterministicHead(128, d_out, 256, 2)
        # encode_dim = 512
        self.network = DeterministicHead(d_in, d_out, cfg['rtg_predictor']['hidden_size'], cfg['rtg_predictor']['num_layer'])
        # net1 = DeterministicHead(d_in, encode_dim, hidden_size=2048, num_layers=2)
        # linlayer = nn.Linear(encode_dim, encode_dim)
        # net2 = DeterministicHead(encode_dim, d_out, hidden_size=256, num_layers=2)
        # self.network = nn.Sequential(net1, linlayer, net2)
        # self.network = DeterministicHead(d_in, d_out, hidden_size=cfg['rtg_predictor']['hidden_size'], num_layers=cfg['rtg_predictor']['num_layer'])
        
        if self.noisy_actions:
            self._train_diffusion_steps = cfg['agent']['train_diffusion_steps']
            self.diffusion_schedule = DDIMScheduler(
                num_train_timesteps=cfg['agent']['train_diffusion_steps'],
                beta_start=0.0001,
                beta_end=0.02,
                beta_schedule="squaredcos_cap_v2",
                clip_sample=True,
                set_alpha_to_one=True,
                steps_offset=0,
                prediction_type="epsilon",
            )
        
    def forward(self, data, verbose=False):
        hist_feat = data['hist_feat']
        state_feat = data['state_feat']
        # state_feat = data['obs']
        actions = data['actions']
        B = actions.shape[0]
        device = actions.device

        if self.noisy_actions:
            timesteps = torch.randint(
                low=0, high=self._train_diffusion_steps, size=(B,), device=device
            ).long()
            noise = torch.randn_like(actions)
            noise_acs = self.diffusion_schedule.add_noise(actions, noise, timesteps)
        else:
            noise_acs = actions
        feat = None
        if self.use_history:
            feat = hist_feat
        if self.use_state:
            if feat is None:
                feat = state_feat
            else:
                feat = torch.cat((feat, state_feat), dim=1)
        if self.use_actions:
            if feat is None:
                feat = noise_acs
            else:
                feat = torch.cat((feat, noise_acs), dim=1)
        if self.use_traj_len:
            if feat is None:
                feat = data['traj_len'].to(dtype=torch.float32)
            else:
                feat = torch.cat((feat, data['traj_len']), dim=1)
        if self.use_hist_len:
            if feat is None:
                feat = data['hist_len'][:,None].to(dtype=torch.float) / 100
            else:
                feat = torch.cat((feat, data['hist_len'][:,None].to(dtype=torch.float) / 100), dim=1)
        if self.use_step:
            if feat is None:
                feat = data['timestep'][:,None].to(dtype=torch.float32)
            else:
                feat = torch.cat((feat, data['timestep'][:,None]), dim=1)
        if self.use_im:
            if feat is None:
                feat = data['im_feat']
            else:
                feat = torch.cat((feat, data['im_feat']), dim=1)
        if self.use_noise_step:
            feat = torch.cat((feat, timesteps[:,None]), dim=1)

        # feat1 = torch.cat((hist_feat, state_feat), dim=1)
        # feat2 = torch.cat((state_feat, noise_acs), dim=1)
        # out1 = self.hist_net(feat1)
        # out2 = self.act_net(feat2)
        # feat = torch.cat((out1, out2), dim=1)
        # logits = self.final_net(feat)

        logits = self.network(feat)
        if self.discrete_prediction:
            # rtg_bins = self.bin_rtg(data)
            rtg_bins = data['rtg_bins']
            loss = F.cross_entropy(logits, rtg_bins)
            classes = torch.argmax(logits, dim=1)
            correct = torch.sum(classes==rtg_bins) / classes.shape[0]
            if verbose:
                str_out = ''
                for i in range(10):
                    str_out += f"({rtg_bins[i].item()}, {classes[i].item()}); "
                print(str_out)
        else:
            loss = torch.mean((logits.flatten() - data[self.supervise_key].flatten())**2)
            correct = None
            if verbose:
                str_out = ''
                for i in range(5):
                    str_out += f"({np.round(data[self.supervise_key][i].item(), decimals=4)}, {np.round(logits[i].item(), decimals=4)}); "
                print(str_out)
        return loss, None, correct
    
    def forward_probabilities(self, data, action):
        # hist_feat = data['hist_feat']
        # state_feat = data['state_feat']
        hist_feat = data['hist_dg']
        state_feat = data['state_feat_dg']
        noise_acs = torch.tensor(action.clone().detach(), requires_grad=True)
        noise_acs = noise_acs.reshape((noise_acs.shape[0], -1))
        feat = hist_feat
        if self.use_state:
            feat = torch.cat((feat, state_feat), dim=1)
        if self.use_actions:
            feat = torch.cat((feat, noise_acs), dim=1)
        # feat = torch.cat((hist_feat, state_feat, noise_acs), dim=1)
        if self.use_traj_len:
            feat = torch.cat((feat, data['traj_len']), dim=1)
        if self.use_hist_len:
            feat = torch.cat((feat, data['hist_len'][:,None].to(dtype=torch.float) / 100), dim=1)
        logits = self.network(feat)
        probabilities = F.softmax(logits.flatten())
        return probabilities, noise_acs
    
    def bin_rtg(self, data):
        rtg_bins = -torch.ones(data['rtg'].shape).to(device=data['rtg'].device, dtype=torch.long)
        for i in range(self.num_bins-1):
            in_bin1 = data['rtg'] >= self.bin_boundaries[i]
            in_bin2 = data['rtg'] < self.bin_boundaries[i+1]
            in_bin = in_bin1 * in_bin2
            rtg_bins[in_bin] = i
        rtg_bins[rtg_bins < 0] = self.num_bins - 1
        return rtg_bins
    
    def get_grad(self, data, action, goal_rtg):
        probabilities, grad_actions = self.forward_probabilities(data, action)
        goal_probability = torch.log(probabilities[goal_rtg])
        act_grad = torch.autograd.grad(outputs=goal_probability, inputs=grad_actions)[0]
        act_grad = act_grad.reshape(action.shape)
        max_action = np.argmax(probabilities.detach().cpu().numpy())
        return act_grad, max_action
    
    def set_bins(self, bin_boundaries):
        self.bin_boundaries = bin_boundaries


class Critic(nn.Module):
    def __init__(self, obs_dim, act_dim, hidden_size=256, num_layers=2, tau=0.005, gamma=0.99, lr=3e-4):
        super().__init__()
        input_dim = obs_dim + act_dim
        self.critic1 = DeterministicHead(input_dim, 1, hidden_size, num_layers)
        self.critic2 = DeterministicHead(input_dim, 1, hidden_size, num_layers)
        self.target_critic1 = copy.deepcopy(self.critic1)
        self.target_critic2 = copy.deepcopy(self.critic2)
        self.critic1_optimizer = torch.optim.Adam(self.critic1.parameters(), lr=lr)
        self.critic2_optimizer = torch.optim.Adam(self.critic2.parameters(), lr=lr)
        self.tau = tau
        self.gamma = gamma

    def forward(self, obs, action):
        x = torch.cat([obs, action], dim=-1)
        q1 = self.critic1(x)
        q2 = self.critic2(x)
        return q1, q2

    def target(self, obs, action):
        x = torch.cat([obs, action], dim=-1)
        q1 = self.target_critic1(x)
        q2 = self.target_critic2(x)
        return q1, q2

    def update_critic(self, obs, action, next_obs, next_action, reward, dones):
        with torch.no_grad():
            target_q1, target_q2 = self.target(next_obs, next_action)
            target_q_min = torch.min(target_q1, target_q2)
            target_q = reward + self.gamma * (1 - dones) * target_q_min
        q1_pred, q2_pred = self.forward(obs, action)
        critic1_loss = F.mse_loss(q1_pred, target_q)
        critic2_loss = F.mse_loss(q2_pred, target_q)
        self.critic1_optimizer.zero_grad()
        critic1_loss.backward()
        self.critic1_optimizer.step()
        self.critic2_optimizer.zero_grad()
        critic2_loss.backward()
        self.critic2_optimizer.step()
        return {
            "critic1_loss": critic1_loss.item(),
            "critic2_loss": critic2_loss.item(),
            "q1": q1_pred.mean().item(),
            "q2": q2_pred.mean().item(),
            "target_q": target_q.mean().item(),
        }

    def update_target(self):
        with torch.no_grad():
            for param, target_param in zip(self.critic1.parameters(), self.target_critic1.parameters()):
                target_param.data.mul_(1 - self.tau).add_(param.data, alpha=self.tau)
            for param, target_param in zip(self.critic2.parameters(), self.target_critic2.parameters()):
                target_param.data.mul_(1 - self.tau).add_(param.data, alpha=self.tau)

    def get_grad(self, obs, action):
        obs = obs.detach()
        action = action.clone().detach().requires_grad_(True)
        x = torch.cat([obs, action], dim=-1)
        q1 = self.critic1(x)
        q2 = self.critic2(x)
        q_min = torch.min(q1, q2).sum()
        grad = torch.autograd.grad(q_min, action, create_graph=False)[0]
        return grad
