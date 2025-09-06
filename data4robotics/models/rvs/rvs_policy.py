"""Defines the policy class, including the main training step logic."""

from typing import Optional, Tuple, Type, Union

import gym
import numpy as np
# from stable_baselines3.common import policies, type_aliases 
# from stable_baselines3.common.utils import constant_fn
import torch
from torch import nn, optim
# from mingpt.model_mingpt import GPTStateEncoder
from data4robotics.models.rvs import layers, utils
# from data4robotics.models.history_encoder import DeterministicHead
from torch.nn import functional as F



class MLP(nn.Module):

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




class RvS(nn.Module):
    """A Reinforcement Learning via Supervised Learning (RvS) policy."""

    def __init__(
        self,
        observation_space: gym.Space,
        action_space: gym.Space,
        hidden_size: int = 1024,
        depth: int = 2,
        # learning_rate: float = 1e-3,
        rtg_conditioning: bool = False,
        discrete_actions: bool = False,
        goal_conditioning: bool = True,
        use_timesteps: bool = True,
        history_encoder = None,
        rtg_prediction = False,
        only_update_policy = False,
        final_layer_activation = None,
        all_layers_relu = False,
    ):
        """Builds RvS.

        Args:
            observation_space: The policy's observation space
            action_space: The policy's action space
            hidden_size: The width of each hidden layer
            depth: The number of hidden layers
            learning_rate: A learning rate held constant throughout training
            batch_size: The batch size for each gradient step
            activation_fn: The network's activation function
            dropout_p: The dropout probability
            unconditional_policy: If True, ignore goals and act only based on
                observations
            reward_conditioning: If True, condition on a reward scalar instead of future
                observations
            env_name: The name of the environment for which to configure the policy
        """
        super().__init__()

        # self.learning_rate = learning_rate
        self.unconditional_policy = False #unconditional_policy
        self.rtg_conditioning = rtg_conditioning
        self.goal_conditioning = goal_conditioning
        self.discrete_actions = discrete_actions
        self.use_timesteps = use_timesteps
        self.rtg_prediction = rtg_prediction
        self.only_update_policy = only_update_policy
        self.act_dim = action_space.shape[0]
        self.action_bin_width = 8

        if self.discrete_actions:
            self.loss_fn = lambda a_hat, a: F.cross_entropy(a_hat.reshape(-1, a_hat.size(-1)), a.reshape(-1))
        else:
            self.loss_fn = lambda a_hat, a: torch.mean((a_hat - a)**2)

        if history_encoder is not None:
            history_dim = history_encoder.get_output_dim()
        else:
            history_dim = -1
        self.history_encoder = history_encoder

        observation_goal_space = utils.make_obs_goal_space(
            observation_space,
            reward_conditioning=rtg_conditioning,
            xy_conditioning=goal_conditioning,
            history_dim=history_dim,
            timesteps=use_timesteps
        )        
        self.observation_goal_space = observation_goal_space
        self.action_space = action_space
        # lr_schedule = constant_fn(learning_rate)
        # self.lr_schedule = lr_schedule
        # net_arch = [hidden_size] * depth
        # self.net_arch = net_arch
        # layers.DropoutActivation.activation_fn = activation_fn
        # layers.DropoutActivation.p = dropout_p
        # self.model = ExtendedActorCriticPolicy(
        #     observation_goal_space,
        #     action_space,
        #     lr_schedule,
        #     net_arch=net_arch,
        #     activation_fn=layers.DropoutActivation,
        # )
        input_size = observation_goal_space.shape[0]
        # self.model = DeterministicHead(input_size, action_space.shape[0]*8, hidden_size=hidden_size, num_layers=depth)
        if self.discrete_actions:
            output_size = action_space.shape[0]*8
        else:
            output_size = action_space.shape[0]
        self.model = MLP(input_size, output_size, hidden_size, depth, final_layer_activation=final_layer_activation, all_layers_relu=all_layers_relu)
        if rtg_prediction:
            rtg_pred_dim = history_dim + 2 + observation_space.shape[0]
            rtg_output_dim = 1
            # self.rtg_pred_head = nn.Sequential(nn.Linear(rtg_pred_dim, hidden_size), nn.ReLU(), nn.Linear(hidden_size, 3))
            # self.rtg_pred_head = nn.Sequential(nn.Linear(rtg_pred_dim, hidden_size), nn.ReLU(), nn.Linear(hidden_size, 1))
            self.rtg_pred_head = MLP(rtg_pred_dim, rtg_output_dim, hidden_size, 2)

    # def reload_policy_module(self):
    #     self.model = ExtendedActorCriticPolicy(
    #         self.observation_goal_space,
    #         self.action_space,
    #         self.lr_schedule,
    #         net_arch=self.net_arch,
    #         activation_fn=layers.DropoutActivation,
    #     )

    def forward(self, data, verbose=False):
        """Compute a forward pass with the model."""
        states = data['obs']
        timesteps = data['timestep']
        goals = data['task']
        if self.use_timesteps:
            obs = torch.cat((states, timesteps[:,None]), dim=1)
        else:
            obs = states
        if self.history_encoder is not None:
            history = data['hist_feat']
            hist_len = data['hist_len']
            history_feat = self.history_encoder(history, hist_len=hist_len, current_state=data['state_feat'])
            if self.goal_conditioning:
                obs = torch.cat((obs, goals, history_feat), dim=1)
            else:
                obs = torch.cat((obs, history_feat), dim=1)
        else:
            if self.goal_conditioning:
                obs = torch.cat((obs, goals), dim=1)
        if self.rtg_conditioning:
            rtgs = data['rtg']
            obs = torch.cat((obs, rtgs[:,None]), dim=1)
        logits = self.model.forward(obs)
        # actions_out, values, log_prob, logits = self.model.forward(obs)
        if self.discrete_actions:
            actions_out = logits.reshape(-1, 8, self.act_dim)
        else:    
            actions_out = logits
        if self.rtg_prediction:
            assert False, "rtg_prediction not implemented"
            rtg_obs = torch.cat((history_feat, goals[:,0,:], states[:,0,:]), dim=1)
            rtg_pred = self.rtg_pred_head(rtg_obs)
            return None, actions_out, None, rtg_pred
        loss = self.compute_loss(actions_out, data['actions'], data['mask'])
        return loss, None, None

    def get_actions(self, img, state, rtg=None, hist_feat=None, hist_len=None, mask_obs=None, state_feat=None, use_guidance=None,
                    state_feat_dg=None, hist_dg=None, traj_len=None, task=None, timestep=None):
        if self.use_timesteps:
            obs = torch.cat((state, timestep[:,None]), dim=1)
        else:
            obs = state
        if self.history_encoder is not None:
            history = hist_feat
            history_feat = self.history_encoder(history, hist_len=hist_len, current_state=state_feat)
            if self.goal_conditioning:
                obs = torch.cat((obs, goals, history_feat), dim=1)
            else:
                obs = torch.cat((obs, history_feat), dim=1)
        else:
            if self.goal_conditioning:
                obs = torch.cat((obs, goals), dim=1)
        if self.rtg_conditioning:
            rtgs = rtg
            obs = torch.cat((obs, rtgs[:,None]), dim=1)
        logits = self.model.forward(obs)
        if self.discrete_actions:
            actions_out = logits.reshape(-1, 8, self.act_dim)
            # actions_out = torch.argmax(actions_out, dim=1)
            probs = torch.softmax(actions_out, dim=1)
            actions_out = torch.zeros(actions_out.shape[0], self.act_dim).to(device=actions_out.device, dtype=torch.long)
            for i in range(actions_out.shape[0]):
                actions_out[i] = torch.multinomial(probs[i].T, num_samples=1).squeeze(1)
            # actions_out = torch.multinomial(probs, num_samples=1).squeeze(1)
        else:
            actions_out = logits
        return actions_out

    
    def compute_loss(self, action_preds, action_targets, attention_mask):  
        if self.discrete_actions:
            loss = 0
            for i in range(self.act_dim):
                action_pred = action_preds[:,:,i]
                action_target = action_targets[:,i]
                # action_pred = action_pred.reshape(-1, self.action_bin_width)[attention_mask.reshape(-1) > 0]
                # action_target = action_target.reshape(-1, 1)[attention_mask.reshape(-1) > 0]
                loss = loss + self.loss_fn(action_pred, action_target) / self.act_dim
        else:
            loss = self.loss_fn(action_preds, action_targets)
        return loss

    # def configure_optimizers(self, config) -> optim.Optimizer:
    #     """Configures the optimizer used by PyTorch Lightning."""
    #     # optim_groups = self.history_encoder.configure_optimizers(config)
    #     # optim_groups.append({"params": self.rtg_pred_head.parameters(), "weight_decay": 0.0})
    #     # optimizer = torch.optim.AdamW(optim_groups, lr=self.learning_rate)
    #     # return optimizer

    #     if self.only_update_policy:
    #         optimizer = torch.optim.AdamW(self.model.parameters(), lr=self.learning_rate)
    #     elif self.history_encoder is not None:
    #         optim_groups = self.history_encoder.configure_optimizers(config)
    #         optim_groups.append({"params": self.model.parameters(), "weight_decay": 0.0},)
    #         if self.rtg_prediction:
    #             optim_groups.append({"params": self.rtg_pred_head.parameters(), "weight_decay": 0.0})
    #         optimizer = torch.optim.AdamW(optim_groups, lr=self.learning_rate)
    #         #optimizer = torch.optim.Adam(optim_groups, lr=self.learning_rate)
    #     else:
    #         #optimizer = torch.optim.Adam(self.parameters(), lr=self.learning_rate)
    #         optimizer = torch.optim.AdamW(self.parameters(), lr=self.learning_rate)
    #     return optimizer
    


# class ExtendedActorCriticPolicy(policies.ActorCriticPolicy):
#     """Extends the functionality of stable-baseline3's ActorCriticPolicy.

#     The extended functionality includes:
#     - Action and value predictions at the same time as evaluating probabilities.
#     - The option to skip value function computation.
#     """

#     def __init__(
#         self,
#         observation_space: gym.Space,
#         action_space: gym.Space,
#         lr_schedule: type_aliases.Schedule,
#         compute_values: bool = False,
#         **kwargs,
#     ):
#         """Builds ExtendedActorCriticPolicy.

#         Args:
#             observation_space: The policy's observation space.
#             action_space: The policy's action space.
#             lr_schedule: A learning rate schedule.
#             compute_values: We'll skip value function computation unless this is True.
#             **kwargs: Keyword arguments passed along to parent class.
#         """
#         self.compute_values = compute_values

#         super(ExtendedActorCriticPolicy, self).__init__(
#             observation_space,
#             action_space,
#             lr_schedule,
#             **kwargs,
#         )

#     def _build(self, lr_schedule: type_aliases.Schedule) -> None:
#         super(ExtendedActorCriticPolicy, self)._build(lr_schedule)
#         # Skip unused value function computation
#         if not self.compute_values:
#             self.value_net = nn.Sequential()  # Identity function
#             self.optimizer = self.optimizer_class(
#                 self.parameters(),
#                 lr=lr_schedule(1),
#                 **self.optimizer_kwargs,
#             )


