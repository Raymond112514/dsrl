import numpy as np
import torch
import torch.nn as nn
from torch.nn import functional as F

import transformers

from data4robotics.models.decision_transformer.models.model import TrajectoryModel
from data4robotics.models.decision_transformer.models.trajectory_gpt2 import GPT2Model


class DecisionTransformer(TrajectoryModel):

    """
    This model uses GPT to model (Return_1, state_1, action_1, Return_2, state_2, ...)
    """

    def __init__(
            self,
            state_dim,
            act_dim,
            hidden_size,
            max_length=None,
            max_ep_len=4096,
            action_tanh=True,
            **kwargs
    ):
        super().__init__(state_dim, act_dim, max_length=max_length)

        self.hidden_size = hidden_size
        config = transformers.GPT2Config(
            vocab_size=1,  # doesn't matter -- we don't use the vocab
            n_embd=hidden_size,
            **kwargs
        )

        # note: the only difference between this GPT2Model and the default Huggingface version
        # is that the positional embeddings are removed (since we'll add those ourselves)
        self.transformer = GPT2Model(config)

        self.embed_timestep = nn.Embedding(max_ep_len, hidden_size)
        self.embed_return = torch.nn.Linear(1, hidden_size)
        self.embed_state = torch.nn.Linear(self.state_dim, hidden_size)
        self.embed_action = torch.nn.Linear(self.act_dim, hidden_size)
        self.embed_goal = torch.nn.Linear(2, hidden_size)

        self.embed_ln = nn.LayerNorm(hidden_size)

        # note: we don't predict states or returns for the paper
        self.predict_state = torch.nn.Linear(hidden_size, self.state_dim)
        self.predict_action = nn.Sequential(
            *([nn.Linear(hidden_size, self.act_dim)] + ([nn.Tanh()] if action_tanh else []))
        )
        self.predict_return = torch.nn.Linear(hidden_size, 1)

    def forward(self, states, actions, rewards, returns_to_go, timesteps, attention_mask=None, goals=None):
        batch_size, seq_length = states.shape[0], states.shape[1]

        if attention_mask is None:
            # attention mask for GPT: 1 if can be attended to, 0 if not
            attention_mask = torch.ones((batch_size, seq_length), dtype=torch.long)

        # embed each modality with a different head
        state_embeddings = self.embed_state(states)
        action_embeddings = self.embed_action(actions)
        returns_embeddings = self.embed_return(returns_to_go)
        time_embeddings = self.embed_timestep(timesteps)
        if goals is not None:
            goal_embeddings = self.embed_goal(goals)

        # time embeddings are treated similar to positional embeddings
        state_embeddings = state_embeddings + time_embeddings
        action_embeddings = action_embeddings + time_embeddings
        returns_embeddings = returns_embeddings + time_embeddings
        if goals is not None:
            goal_embeddings = goal_embeddings + time_embeddings

        if goals is None:
            # this makes the sequence look like (R_1, s_1, a_1, R_2, s_2, a_2, ...)
            # which works nice in an autoregressive sense since states predict actions
            stacked_inputs = torch.stack(
                (returns_embeddings, state_embeddings, action_embeddings), dim=1
            ).permute(0, 2, 1, 3).reshape(batch_size, 3*seq_length, self.hidden_size)

            # to make the attention mask fit the stacked inputs, have to stack it as well
            stacked_attention_mask = torch.stack(
                (attention_mask, attention_mask, attention_mask), dim=1
            ).permute(0, 2, 1).reshape(batch_size, 3*seq_length)
        else:
            stacked_inputs = torch.stack(
                (goal_embeddings, returns_embeddings, state_embeddings, action_embeddings), dim=1
            ).permute(0, 2, 1, 3).reshape(batch_size, 4*seq_length, self.hidden_size)
            # to make the attention mask fit the stacked inputs, have to stack it as well
            stacked_attention_mask = torch.stack(
                (attention_mask, attention_mask, attention_mask, attention_mask), dim=1
            ).permute(0, 2, 1).reshape(batch_size, 4*seq_length)
        stacked_inputs = self.embed_ln(stacked_inputs)

        # we feed in the input embeddings (not word indices as in NLP) to the model
        transformer_outputs = self.transformer(
            inputs_embeds=stacked_inputs,
            attention_mask=stacked_attention_mask,
        )
        x = transformer_outputs['last_hidden_state']

        if goals is None:
            # reshape x so that the second dimension corresponds to the original
            # returns (0), states (1), or actions (2); i.e. x[:,1,t] is the token for s_t
            x = x.reshape(batch_size, seq_length, 3, self.hidden_size).permute(0, 2, 1, 3)

            # get predictions
            return_preds = self.predict_return(x[:,2])  # predict next return given state and action
            state_preds = self.predict_state(x[:,2])    # predict next state given state and action
            action_preds = self.predict_action(x[:,1])  # predict next action given state
        else:
            # reshape x so that the second dimension corresponds to the original
            # returns (0), states (1), or actions (2); i.e. x[:,1,t] is the token for s_t
            x = x.reshape(batch_size, seq_length, 4, self.hidden_size).permute(0, 2, 1, 3)

            # get predictions
            return_preds = self.predict_return(x[:,3])  # predict next return given state and action
            state_preds = self.predict_state(x[:,3])    # predict next state given state and action
            action_preds = self.predict_action(x[:,2])  # predict next action given state
        return state_preds, action_preds, return_preds

    def get_action(self, states, actions, rewards, returns_to_go, timesteps, goals=None, **kwargs):
        # we don't care about the past rewards in this model
        states = states.reshape(1, -1, self.state_dim)
        actions = actions.reshape(1, -1, self.act_dim)
        returns_to_go = returns_to_go.reshape(1, -1, 1)
        timesteps = timesteps.reshape(1, -1)
        if goals is not None:
            goals = goals.reshape(1, -1, 2)

        if self.max_length is not None:
            states = states[:,-self.max_length:]
            actions = actions[:,-self.max_length:]
            returns_to_go = returns_to_go[:,-self.max_length:]
            timesteps = timesteps[:,-self.max_length:]

            # pad all tokens to sequence length
            attention_mask = torch.cat([torch.zeros(self.max_length-states.shape[1]), torch.ones(states.shape[1])])
            attention_mask = attention_mask.to(dtype=torch.long, device=states.device).reshape(1, -1)
            states = torch.cat(
                [torch.zeros((states.shape[0], self.max_length-states.shape[1], self.state_dim), device=states.device), states],
                dim=1).to(dtype=torch.float32)
            actions = torch.cat(
                [torch.zeros((actions.shape[0], self.max_length - actions.shape[1], self.act_dim),
                             device=actions.device), actions],
                dim=1).to(dtype=torch.float32)
            returns_to_go = torch.cat(
                [torch.zeros((returns_to_go.shape[0], self.max_length-returns_to_go.shape[1], 1), device=returns_to_go.device), returns_to_go],
                dim=1).to(dtype=torch.float32)
            timesteps = torch.cat(
                [torch.zeros((timesteps.shape[0], self.max_length-timesteps.shape[1]), device=timesteps.device), timesteps],
                dim=1
            ).to(dtype=torch.long)

            if goals is not None:
                 goals = goals[:,-self.max_length:]
                 goals = torch.cat(
                            [torch.zeros((goals.shape[0], self.max_length-goals.shape[1], 2), device=goals.device), goals],
                            dim=1).to(dtype=torch.float32)
        else:
            attention_mask = None

        if goals is None:
            _, action_preds, return_preds = self.forward(
                states, actions, None, returns_to_go, timesteps, attention_mask=attention_mask, **kwargs)
        else:
            _, action_preds, return_preds = self.forward(
                states, actions, None, returns_to_go, timesteps, attention_mask=attention_mask, goals=goals, **kwargs)

        return action_preds[0,-1]
    





class DecisionTransformerHistory(TrajectoryModel):

    """
    This model uses GPT to model (Return_1, state_1, action_1, Return_2, state_2, ...)
    """

    def __init__(
            self,
            state_dim,
            act_dim,
            hidden_size,
            max_length=None,
            max_ep_len=4096,
            action_tanh=True,
            **kwargs
    ):
        super().__init__(state_dim, act_dim, max_length=max_length)

        self.hidden_size = hidden_size
        config = transformers.GPT2Config(
            vocab_size=1,  # doesn't matter -- we don't use the vocab
            n_embd=hidden_size,
            **kwargs
        )

        # note: the only difference between this GPT2Model and the default Huggingface version
        # is that the positional embeddings are removed (since we'll add those ourselves)
        self.transformer = GPT2Model(config)

        #self.embed_timestep = nn.Embedding(max_ep_len, hidden_size)
        self.embed_timestep = torch.nn.Linear(1, hidden_size)
        self.embed_return = torch.nn.Linear(1, hidden_size)
        self.embed_state = torch.nn.Linear(self.state_dim, hidden_size)
        self.embed_history = torch.nn.Linear(self.state_dim, hidden_size)
        self.embed_goal = torch.nn.Linear(2, hidden_size)

        self.embed_ln = nn.LayerNorm(hidden_size)

        # note: we don't predict states or returns for the paper
        self.predict_action = nn.Sequential(
            *([nn.Linear(hidden_size, self.act_dim)] + ([nn.Tanh()] if action_tanh else []))
        )

    def configure_optimizers(self, config):
        return torch.optim.AdamW(
                    self.parameters(),
                    lr=config.learning_rate,
                    weight_decay=1e-4,
                )

    #def forward(self, states, actions, rewards, returns_to_go, timesteps, attention_mask=None, goals=None):
    def forward(self, states, actions, rewards, rtgs, timesteps, history=None, goals=None, targets=None, attention_mask=None, attention_mask_history=None, hist_len=None):
        batch_size, hist_length = states.shape[0], history.shape[1]
        if len(timesteps.shape) == 2:
            timesteps = timesteps[:,:,None]

        # embed each modality with a different head
        state_embeddings = self.embed_state(states)
        returns_embeddings = self.embed_return(rtgs)
        history_embeddings = self.embed_history(history)
        time_embeddings = self.embed_timestep(timesteps)
        if goals is not None:
            goal_embeddings = self.embed_goal(goals)
        attention_mask2 = torch.ones((batch_size, 4), dtype=torch.long).to(device=states.device)

        stacked_inputs = torch.cat((history_embeddings, returns_embeddings, goal_embeddings, time_embeddings, state_embeddings), dim=1)
        stacked_attention_mask = torch.cat((attention_mask_history, attention_mask2), dim=1)
        stacked_inputs = self.embed_ln(stacked_inputs)

        # we feed in the input embeddings (not word indices as in NLP) to the model
        transformer_outputs = self.transformer(
            inputs_embeds=stacked_inputs,
            attention_mask=stacked_attention_mask,
        )
        x = transformer_outputs['last_hidden_state']
        action_preds = self.predict_action(x[:,-1])
        action_preds = action_preds[:,None,:]
        return None, action_preds, None

    






class DecisionTransformerDiscrete(TrajectoryModel):

    """
    This model uses GPT to model (Return_1, state_1, action_1, Return_2, state_2, ...)
    """

    def __init__(
            self,
            state_dim,
            act_dim,
            hidden_size,
            vocab_size,
            max_length=None,
            max_ep_len=4096,
            action_tanh=True,
            **kwargs
    ):
        super().__init__(state_dim, act_dim, max_length=max_length)

        self.hidden_size = hidden_size
        config = transformers.GPT2Config(
            #vocab_size=1,  # doesn't matter -- we don't use the vocab
            n_embd=hidden_size,
            **kwargs
        )

        # note: the only difference between this GPT2Model and the default Huggingface version
        # is that the positional embeddings are removed (since we'll add those ourselves)
        self.transformer = GPT2Model(config)

        self.embed_timestep = nn.Embedding(max_ep_len, hidden_size)
        self.embed_return = torch.nn.Linear(1, hidden_size)
        self.embed_state = torch.nn.Linear(self.state_dim, hidden_size)
        #self.embed_action = torch.nn.Linear(self.act_dim, hidden_size)
        self.embed_action = nn.Sequential(nn.Embedding(vocab_size, hidden_size), nn.Tanh())
        self.embed_goal = torch.nn.Linear(2, hidden_size)

        self.embed_ln = nn.LayerNorm(hidden_size)

        # note: we don't predict states or returns for the paper
        self.predict_state = torch.nn.Linear(hidden_size, self.state_dim)
        self.predict_action = nn.Sequential(
            *([nn.Linear(hidden_size, self.act_dim)] + ([nn.Tanh()] if action_tanh else []))
        )
        self.predict_return = torch.nn.Linear(hidden_size, 1)

        self.head = nn.Linear(hidden_size, vocab_size, bias=False)

    def forward(self, states, actions, rewards, returns_to_go, timesteps, attention_mask=None, goals=None):
        batch_size, seq_length = states.shape[0], states.shape[1]

        if attention_mask is None:
            # attention mask for GPT: 1 if can be attended to, 0 if not
            attention_mask = torch.ones((batch_size, seq_length), dtype=torch.long)

        # embed each modality with a different head
        state_embeddings = self.embed_state(states)
        action_embeddings = self.embed_action(actions)[:,:,0,:]
        returns_embeddings = self.embed_return(returns_to_go)
        time_embeddings = self.embed_timestep(timesteps)
        if goals is not None:
            goal_embeddings = self.embed_goal(goals)

        # time embeddings are treated similar to positional embeddings
        state_embeddings = state_embeddings + time_embeddings
        action_embeddings = action_embeddings + time_embeddings
        returns_embeddings = returns_embeddings + time_embeddings
        if goals is not None:
            goal_embeddings = goal_embeddings + time_embeddings

        if goals is None:
            # this makes the sequence look like (R_1, s_1, a_1, R_2, s_2, a_2, ...)
            # which works nice in an autoregressive sense since states predict actions
            stacked_inputs = torch.stack(
                (returns_embeddings, state_embeddings, action_embeddings), dim=1
            ).permute(0, 2, 1, 3).reshape(batch_size, 3*seq_length, self.hidden_size)

            # to make the attention mask fit the stacked inputs, have to stack it as well
            stacked_attention_mask = torch.stack(
                (attention_mask, attention_mask, attention_mask), dim=1
            ).permute(0, 2, 1).reshape(batch_size, 3*seq_length)
        else:
            stacked_inputs = torch.stack(
                (goal_embeddings, returns_embeddings, state_embeddings, action_embeddings), dim=1
            ).permute(0, 2, 1, 3).reshape(batch_size, 4*seq_length, self.hidden_size)
            # to make the attention mask fit the stacked inputs, have to stack it as well
            stacked_attention_mask = torch.stack(
                (attention_mask, attention_mask, attention_mask, attention_mask), dim=1
            ).permute(0, 2, 1).reshape(batch_size, 4*seq_length)
        stacked_inputs = self.embed_ln(stacked_inputs)

        # we feed in the input embeddings (not word indices as in NLP) to the model
        transformer_outputs = self.transformer(
            inputs_embeds=stacked_inputs,
            attention_mask=stacked_attention_mask,
        )
        x = transformer_outputs['last_hidden_state']
        logits = self.head(x)
        if goals is not None:
            logits = logits[:, 2::4, :]
        else:
            logits = logits[:, 1::3, :]
        return None, logits, None

    def get_action(self, states, actions, rewards, returns_to_go, timesteps, goals=None, temperature=1.0, **kwargs):
        # we don't care about the past rewards in this model

        states = states.reshape(1, -1, self.state_dim)
        actions = actions.reshape(1, -1, self.act_dim)
        returns_to_go = returns_to_go.reshape(1, -1, 1)
        timesteps = timesteps.reshape(1, -1)
        if goals is not None:
            goals = goals.reshape(1, -1, 2)

        if self.max_length is not None:
            states = states[:,-self.max_length:]
            actions = actions[:,-self.max_length:]
            returns_to_go = returns_to_go[:,-self.max_length:]
            timesteps = timesteps[:,-self.max_length:]

            # pad all tokens to sequence length
            attention_mask = torch.cat([torch.zeros(self.max_length-states.shape[1]), torch.ones(states.shape[1])])
            attention_mask = attention_mask.to(dtype=torch.long, device=states.device).reshape(1, -1)
            states = torch.cat(
                [torch.zeros((states.shape[0], self.max_length-states.shape[1], self.state_dim), device=states.device), states],
                dim=1).to(dtype=torch.float32)
            actions = torch.cat(
                [torch.zeros((actions.shape[0], self.max_length - actions.shape[1], self.act_dim),
                             device=actions.device), actions],
                dim=1).to(dtype=torch.long)
            returns_to_go = torch.cat(
                [torch.zeros((returns_to_go.shape[0], self.max_length-returns_to_go.shape[1], 1), device=returns_to_go.device), returns_to_go],
                dim=1).to(dtype=torch.float32)
            timesteps = torch.cat(
                [torch.zeros((timesteps.shape[0], self.max_length-timesteps.shape[1]), device=timesteps.device), timesteps],
                dim=1
            ).to(dtype=torch.long)

            if goals is not None:
                 goals = goals[:,-self.max_length:]
                 goals = torch.cat(
                            [torch.zeros((goals.shape[0], self.max_length-goals.shape[1], 2), device=goals.device), goals],
                            dim=1).to(dtype=torch.float32)
        else:
            attention_mask = None

        _, logits, return_preds = self.forward(
            states, actions, None, returns_to_go, timesteps, attention_mask=attention_mask, goals=goals, **kwargs)
        logits = logits[:, -1, :] / temperature
        probs = F.softmax(logits, dim=-1)
        ix = torch.multinomial(probs, num_samples=1)

        return ix





class StateEncoderDT(TrajectoryModel):

    """
    This model uses GPT to model (Return_1, state_1, action_1, Return_2, state_2, ...)
    """

    def __init__(
            self,
            state_dim,
            act_dim,
            hidden_size,
            max_length=None,
            train_encoder=True,
            use_current_state=False,
            **kwargs
    ):
        super().__init__(state_dim, act_dim, max_length=max_length)

        self.hidden_size = hidden_size
        if train_encoder:
            p_drop = 0.1
        else:
            p_drop = 0.0
        config = transformers.GPT2Config(
            vocab_size=1,  # doesn't matter -- we don't use the vocab
            n_embd=hidden_size,
            resid_pdrop=p_drop,
            embd_pdrop=p_drop,
            attn_pdrop=p_drop,
            **kwargs
        )
        self.hidden_size = hidden_size
        # note: the only difference between this GPT2Model and the default Huggingface version
        # is that the positional embeddings are removed (since we'll add those ourselves)
        self.transformer = GPT2Model(config)
        self.embed_state = torch.nn.Linear(self.state_dim, hidden_size)
        self.embed_ln = nn.LayerNorm(hidden_size)
        if use_current_state:
            self.embed_current_state = torch.nn.Linear(self.state_dim, hidden_size)
        self.use_current_state = use_current_state

    
    def get_output_dim(self):
        return self.hidden_size
    

    def configure_optimizers(self, config):
        return [{"params": self.parameters(), "weight_decay": config.weight_decay}]


    def forward(self, states, attention_mask=None, hist_len=None, current_state=None):
        batch_size, seq_length = states.shape[0], states.shape[1]

        if attention_mask is None:
            # attention mask for GPT: 1 if can be attended to, 0 if not
            attention_mask = torch.ones((batch_size, seq_length), dtype=torch.long).to(device=states.device)

        # embed each modality with a different head
        state_embeddings = self.embed_state(states)
        if self.use_current_state:
            current_state_embeddings = self.embed_current_state(current_state)
            state_embeddings = torch.cat([state_embeddings, current_state_embeddings[:,None]], axis=1)
            attention_mask = torch.cat([attention_mask, torch.ones(attention_mask.shape[0], 1).to(device=attention_mask.device)], axis=1)
        state_embeddings = self.embed_ln(state_embeddings)

        # we feed in the input embeddings (not word indices as in NLP) to the model
        transformer_outputs = self.transformer(
            inputs_embeds=state_embeddings,
            attention_mask=attention_mask,
        )
        x = transformer_outputs['last_hidden_state']
        idx = np.linspace(0, states.shape[0]-1, states.shape[0]).astype(int)
        return x[idx,hist_len-1,:]
        # return x[:,hist_len-1,:]







class GPTPolicy(TrajectoryModel):

    """
    This model uses GPT to model (Return_1, state_1, action_1, Return_2, state_2, ...)
    """

    def __init__(
            self,
            state_dim,
            ac_dim,
            ac_chunk_size,
            action_bins,
            hist_dim,
            hidden_size,
            max_ep_len=1024,
            interleave=True,
            rtg_conditioning=True,
            sampling_temp=1,
            rew_hist_pred=False,
            state_dropout=0,
            state_embed_dropout=0,
            noise_state=False,
            use_embed_state_dropout=False,
            token_mask_probability=0,
            discrete_rtg=-1,
            use_state_feat=False,
            **kwargs
    ):
        super().__init__(state_dim)
        self.act_dim = ac_dim
        self.ac_chunk_size = ac_chunk_size
        self.action_bins = action_bins
        self.hidden_size = hidden_size
        self.interleave = interleave
        self.rtg_conditioning = rtg_conditioning
        self.sampling_temp = sampling_temp
        self.rew_hist_pred = rew_hist_pred
        self.noise_state = noise_state
        self.token_mask_probability = token_mask_probability
        self.num_rtg_bins = discrete_rtg
        self.use_state_feat = use_state_feat
        config = transformers.GPT2Config(
            vocab_size=1,  # doesn't matter -- we don't use the vocab
            n_embd=hidden_size,
            **kwargs
        )
        self.loss_fn = lambda a_hat, a: F.cross_entropy(a_hat.reshape(-1, a_hat.size(-1)), a.reshape(-1))

        # note: the only difference between this GPT2Model and the default Huggingface version
        # is that the positional embeddings are removed (since we'll add those ourselves)
        self.transformer = GPT2Model(config)
        if use_embed_state_dropout:
            self.embed_state = torch.nn.Sequential(
                torch.nn.Dropout(p=state_dropout),
                torch.nn.Linear(self.state_dim, hidden_size),
                torch.nn.Dropout(p=state_embed_dropout)
            )
        else:
            self.embed_state = torch.nn.Linear(self.state_dim, hidden_size)
        if rew_hist_pred:
            self.embed_thinking = nn.Embedding(ac_chunk_size+1, hidden_size)
        else:
            self.embed_thinking = nn.Embedding(ac_chunk_size, hidden_size)
        if use_state_feat:
            self.embed_state_feat = torch.nn.Linear(hist_dim, hidden_size)

        if rtg_conditioning:
            if discrete_rtg > 0:
                self.embed_return = nn.Embedding(discrete_rtg, hidden_size)
            else:
                self.embed_return = torch.nn.Linear(1, hidden_size)
            self.embed_history = torch.nn.Linear(hist_dim, hidden_size)
            self.embed_timestep = nn.Embedding(max_ep_len, hidden_size)
        if rew_hist_pred:
            self.predict_rew_hist = torch.nn.Linear(hidden_size, 5)

        self.embed_ln = nn.LayerNorm(hidden_size)

        # note: we don't predict states or returns for the paper
        # self.predict_action = nn.Sequential(
            # *([nn.Linear(hidden_size, self.act_dim)] + ([nn.Tanh()] if action_tanh else []))
        # )
        self.predict_action = torch.nn.Linear(hidden_size, ac_dim*action_bins)

    def forward(self, data, verbose=False, get_logits=False):
        if not self.rtg_conditioning:
            return self.forward_bc(data, verbose=verbose, get_logits=get_logits)
        states = data['obs']
        history = data['hist_feat']
        rtgs = data['rtg']
        batch_size, seq_length = states.shape[0], history.shape[1]
        if self.token_mask_probability > 0 and not get_logits:
            mask_idx = (np.random.rand(batch_size) > (1 - self.token_mask_probability))
            states[mask_idx] = 0

        if self.noise_state and not get_logits:
            noise_weight = 0.5*torch.rand(batch_size,1).to(device=states.device, dtype=states.dtype)
            states += noise_weight * torch.randn(states.shape).to(device=states.device, dtype=states.dtype)

        if self.interleave:
            attention_mask = torch.ones((batch_size, seq_length), dtype=torch.long).to(device=states.device)
        else:
            if self.use_state_feat:
                attention_mask = torch.ones((batch_size, seq_length+3), dtype=torch.long).to(device=states.device)
            else:
                attention_mask = torch.ones((batch_size, seq_length+2), dtype=torch.long).to(device=states.device)
        timesteps = torch.arange(0, seq_length, dtype=torch.long, device=states.device).unsqueeze(0)
        if self.rew_hist_pred:
            thinking_steps = torch.arange(0, self.ac_chunk_size+1, dtype=torch.long, device=states.device).unsqueeze(0)
        else:
            thinking_steps = torch.arange(0, self.ac_chunk_size, dtype=torch.long, device=states.device).unsqueeze(0)
        thinking_steps = thinking_steps.repeat(batch_size, 1)

        # embed each modality with a different head
        state_embeddings = self.embed_state(states)[:,None]
        history_embeddings = self.embed_history(history)
        if self.num_rtg_bins > 0:
            rtg_embeddings = self.embed_return(rtgs)[:,None]
        else:
            rtg_embeddings = self.embed_return(rtgs[:,None])[:,None]
        time_embeddings = self.embed_timestep(timesteps)
        thinking_embeddings = self.embed_thinking(thinking_steps)

        history_embeddings = history_embeddings + time_embeddings
        if self.use_state_feat:
            state_feat = data['state_feat']
            state_feat_embeddings = self.embed_state_feat(state_feat)[:,None]

        if self.interleave:
            state_embeddings = state_embeddings.repeat(1, seq_length, 1)
            rtg_embeddings = rtg_embeddings.repeat(1, seq_length, 1)
            state_embeddings = state_embeddings + time_embeddings
            rtg_embeddings = rtg_embeddings + time_embeddings

            # this makes the sequence look like (R_1, s_1, a_1, R_2, s_2, a_2, ...)
            # which works nice in an autoregressive sense since states predict actions
            stacked_inputs = torch.stack(
                (rtg_embeddings, history_embeddings, state_embeddings), dim=1
            ).permute(0, 2, 1, 3).reshape(batch_size, 3*seq_length, self.hidden_size)
            stacked_inputs = torch.cat([stacked_inputs, thinking_embeddings], axis=1)

            # to make the attention mask fit the stacked inputs, have to stack it as well
            stacked_attention_mask = torch.stack(
                (attention_mask, attention_mask, attention_mask), dim=1
            ).permute(0, 2, 1).reshape(batch_size, 3*seq_length)
            stacked_attention_mask = torch.cat([stacked_attention_mask, torch.ones_like(thinking_steps)], axis=1)
        else:
            if self.use_state_feat:
                stacked_inputs = torch.cat([state_embeddings, rtg_embeddings, state_feat_embeddings, history_embeddings, thinking_embeddings], axis=1)
            else:
                stacked_inputs = torch.cat([state_embeddings, rtg_embeddings, history_embeddings, thinking_embeddings], axis=1)
            stacked_attention_mask = torch.cat([attention_mask, torch.ones_like(thinking_steps)], axis=1)
        stacked_inputs = self.embed_ln(stacked_inputs)

        # we feed in the input embeddings (not word indices as in NLP) to the model
        transformer_outputs = self.transformer(
            inputs_embeds=stacked_inputs,
            attention_mask=stacked_attention_mask,
        )
        x = transformer_outputs['last_hidden_state']

        # reshape x so that the second dimension corresponds to the original
        # returns (0), states (1), or actions (2); i.e. x[:,1,t] is the token for s_t
        # x = x.reshape(batch_size, seq_length, 2, self.hidden_size).permute(0, 2, 1, 3)

        # get predictions
        action_preds = self.predict_action(x[:,-self.ac_chunk_size:,:])  # predict next action given state
        action_preds = action_preds.reshape(batch_size, self.ac_chunk_size, self.act_dim, self.action_bins)
        if get_logits:
            return action_preds
        if self.rew_hist_pred:
            rew_hist_preds = self.predict_rew_hist(x[:,-self.ac_chunk_size-1,:])
            rew_hist_loss = self.compute_loss_rew_hist(rew_hist_preds, data['rew_hist_bins'])
            classes = torch.argmax(rew_hist_preds, dim=1)
            correct = torch.sum(classes==data['rew_hist_bins']) / classes.shape[0]
        else:
            rew_hist_loss = None
            correct = None
        action_targets = data['actions'].reshape(batch_size, self.ac_chunk_size, self.act_dim)
        loss = self.compute_loss(action_preds, action_targets)
        return loss, rew_hist_loss, correct

    def forward_bc(self, data, verbose=False, get_logits=False):
        states = data['obs']

        batch_size, seq_length = states.shape[0], 1
        attention_mask = torch.ones((batch_size, seq_length), dtype=torch.long).to(device=states.device)
        thinking_steps = torch.arange(0, self.ac_chunk_size, dtype=torch.long, device=states.device).unsqueeze(0)
        thinking_steps = thinking_steps.repeat(batch_size, 1)

        # embed each modality with a different head
        state_embeddings = self.embed_state(states)[:,None]
        thinking_embeddings = self.embed_thinking(thinking_steps)

        stacked_inputs = torch.cat([state_embeddings, thinking_embeddings], axis=1)
        stacked_attention_mask = torch.cat([attention_mask, torch.ones_like(thinking_steps)], axis=1)
        stacked_inputs = self.embed_ln(stacked_inputs)

        # we feed in the input embeddings (not word indices as in NLP) to the model
        transformer_outputs = self.transformer(
            inputs_embeds=stacked_inputs,
            attention_mask=stacked_attention_mask,
        )
        x = transformer_outputs['last_hidden_state']

        # reshape x so that the second dimension corresponds to the original
        # returns (0), states (1), or actions (2); i.e. x[:,1,t] is the token for s_t
        # x = x.reshape(batch_size, seq_length, 2, self.hidden_size).permute(0, 2, 1, 3)

        # get predictions
        action_preds = self.predict_action(x[:,-self.ac_chunk_size:,:])  # predict next action given state
        action_preds = action_preds.reshape(batch_size, self.ac_chunk_size, self.act_dim, self.action_bins)
        if get_logits:
            return action_preds
        action_targets = data['actions'].reshape(batch_size, self.ac_chunk_size, self.act_dim)
        loss = self.compute_loss(action_preds, action_targets)
        return loss, None, None
    
    def compute_loss(self, action_preds, action_targets):
        loss = 0
        for j in range(self.ac_chunk_size):
            for i in range(self.act_dim):
                action_pred = action_preds[:,j,i]
                action_target = action_targets[:,j,i]
                loss = loss + self.loss_fn(action_pred, action_target) / (self.act_dim * self.ac_chunk_size)
        return loss

    def compute_loss_rew_hist(self, rew_hist_preds, rew_hist_targets):
        loss = self.loss_fn(rew_hist_preds, rew_hist_targets)
        return loss

    def get_actions(self, img, state, rtg=None, hist_feat=None, hist_len=None, mask_obs=None, state_feat=None, use_guidance=None,
                    state_feat_dg=None, hist_dg=None, traj_len=None, task=None, timestep=None):
        data = dict(obs=state, hist_feat=hist_feat, rtg=rtg, state_feat=state_feat)
        action_preds = self.forward(data, get_logits=True)  
        probs = torch.softmax(action_preds / self.sampling_temp, dim=3)
        # actions_out = torch.argmax(action_preds, dim=3)
        # return actions_out

        actions_out = torch.zeros(action_preds.shape[0], self.ac_chunk_size, self.act_dim).to(device=action_preds.device, dtype=torch.long)
        for i in range(action_preds.shape[0]):
            for j in range(self.ac_chunk_size):
                for k in range(self.act_dim):
                    actions_out[i,j,k] = torch.multinomial(probs[i,j,k].T, num_samples=1)[0]
        return actions_out