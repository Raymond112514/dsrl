# Copyright (c) Sudeep Dasari, 2023

# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.


from data4robotics.trainers.base import BaseTrainer
import torch
import time


class BehaviorCloning(BaseTrainer):
    def training_step(self, data, global_step, pretrain_hist=False, verbose=False, val=False):
        # (imgs, obs), actions, mask, future = batch
        start = time.time()
        obs = data['obs']
        actions = data['actions']
        mask = data['mask']

        if 'imgs' in data.keys():
            imgs = data['imgs']
            imgs = {k: v.to(self.device_id) for k, v in imgs.items()}
            data['imgs'] = imgs
        obs, actions, mask = [ar.to(self.device_id) for ar in (obs, actions, mask)]
        ac_flat = actions.reshape((actions.shape[0], -1))
        mask_flat = mask.reshape((mask.shape[0], -1))
        data['actions'] = ac_flat
        data['mask'] = mask_flat
        data['obs'] = obs
        if 'task' in data.keys():
            if data['task'] is not None:
                data['task'] = data['task'].to(self.device_id)
        if 'oracle_task' in data.keys():
            data['oracle_task'] = data['oracle_task'].to(self.device_id)
        if 'timestep' in data.keys():
            data['timestep'] = data['timestep'].to(self.device_id)
        # loss = self.model(imgs, obs, ac_flat, mask_flat, rtg=rtg, hist_feat=hist_feat, hist_len=hist_len)
        device_time = time.time() - start
        model_start = time.time()
        loss_bc, loss_r_pred, correct = self.model(data, verbose=verbose)
        loss_bc = loss_bc.mean()
        # print(loss_bc.item())
        model_stop = time.time()
        if pretrain_hist:
            self.log("pt_bc_loss", global_step, loss_bc.item())
            if loss_r_pred is not None:
                self.log('pt_r_pred_loss', global_step, loss_r_pred.item())
            if correct is not None:
                self.log('pt_rtg_pred_acc', global_step, correct.item())
            if self.is_train:
                self.log("pt_lr", global_step, self.lr)
        else:
            if val:
                self.log("val/bc_loss", global_step, loss_bc.item())
            else:
                self.log("bc_loss", global_step, loss_bc.item())
            if loss_r_pred is not None:
                self.log('r_pred_loss', global_step, loss_r_pred.item())
            if self.is_train:
                self.log("lr", global_step, self.lr)
            if correct is not None:
                self.log('rew_hist_accuracy', global_step, correct.item())
        if pretrain_hist:
            loss_final = loss_r_pred
        else:
            if self.r_pred_loss_weight > 0:
                loss_final = loss_bc + self.r_pred_loss_weight * loss_r_pred
                # loss_final = loss_r_pred
            elif self.r_pred_loss_weight == -1:
                # loss_final = loss_bc + (0.99993)**global_step * loss_r_pred
                weight = 0.5*(torch.cos(torch.pi * torch.tensor(global_step / self.max_iterations)) + 1)
                loss_final = loss_bc + weight * loss_r_pred
            else:
                loss_final = loss_bc
        # print(time.time() - model_stop, model_stop - model_start, device_time)
        return loss_final
    
    def action_loss(self, data, global_step, use_noise_filter=True):
        # (imgs, obs), actions, mask, future = batch
        if 'imgs' in data.keys():
            imgs = data['imgs']
            imgs = {k: v.to(self.device_id) for k, v in imgs.items()}
            data['imgs'] = imgs
        else:
            data['imgs'] = None
        obs = data['obs']
        actions = data['actions']
        mask = data['mask']
        obs, actions, mask = [ar.to(self.device_id) for ar in (obs, actions, mask)]
        ac_flat = actions.reshape((actions.shape[0], -1))
        mask_flat = mask.reshape((mask.shape[0], -1))
        data['actions'] = ac_flat
        data['mask'] = mask_flat
        data['obs'] = obs
        if 'task' in data.keys():
            if data['task'] is not None:
                data['task'] = data['task'].to(self.device_id)
        if 'oracle_task' in data.keys():
            data['oracle_task'] = data['oracle_task'].to(self.device_id)
        if 'timestep' in data.keys():
            data['timestep'] = data['timestep'].to(self.device_id)
        else:
            data['timestep'] = None
        # loss = self.model(imgs, obs, ac_flat, mask_flat, rtg=rtg, hist_feat=hist_feat, hist_len=hist_len)
        if self.rank != -1:
            actions_out = self.model.module.get_actions(data['imgs'], data['obs'], rtg=data['rtg'], hist_feat=data['hist_feat'], hist_len=data['hist_len'],
                                    state_feat=data['state_feat'], traj_len=data['traj_len'], timestep=data['timestep'], task=data['task'], use_noise_filter=use_noise_filter)
        else:
            actions_out = self.model.get_actions(data['imgs'], data['obs'], rtg=data['rtg'], hist_feat=data['hist_feat'], hist_len=data['hist_len'],
                                    state_feat=data['state_feat'], traj_len=data['traj_len'], timestep=data['timestep'], task=data['task'], use_noise_filter=use_noise_filter)
        actions_out = actions_out.reshape((actions_out.shape[0], -1))
        action_loss = torch.linalg.norm(actions_out - data['actions'])**2
        action_loss_individual = torch.linalg.norm(actions_out - data['actions'], dim=1)**2
        action_norm = torch.linalg.norm(data['actions'], dim=1)**2
        action_loss_normalized = torch.divide(action_loss_individual, action_norm)
        return action_loss.item(), actions_out.shape[0], action_loss_normalized.sum().item()


