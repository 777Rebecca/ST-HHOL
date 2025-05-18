import os
import time
import torch
import torch.nn as nn
import numpy as np
import torch.nn.functional as F
import torch.optim as optim
from torch import autograd

import numpy as np
import logging
import pdb

import scipy.sparse as sp
import copy
from metrics import masked_mape,masked_rmse,masked_mae
from metrics import compute_all_metrics
import wandb
import sys
sys.path.append('../')



result = {
    1: {"mae": {}, "mape": {}, "rmse": {}},
    "time": {}
}

global train_time 
result= {1:{"mae":{}, "mape":{}, "rmse":{}}, 3:{"mae":{}, "mape":{}, "rmse":{}}, 6:{"mae":{}, "mape":{}, "rmse":{}}, 12:{"mae":{}, "mape":{}, "rmse":{}},'time':{}}
new_result= {3:{"mae":{}, "mape":{}, "rmse":{}}, 6:{"mae":{}, "mape":{}, "rmse":{}}, 12:{"mae":{}, "mape":{}, "rmse":{}},'time':{}}
train_time =0




class BaseEngine():
    def __init__(self, device, model, sampler, loss_fn, lrate, optimizer, \
                 scheduler, clip_grad_value, max_epochs, patience, log_dir, logger, seed,month,learning_method,args):
        super().__init__()
        self._device = device
        self.model = model
        self.model.to(self._device)

        self._dataloader = None
        self._scaler = None

        self._loss_fn = loss_fn
        self._lrate = lrate
        self._optimizer = optimizer
        self._lr_scheduler = scheduler
        self._clip_grad_value = clip_grad_value

        self._max_epochs = max_epochs
        self._patience = patience
        self._iter_cnt = 0
        self._save_path = log_dir
        self._logger = logger
        self._seed = seed
        self._month = month
        self._learning_method=learning_method
        self._logger.info('The number of parameters: {}'.format(self.model.param_num())) 
        #self._result={3:{"mae":{}, "mape":{}, "rmse":{}}, 6:{"mae":{}, "mape":{}, "rmse":{}}, 12:{"mae":{}, "mape":{}, "rmse":{}},'time':{}}
        self._time=0
        self._args=args
        self.mode1=model
        self.del_edges = int(self._args.del_hyperedges * self._args.hyperNum)
            


    def _to_device(self, tensors):
        if isinstance(tensors, list):
            return [tensor.to(self._device) for tensor in tensors]
        else:
            return tensors.to(self._device)


    def _to_numpy(self, tensors):
        if isinstance(tensors, list):
            return [tensor.detach().cpu().numpy() for tensor in tensors]
        else:
            return tensors.detach().cpu().numpy()


    def _to_tensor(self, nparray):
        if isinstance(nparray, list):
            return [torch.tensor(array, dtype=torch.float32) for array in nparray]
        else:
            return torch.tensor(nparray, dtype=torch.float32)


    def _inverse_transform(self, tensors):
        def inv(tensor):
    
            if isinstance(self._scaler, dict):
               
                if tensor.shape[-1] == 4 or tensor.shape[-1] == 1:
                    return self._scaler['crime'].inverse_transform(tensor)
            
                elif tensor.shape[-1] == 10:
                    return self._scaler['multi_source'].inverse_transform(tensor)
                else:
           
                    return self._scaler['crime'].inverse_transform(tensor)
            else:
          
                return self._scaler.inverse_transform(tensor)

        if isinstance(tensors, list):
            return inv(tensors[0])
        else:
            return inv(tensors)

    def updatalr(self,lr):
        self._lrate=lr
    def save_model(self, save_path):
        if not os.path.exists(save_path):
            os.makedirs(save_path)
        
        has_finetune_adj = hasattr(self.model, 'finetune_adj')
        finetune_adj_backup = None
        
        if has_finetune_adj:
            finetune_adj_backup = self.model.finetune_adj
            delattr(self.model, 'finetune_adj')
            
       
        filename = 'final_model_learning_{}_month_{}.pt'.format(self._learning_method,self._month)
        torch.save(self.model.state_dict(), os.path.join(save_path, filename))
        
    
        if has_finetune_adj and finetune_adj_backup is not None:
            self.model.register_parameter('finetune_adj', finetune_adj_backup)


    def load_model(self, save_path):
        filename = 'final_model_learning_{}_month_{}.pt'.format(self._learning_method,self._month)
        self._logger.info('Start test {}, load model from {}'.format(self._month+0.5,os.path.join(save_path, filename)))
        self.model.load_state_dict(torch.load(
            os.path.join(save_path, filename)), strict=False)   

    def update_o(self,op):
        self._optimizer=op
    def load_model2(self, save_path):
        filename = 'final_model_learning_{}_month_{}.pt'.format(self._learning_method,self._month)
        self.model.load_state_dict(torch.load(
            os.path.join(save_path, filename)), strict=False)
    def load_self_model(self, save_path,model=None,op=None):
        filename = 'final_model_learning_{}_month_{}.pt'.format(self._learning_method,self._args.month)
        self._logger.info('Start down_finetune {}, load model from {}'.format(self._month,os.path.join(save_path, filename)))
        para_state_dict=torch.load(os.path.join(save_path, filename))
        res_state_dice={name:key for name,key in para_state_dict.items() if 'transformer' in name}
        model.load_state_dict(res_state_dice,strict=False)
        self.model=model
        self.model.to(self._device)
        self._optimizer=op
        del res_state_dice,para_state_dict
    def load_model4(self,path):
        self._logger.info('Start train, load model from {}'.format(path))
        self.model.load_state_dict(torch.load(path), strict=False)
        self.evaluate2('test')
    def update_dataloader(self,dataloader,scaler):
        self._dataloader=dataloader 
        self._scaler=scaler

    def infoNCEloss(self,q, k):
        T = self._args.t
        # k = k.unsqueeze(3)
        q= q.unsqueeze(3)
        q = q.expand_as(k)
        q = q.permute(0, 3, 4, 2, 1)
        k = k.permute(0, 3, 4, 2, 1)
        q = F.normalize(q, dim=-1)
        k = F.normalize(k, dim=-1)

        pos_sim = torch.sum(torch.mul(q, k), dim=-1)
        neg_sim = torch.matmul(q, k.transpose(-1, -2))
        pos = torch.exp(torch.div(pos_sim, T))
        neg = torch.sum(torch.exp(torch.div(neg_sim, T)), dim=-1)
        denominator = neg + pos
        return torch.mean(-torch.log(torch.div(pos, denominator)))

    def down_prediction_batch(self):
        #self.updata_adj_list()
        self.model.train()
        
        train_loss = []
        train_mae = []
        train_mape = []
        train_rmse = []


        self._dataloader['train_loader'].retrain_shuffle()
        loss_ewc=0
        for X, label in self._dataloader['train_loader'].get_iterator():  # X[16,7,77,14],label[16,1,77,4]
           
            self._optimizer.zero_grad()
            # X (b, t, n, f), label (b, t, n, 1)
            X, label = self._to_device(self._to_tensor([X, label]))
            crime_data = X[:,:,:,:4]
            multis_data = X[:,:,:,4:-2]
            time_data = X[:,:,:,-2:]
  
            crime_data_normalized = self._scaler['crime'].transform(crime_data)
            multis_data_normalized = self._scaler['multi_source'].transform(multis_data)

            pred,rec_loss= self.model(crime_data_normalized, multis_data_normalized,time_data)  # pred[16,4,77,1]
            pred_global = self._inverse_transform([pred.transpose(1,3)])
    
            mask_value = torch.tensor(0)
            if label.min() < 1:   
                mask_value = label.min()
            if self._iter_cnt == 0:
                print('Check mask value', mask_value)
        
            mae = self._loss_fn(pred_global, label, mask_value) 
            rec_loss_all = self._args.rec_loss_weight*rec_loss
            mape = masked_mape(pred_global, label, mask_value)
            rmse = masked_rmse(pred_global, label, mask_value)
            loss = mae + loss_ewc + rec_loss_all

            loss.backward()
            if self._clip_grad_value != 0:   
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), self._clip_grad_value)
            self._optimizer.step()

            train_loss.append(loss.item())
            train_mae.append(mae.cpu().item())
            train_mape.append(mape.cpu().item())
            train_rmse.append(rmse.cpu().item())

            self._iter_cnt += 1
        
        hypergraph2_adj = None
        for name, param in self.model.named_parameters():
            if 'hypergraph2.adj' in name:
                hypergraph2_adj = param
                break
        
        if hypergraph2_adj is not None and hasattr(self, 'del_edges') and self.del_edges > 0:
     
            if hypergraph2_adj.grad is not None:
       
                edge_grad_contribution = torch.mean(torch.abs(hypergraph2_adj.grad), dim=(0, 2))
                

                _, low_grad_indices = torch.topk(edge_grad_contribution, self.del_edges, largest=False)
  
                self.low_grad_hyperedges = low_grad_indices.cpu().numpy()
            
                if self._iter_cnt % 100 == 0:
                    self._logger.info(f"Low gradient hyperedge indices: {self.low_grad_hyperedges}")

        return np.mean(train_mae), np.mean(train_mape), np.mean(train_rmse),np.mean(train_loss),self.low_grad_hyperedges

    def load_savedmodel(self, save_path):
        if self._args.month==int(self._args.month):
            saved_month=(self._args.month-1)//2*2.0+1.0
            # saved_month=self._args.month
        else:
            saved_month = self._month
        filename = 'final_model_learning_{}_month_{}.pt'.format(self._learning_method,saved_month)
        self._logger.info('Start train {}, load model from {}'.format(self._month,os.path.join(save_path, filename)))
        self.model.load_state_dict(torch.load(
            os.path.join(save_path, filename)), strict=False)
    
    def load_savedmodel_train(self, save_path):
    
        saved_month = int(self._month)-1
        filename = 'final_model_learning_{}_month_{}.pt'.format(self._learning_method,saved_month)
        self._logger.info('Start train {}, load model from {}'.format(self._month,os.path.join(save_path, filename)))
        self.model.load_state_dict(torch.load(
            os.path.join(save_path, filename)), strict=False)


    def self_train_batch(self):
        self.model.train()

        train_loss = []
        train_mae = []
        train_mape = []
        train_rmse = []
        #self._dataloader['train_loader'].shuffle()
        loss_ewc=0
        for X, label,_ in self._dataloader['train_loader'].get_iterator():
            
            self._optimizer.zero_grad()
            crime_data = X[:,:,:,:4]
            multis_data = X[:,:,:,4:14]
            time_data = X[:,:,:,-2:]

            crime_data_normalized = self._scaler['crime'].transform(crime_data)
            multis_data_normalized = self._scaler['multi_source'].transform(multis_data)

            pred, rec_loss = self.model(crime_data_normalized, multis_data_normalized,time_data)  # pred[16,4,77,1]
            #print(type(pred),type(label))
            pred = self._inverse_transform([pred.transpose(1,3)])
            
   
            mask_value = torch.tensor(0)
            if label.min() < 1:
                mask_value = label.min()
            if self._iter_cnt == 0:
                print('Check mask value', mask_value)
            mae = self._loss_fn(pred, label, mask_value)
            loss = mae + loss_ewc + self._args.rec_loss_weight*rec_loss
            mape = masked_mape(pred, label, mask_value)
            rmse = masked_rmse(pred, label, mask_value)

            loss.backward()
            if self._clip_grad_value != 0:
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), self._clip_grad_value)
            self._optimizer.step()

            train_loss.append(loss.item())
            train_mae.append(mae.cpu().item())
            train_mape.append(mape.cpu().item())
            train_rmse.append(rmse.cpu().item())

            self._iter_cnt += 1
        return np.mean(train_mae), np.mean(train_mape), np.mean(train_rmse),np.mean(train_loss)
    
        
    def down_prediction(self):
        self._logger.info('month: {}, Start training!'.format(self._month))
        wait = 0   
        min_loss = np.inf
   
        for epoch in range(150):
            t1 = time.time()
            mtrain_mae, mtrain_mape, mtrain_rmse,mtrain_loss,low_grad_hyperedges = self.down_prediction_batch()
            t2 = time.time()
            self._args.train_time =self._args.train_time+t2-t1


            v1 = time.time()
            mvalid_mae, mvalid_mape, mvalid_rmse,mvalid_loss = self.evaluate('val')
            v2 = time.time()

            if self._lr_scheduler is None:
                cur_lr = self._lrate
            else:
                cur_lr = self._lr_scheduler.get_last_lr()[0]
                self._lr_scheduler.step()
            
 
            avg_mvalid_mae = np.mean(mvalid_mae)
            avg_mvalid_mape = np.mean(mvalid_mape)
            avg_mvalid_rmse = np.mean(mvalid_rmse)


            message = 'Epoch: {:03d}, Train Loss: {:.4f}, Train MAE: {:.4f}, Train RMSE: {:.4f}, Train MAPE: {:.4f}, Valid Loss: {:.4f}, Valid MAE: {:.4f}, Valid RMSE: {:.4f}, Valid MAPE: {:.4f}'
            self._logger.info(message.format(epoch + 1, mtrain_loss, mtrain_mae, mtrain_rmse, mtrain_mape, \
                                            mvalid_loss, avg_mvalid_mae, avg_mvalid_rmse, avg_mvalid_mape))
            

            crime_types = ["Theft", "Robbery", "Violent Crime", "Property Crime"]
            for i in range(len(mvalid_mae)):
                crime_message = 'Crime Type: {}, Valid MAE: {:.4f}, Valid RMSE: {:.4f}, Valid MAPE: {:.4f}'
                self._logger.info(crime_message.format(crime_types[i], mvalid_mae[i], mvalid_rmse[i], mvalid_mape[i]))
            
                wandb.log({
                "month": self._month,
                "epoch": epoch + 1,
                "train/loss": mtrain_loss,
                "train/mae": mtrain_mae,
                "train/rmse": mtrain_rmse,
                "train/mape": mtrain_mape,
                "val/loss": mvalid_loss,
                "val/mae_avg": avg_mvalid_mae,
                "val/rmse_avg": avg_mvalid_rmse,
                "val/mape_avg": avg_mvalid_mape
            })

      
            for i in range(len(mvalid_mae)):
                wandb.log({
                    f"val/mae_dim{i}": mvalid_mae[i],
                    f"val/rmse_dim{i}": mvalid_rmse[i],
                    f"val/mape_dim{i}": mvalid_mape[i]
                })

            if mvalid_loss < min_loss:
                self.save_model(self._save_path)
            
                if 'low_grad_hyperedges' in locals() and low_grad_hyperedges is not None:

                    filename = 'low_grad_hyperedges_{}_month_{}.pt'.format(self._learning_method,self._month)
                    hyperedges_save_path = os.path.join(self._save_path, 'hyperedges')

                    if not os.path.exists(hyperedges_save_path):
                        os.makedirs(hyperedges_save_path)

                    hyperedges_path = os.path.join(hyperedges_save_path, filename)
                    
                   
                    if isinstance(low_grad_hyperedges, np.ndarray):
                        low_grad_hyperedges_tensor = torch.from_numpy(low_grad_hyperedges)
                        torch.save(low_grad_hyperedges_tensor, hyperedges_path)
                    else:
                        torch.save(low_grad_hyperedges, hyperedges_path)
                        
                    self._logger.info(f'Low gradient hyperedge information saved to {hyperedges_path}')

                self._logger.info('Val loss decrease from {:.4f} to {:.4f}'.format(min_loss, mvalid_loss))
                min_loss = mvalid_loss
                wait = 0
            else:
                wait += 1
                if wait == self._patience:
                    self._logger.info('Early stop at epoch {}, loss = {:.6f}'.format(epoch + 1, min_loss))
                    break

        self.evaluate('test')

    def online_train(self):  
        self._logger.info('month: {}, Start training!'.format(self._month))
        wait = 0
        min_loss = np.inf
        

            
        for epoch in range(150):
            t1 = time.time()
            
                
            mtrain_mae, mtrain_mape, mtrain_rmse, mtrain_loss = self.train_batch()
            t2 = time.time()
            self._args.train_time = self._args.train_time + t2 - t1

            v1 = time.time()
            mvalid_mae, mvalid_mape, mvalid_rmse, mvalid_loss = self.evaluate('val')
            v2 = time.time()

            if self._lr_scheduler is None:
                cur_lr = self._lrate
            else:
                cur_lr = self._lr_scheduler.get_last_lr()[0]
                self._lr_scheduler.step()

    
            avg_mvalid_mae = np.mean(mvalid_mae)
            avg_mvalid_mape = np.mean(mvalid_mape)
            avg_mvalid_rmse = np.mean(mvalid_rmse)

            message = 'Epoch: {:03d}, Train Loss: {:.4f}, Train MAE: {:.4f}, Train RMSE: {:.4f}, Train MAPE: {:.4f}, Valid Loss: {:.4f}, Valid MAE: {:.4f}, Valid RMSE: {:.4f}, Valid MAPE: {:.4f}'
            self._logger.info(message.format(epoch + 1, mtrain_loss, mtrain_mae, mtrain_rmse, mtrain_mape, \
                                                mvalid_loss, avg_mvalid_mae, avg_mvalid_rmse, avg_mvalid_mape))
            
            # 记录wandb数据 - 平均值
            wandb.log({
                "month": self._month,
                "epoch": epoch + 1,
                "online_train/loss": mtrain_loss,
                "online_train/mae": mtrain_mae,
                "online_train/rmse": mtrain_rmse,
                "online_train/mape": mtrain_mape,
                "online_val/loss": mvalid_loss,
                "online_val/mae_avg": avg_mvalid_mae,
                "online_val/rmse_avg": avg_mvalid_rmse,
                "online_val/mape_avg": avg_mvalid_mape
            })

          
            for i in range(len(mvalid_mae)):
                wandb.log({
                    f"online_val/mae_dim{i}": mvalid_mae[i],
                    f"online_val/rmse_dim{i}": mvalid_rmse[i],
                    f"online_val/mape_dim{i}": mvalid_mape[i]
                })

            if mvalid_loss < min_loss:
        
                
                self.save_model(self._save_path)
                self._logger.info('Val loss decrease from {:.4f} to {:.4f}'.format(min_loss, mvalid_loss))
                min_loss = mvalid_loss
                wait = 0
            else:
                wait += 1
                if wait == self._patience:
                    self._logger.info('Early stop at epoch {}, loss = {:.6f}'.format(epoch + 1, min_loss))
                    break

    
            
        self.evaluate('test')
            

    def updata_lr(self,lr_rate):
        self._lrate=lr_rate
    def self_learning_batch(self):
        self.model.train()

        train_loss = []
        train_mape = []
        train_rmse = []
      
        loss_ewc=0
        for X, label,_ in self._dataloader['train_loader'].get_iterator():
            
            self._optimizer.zero_grad()
            
            crime_data = X[:,:,:,:4]
            multis_data = X[:,:,:,4:14]
            time_data = X[:,:,:,-2:]
          
            crime_data_normalized = self._scaler['crime'].transform(crime_data)
            multis_data_normalized = self._scaler['multi_source'].transform(multis_data)

            pred, rec_loss = self.model(crime_data_normalized, multis_data_normalized,time_data)  # pred[16,4,77,1]
         
            pred = self._inverse_transform([pred.transpose(1,3)])
   
            mask_value = torch.tensor(0)
            if label.min() < 1:
                mask_value = label.min()
            if self._iter_cnt == 0:
                print('Check mask value', mask_value)
            loss = self._loss_fn(pred, label, mask_value)+loss_ewc+self._args.rec_loss_weight*rec_loss
            mape = masked_mape(pred, label, mask_value)
            rmse = masked_rmse(pred, label, mask_value)

            loss.backward()
            if self._clip_grad_value != 0:
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), self._clip_grad_value)
            self._optimizer.step()

            train_loss.append(loss.item())
            train_mape.append(mape.cpu().item())
            train_rmse.append(rmse.cpu().item())

            self._iter_cnt += 1
        return np.mean(train_loss), np.mean(train_mape), np.mean(train_rmse)

    def train_batch(self):
        self.model.train()

        train_loss = []
        train_mae = []
        train_mape = []
        train_rmse = []
        self._dataloader['train_loader'].shuffle()
        loss_ewc=0
        for X, label in self._dataloader['train_loader'].get_iterator():
            X, label = self._to_device(self._to_tensor([X, label]))
            self._optimizer.zero_grad()
            
            crime_data = X[:,:,:,:4]
            multis_data = X[:,:,:,4:-2]
            time_data = X[:,:,:,-2:]

            crime_data_normalized = self._scaler['crime'].transform(crime_data)
            multis_data_normalized = self._scaler['multi_source'].transform(multis_data)
      
            pred, rec_loss= self.model(crime_data_normalized, multis_data_normalized,time_data)  # pred[16,4,77,1]
        
            pred_global = self._inverse_transform([pred.transpose(1,3)])
            
            
   
            mask_value = torch.tensor(0)
            if label.min() < 1: 
                mask_value = label.min()
            if self._iter_cnt == 0:
                print('Check mask value', mask_value)
            #print(loss_ewc,self._loss_fn(pred, label, mask_value))
            mae = self._loss_fn(pred_global, label, mask_value) 
            mape = masked_mape(pred_global, label, mask_value)
            rmse = masked_rmse(pred_global, label, mask_value)
            # loss = mae + loss_ewc + self._args.rec_loss_weight*rec_loss + local_loss + infonce_loss
            loss = mae + loss_ewc + self._args.rec_loss_weight*rec_loss 
        

            loss.backward()
            if self._clip_grad_value != 0:
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), self._clip_grad_value)
            self._optimizer.step()

            train_loss.append(loss.item())
            train_mae.append(mae.cpu().item())
            train_mape.append(mape.cpu().item())
            train_rmse.append(rmse.cpu().item())

            self._iter_cnt += 1
        return np.mean(train_mae), np.mean(train_mape), np.mean(train_rmse), np.mean(train_loss)
    def train(self):
        self._logger.info('month: {}, Start training!'.format(self._month))
        wait = 0
        min_loss = np.inf
        #for epoch in range(self._args.epoch_max):
        for epoch in range(self._args.epoch_max):
            t1 = time.time()
            mtrain_mae, mtrain_mape, mtrain_rmse,mtrain_loss = self.train_batch()
            t2 = time.time()
            self._args.train_time =self._args.train_time+t2-t1


            v1 = time.time()
            mvalid_mae, mvalid_mape, mvalid_rmse,mvalid_loss = self.evaluate('val')
            v2 = time.time()

            if self._lr_scheduler is None:
                cur_lr = self._lrate
            else:
                cur_lr = self._lr_scheduler.get_last_lr()[0]
                self._lr_scheduler.step()

 
            avg_mvalid_mae = np.mean(mvalid_mae)
            avg_mvalid_mape = np.mean(mvalid_mape)
            avg_mvalid_rmse = np.mean(mvalid_rmse)

            message = 'Epoch: {:03d}, Train Loss: {:.4f}, Train MAE: {:.4f}, Train RMSE: {:.4f}, Train MAPE: {:.4f}, Valid Loss: {:.4f}, Valid MAE: {:.4f}, Valid RMSE: {:.4f}, Valid MAPE: {:.4f}'
            self._logger.info(message.format(epoch + 1, mtrain_loss, mtrain_mae, mtrain_rmse, mtrain_mape, \
                                             mvalid_loss, avg_mvalid_mae, avg_mvalid_rmse, avg_mvalid_mape))

      
            wandb.log({
                "month": self._month,
                "epoch": epoch + 1,
                "train/loss": mtrain_loss,
                "train/mae": mtrain_mae,
                "train/rmse": mtrain_rmse,
                "train/mape": mtrain_mape,
                "val/loss": mvalid_loss,
                "val/mae_avg": avg_mvalid_mae,
                "val/rmse_avg": avg_mvalid_rmse,
                "val/mape_avg": avg_mvalid_mape
            })

            for i in range(len(mvalid_mae)):
                wandb.log({
                    f"val/mae_dim{i}": mvalid_mae[i],
                    f"val/rmse_dim{i}": mvalid_rmse[i],
                    f"val/mape_dim{i}": mvalid_mape[i]
                })

            if mvalid_loss < min_loss:
                self.save_model(self._save_path)
                self._logger.info('Val loss decrease from {:.4f} to {:.4f}'.format(min_loss, mvalid_loss))
                min_loss = mvalid_loss
                wait = 0
            else:
                wait += 1
                if wait == self._patience:
                    self._logger.info('Early stop at epoch {}, loss = {:.6f}'.format(epoch + 1, min_loss))
                    break

        self.evaluate('test')
    

    def evaluate(self, mode):
        if mode == 'test':
            self.load_model(self._save_path)
        self.model.eval()

        preds = []
        labels = []
        with torch.no_grad():
            for X, label in self._dataloader[mode + '_loader'].get_iterator():  #val和test使提前分好的
                # X (b, t, n, f), label (b, t, n, 1)
                X, label = self._to_device(self._to_tensor([X, label]))
                crime_data = X[:,:,:,:4]
                multis_data = X[:,:,:,4:-2]
                time_data = X[:,:,:,-2:]
              
                crime_data_normalized = self._scaler['crime'].transform(crime_data)
                multis_data_normalized = self._scaler['multi_source'].transform(multis_data)
                if mode == 'test':
                    pred, rec_loss = self.model(crime_data_normalized, multis_data_normalized,time_data)  # pred[16,4,77,1]
                elif mode == 'val':
                    pred, rec_loss = self.model(crime_data_normalized, multis_data_normalized,time_data)  # pred[16,4,77,1]
                elif mode == 'train':
                    pred, rec_loss = self.model(crime_data_normalized, multis_data_normalized,time_data)  # pred[16,4,77,1]
                
    
            pred_global = self._inverse_transform([pred.transpose(1,3)])
    
            mask_value = torch.tensor(0)
            if label.min() < 1:
                mask_value = label.min()
            if self._iter_cnt == 0:
                print('Check mask value', mask_value)
            
            mae = self._loss_fn(pred_global, label, mask_value) 
            
            mape = masked_mape(pred_global, label, mask_value).item()
            rmse = masked_rmse(pred_global, label, mask_value).item()
            
            loss = mae + self._args.rec_loss_weight*rec_loss 

            preds.append(pred_global.squeeze(-1).cpu())
            labels.append(label.squeeze(-1).cpu())

        preds = torch.cat(preds, dim=0)
        labels = torch.cat(labels, dim=0)

        mask_value = torch.tensor(0)
        if labels.min() < 1:    
            mask_value = labels.min()

        if mode == 'val':
            mae = [0] * self._args.output_dim
            mape = [0] * self._args.output_dim
            rmse = [0] * self._args.output_dim
            valis_loss = 0
            for i in range(self._args.output_dim):
                mae[i] = masked_mae(preds[:,:,:,i], labels[:,:,:,i], mask_value).item() 
                mape[i] = masked_mape(preds[:,:,:,i], labels[:,:,:,i], mask_value).item()
                rmse[i] = masked_rmse(preds[:,:,:,i], labels[:,:,:,i], mask_value).item()
                valis_loss += mae[i] + self._args.rec_loss_weight*rec_loss 
            return mae, mape, rmse, valis_loss

        elif mode == 'test' or mode == 'train':
                pre_time=[1]
                test_mae = []
                test_mape = []
                test_rmse = []
                for i in pre_time:
                    res = compute_all_metrics(preds[:,:i,:,:], labels[:,:i,: ,:], mask_value)  #[32,1,77,4]
                   
                    
                  
                    avg_mae = np.mean(res[0])
                    avg_mape = np.mean(res[1])
                    avg_rmse = np.mean(res[2])
                    
                   
                    log = 'T {:d}, Test MAE: {:.4f}, Test RMSE: {:.4f}, Test MAPE: {:.4f}'
                    self._logger.info(log.format(i, avg_mae, avg_rmse, avg_mape))
                    
                    
                    crime_types = ["Theft", "Robbery", "Violent Crime", "Property Crime"]
                    for dim in range(len(res[0])):
                        dim_log = 'T {:d},  Crime Type: {}, Test MAE: {:.4f}, Test RMSE: {:.4f}, Test MAPE: {:.4f}'
                        self._logger.info(dim_log.format(i, crime_types[dim], res[0][dim], res[2][dim], res[1][dim]))
                    
                    
                    result[i]["mae"][self._month] = res[0]
                    result[i]["mape"][self._month] = res[1]
                    result[i]["rmse"][self._month] = res[2]
                    
                    
                    wandb.log({
                        "month": self._month,
                        "test/horizon": i,
                        "test/mae_avg": avg_mae,
                        "test/rmse_avg": avg_rmse,
                        "test/mape_avg": avg_mape * 100  
                    })
                    
                    
                    for dim in range(len(res[0])):
                        wandb.log({
                            "month": self._month,
                            "test/horizon": i,
                            f"test/mae_dim{dim}": res[0][dim],
                            f"test/rmse_dim{dim}": res[2][dim],
                            f"test/mape_dim{dim}": res[1][dim] * 100  
                        })
                    
                    
                    if i == pre_time[-1]:
                        test_mae = res[0]
                        test_rmse = res[2]
                        test_mape = res[1]
                    
                result['time'][self._month]=self._time
        
                test_loss = np.sum(test_mae) + self._args.rec_loss_weight*rec_loss 
                return test_mae, test_mape, test_rmse, test_loss

    def update_model(self,model):
        self.model = model
        self.model.to(self._device)
    def update_month(self,month):
        self._month=month

    def free_par(self):
        for name, parameter in self.model.named_parameters():
            if 'hypergraph1' in name: 
                parameter.requires_grad = False
    def unfree_par(self):
        for name,parameter in self.model.named_parameters():
            if 'hypergraph1' in name:
                parameter.requires_grad = True  


    def get_results(self,args):
        for i in [1]:
            for j in ['mae', 'rmse', 'mape']:
                info = ""
                if j == 'mape':
                    for month in np.arange(args.begin_month, args.end_month+1,0.5):
                        metric=0
                        if i in result:
                            if j in result[i]:
                                if month in result[i][j]:
                                    
                                    if isinstance(result[i][j][month], list):
                                        
                                        avg_metric = np.mean(result[i][j][month]) * 100
                                        info += "{:.2f}\t".format(avg_metric)
                                        
                                        
                                        crime_types = ["Theft", "Robbery", "Violent Crime", "Property Crime"]
                                        crime_info = f"Month {month} {j} for each crime type (%): "
                                        for crime_idx, crime_val in enumerate(result[i][j][month]):
                                            crime_info += f"{crime_types[crime_idx]}: {crime_val*100:.2f}, "
                                        args.logger.info(crime_info[:-2]) 
                                    else:
                                        
                                        metric = result[i][j][month] * 100
                                        info += "{:.2f}\t".format(metric)
                    args.logger.info("{}\t{}\t".format(i,j) + info)
                else:
                    for month in np.arange(args.begin_month, args.end_month+1,0.5):
                        metric=0
                        if i in result:
                            if j in result[i]:
                                if month in result[i][j]:
                                    
                                    if isinstance(result[i][j][month], list):
                                        
                                        avg_metric = np.mean(result[i][j][month])
                                        info += "{:.2f}\t".format(avg_metric)
                                        
                                        
                                        crime_types = ["Theft", "Robbery", "Violent Crime", "Property Crime"]
                                        crime_info = f"Month {month} {j} for each crime type: "
                                        for crime_idx, crime_val in enumerate(result[i][j][month]):
                                            crime_info += f"{crime_types[crime_idx]}: {crime_val:.2f}, "
                                        args.logger.info(crime_info[:-2])  
                                    else:
                                        
                                        metric = result[i][j][month]
                                        info += "{:.2f}\t".format(metric)
                    args.logger.info("{}\t{}\t".format(i,j) + info)

    def get_results_final(self,args):
        
        if not hasattr(self, 'result'):
            self.result = {}
        
        
        result = self.result
        
        crime_types = ["Theft", "Robbery", "Violent Crime", "Property Crime"]
        
        for i in [1]:
            for j in ['mae', 'rmse', 'mape']:
                info = ""
                if j == 'mape':
                    for month in np.arange(args.begin_month, args.end_month+1,1.0):
                        metric=0
                        if i in result and j in result[i]:
                           
                            month_value = 0
                            month_plus_value = 0
                            
                            if month in result[i][j]:
                                
                                if isinstance(result[i][j][month], list):
                                    month_value = np.mean(result[i][j][month])
                                else:
                                    month_value = result[i][j][month]
                            
                            next_month = month + 1  
                            if next_month in result[i][j]:
                                
                                if isinstance(result[i][j][next_month], list):
                                    month_plus_value = np.mean(result[i][j][next_month])
                                else:
                                    month_plus_value = result[i][j][next_month]
                            
                            metric = month_value * 100 + month_plus_value * 100
                            
                        info+="{:.2f}\t".format(metric/2)
                        
                        
                        if i in result and j in result[i] and month in result[i][j] and isinstance(result[i][j][month], list):
                            crime_info = f"Month {month} {j} for each crime type (%): "
                            for crime_idx, crime_val in enumerate(result[i][j][month]):
                                crime_month_value = crime_val
                                crime_month_plus_value = 0
                                
                                if next_month in result[i][j] and isinstance(result[i][j][next_month], list) and crime_idx < len(result[i][j][next_month]):
                                    crime_month_plus_value = result[i][j][next_month][crime_idx]
                                
                                crime_metric = (crime_month_value * 100 + crime_month_plus_value * 100) / 2
                                crime_info += f"{crime_types[crime_idx]}: {crime_metric:.2f}, "
                            
                            args.logger.info(crime_info[:-2])  
                else:
                    for month in np.arange(args.begin_month, args.end_month+1,1.0):
                        metric=0
                        if i in result and j in result[i]:
                            
                            month_value = 0
                            month_plus_value = 0
                            
                            if month in result[i][j]:
                                
                                if isinstance(result[i][j][month], list):
                                    month_value = np.mean(result[i][j][month])
                                else:
                                    month_value = result[i][j][month]
                            
                            next_month = month + 1  
                            if next_month in result[i][j]:
                                
                                if isinstance(result[i][j][next_month], list):
                                    month_plus_value = np.mean(result[i][j][next_month])
                                else:
                                    month_plus_value = result[i][j][next_month]
                            
                            metric = month_value + month_plus_value
                            
                        info+="{:.2f}\t".format(metric/2)
                        
                        
                        if i in result and j in result[i] and month in result[i][j] and isinstance(result[i][j][month], list):
                            crime_info = f"Month {month} {j} for each crime type: "
                            for crime_idx, crime_val in enumerate(result[i][j][month]):
                                crime_month_value = crime_val
                                crime_month_plus_value = 0
                                
                                if next_month in result[i][j] and isinstance(result[i][j][next_month], list) and crime_idx < len(result[i][j][next_month]):
                                    crime_month_plus_value = result[i][j][next_month][crime_idx]
                                
                                crime_metric = (crime_month_value + crime_month_plus_value) / 2
                                crime_info += f"{crime_types[crime_idx]}: {crime_metric:.2f}, "
                            
                            args.logger.info(crime_info[:-2])  #
                            
                args.logger.info("{}\t{}\t".format(i,j) + info)
    
        info = "total_time\t{}\t".format(self._args.train_time)
        args.logger.info(info)

    def get_results_retrain(self,args):
        crime_types = ["Theft", "Robbery", "Violent Crime", "Property Crime"]
        
        for i in [1]:
            for j in ['mae', 'rmse', 'mape']:
                info = ""
                if j == 'mape':
                    for month in np.arange(args.begin_month, args.end_month+1,1):
                        metric=0
                        if i in result:
                            if j in result[i]:
                                if month in result[i][j]:
                                    
                                    if isinstance(result[i][j][month], list):
                                        
                                        metric = np.mean(result[i][j][month]) * 100
                                    else:
                                        metric = result[i][j][month] * 100
                        info += "{:.2f}\t".format(metric)
                        
                        
                        if i in result and j in result[i] and month in result[i][j] and isinstance(result[i][j][month], list):
                            crime_info = f"Month {month} {j} for each crime type (%): "
                            for crime_idx, crime_val in enumerate(result[i][j][month]):
                                crime_info += f"{crime_types[crime_idx]}: {crime_val*100:.2f}, "
                            args.logger.info(crime_info[:-2])  
                else:
                    for month in np.arange(args.begin_month, args.end_month+1,1):
                        metric=0
                        if i in result:
                            if j in result[i]:
                                if month in result[i][j]:
                                    
                                    if isinstance(result[i][j][month], list):
                                        
                                        metric = np.mean(result[i][j][month])
                                    else:
                                        metric = result[i][j][month]
                        info += "{:.2f}\t".format(metric)
                        
                        
                        if i in result and j in result[i] and month in result[i][j] and isinstance(result[i][j][month], list):
                            crime_info = f"Month {month} {j} for each crime type: "
                            for crime_idx, crime_val in enumerate(result[i][j][month]):
                                crime_info += f"{crime_types[crime_idx]}: {crime_val:.2f}, "
                            args.logger.info(crime_info[:-2])  
                            
                args.logger.info("{}\t{}\t".format(i,j) + info)

    
        info = "total_time\t{}\t".format(self._time)
        args.logger.info(info)    
