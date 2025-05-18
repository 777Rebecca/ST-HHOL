import os
import pickle
import torch
import numpy as np
import threading
import multiprocessing as mp
import calendar
import argparse
import math
import random
import scipy.sparse as sp
from scipy.sparse import linalg
import scipy.stats
import os.path as osp
import networkx as nx
import os.path as osp
import argparse
import ct
import re
import json
# from torch_geometric.utils import to_dense_batch,k_hop_subgraph
from scipy.optimize import linprog
import pandas as pd




def calculate_normalized_laplacian(adj_mx):
    adj_mx = sp.coo_matrix(adj_mx)
    d = np.array(adj_mx.sum(1))

    d_inv_sqrt = np.power(d, -0.5).flatten()
    d_inv_sqrt[np.isinf(d_inv_sqrt)] = 0.
    d_mat_inv_sqrt = sp.diags(d_inv_sqrt)
    res = sp.eye(adj_mx.shape[0]) - d_mat_inv_sqrt.dot(adj_mx).dot(d_mat_inv_sqrt).tocoo()
    return res
def update(src, tmp):
    for key in tmp:
        if key!= "gpuid":
            src[key] = tmp[key]

def load_json_file(file_path):
    with open(file_path, "r") as f:
        s = f.read()
        s = re.sub('\s',"", s)
    return json.loads(s)

def init(args):    
    conf_path = osp.join(args.conf)
    info = ct.load_json_file(conf_path)
    update(vars(args), info)
    del info

    


class DataLoader(object):
    def __init__(self, data, idx, seq_len, horizon, input_dim, output_dim, bs, logger, pad_last_sample=False):
        if pad_last_sample:
            num_padding = (bs - (len(idx) % bs)) % bs
            idx_padding = np.repeat(idx[-1:], num_padding, axis=0)
            idx = np.concatenate([idx, idx_padding], axis=0)
        self.data = data
        self.idx = idx
        self.size = len(idx)
        self.bs = bs
        self.num_batch = int(self.size // self.bs)
        self.current_ind = 0
        #logger.info('Sample num: ' + str(self.idx.shape[0]) + ', Batch num: ' + str(self.num_batch))
        
        self.x_offsets = np.arange(-(seq_len - 1), 1, 1)
        self.y_offsets = np.arange(1, (horizon + 1), 1)
        self.seq_len = seq_len
        self.horizon = horizon
        self.input_dim = input_dim
        self.output_dim = output_dim


    def shuffle(self):
        perm = np.random.permutation(self.size)
        idx = self.idx[perm]
        self.idx = idx
        
    def retrain_shuffle(self):
        len_month1 = 30
        perm = np.random.permutation(len_month1)
        
        idx12= self.idx[:len_month1]
        idx1 = idx12[perm]
        perm = np.random.permutation(len_month1)

        idx23 = self.idx[len_month1:len_month1*2]
        idx2  =  idx23[perm]
        perm = np.random.permutation(self.size-len_month1*2)
        
        idx34 = self.idx[len_month1*2:]  # Adjust training days to 120 days
        idx3= idx34[perm]
        idx=np.concatenate([idx1,idx2,idx3])
        
        self.idx = idx


    def write_to_shared_array(self, x, y, idx_ind, start_idx, end_idx):
        for i in range(start_idx, end_idx):
            x[i] = self.data[idx_ind[i] + self.x_offsets, :, :self.input_dim]
            y[i] = self.data[idx_ind[i] + self.y_offsets, :, :self.output_dim]


    def get_iterator(self):
        self.current_ind = 0

        def _wrapper():
            while self.current_ind < self.num_batch:
                start_ind = self.bs * self.current_ind
                end_ind = min(self.size, self.bs * (self.current_ind + 1))
                idx_ind = self.idx[start_ind: end_ind, ...]

                x_shape = (len(idx_ind), self.seq_len, self.data.shape[1], self.input_dim)
                x_shared = mp.RawArray('f', int(np.prod(x_shape)))
                x = np.frombuffer(x_shared, dtype='f').reshape(x_shape)

                y_shape = (len(idx_ind), self.horizon, self.data.shape[1], self.output_dim)
                y_shared = mp.RawArray('f', int(np.prod(y_shape)))
                y = np.frombuffer(y_shared, dtype='f').reshape(y_shape)

                array_size = len(idx_ind)
                num_threads = len(idx_ind) // 2
                chunk_size = array_size // num_threads
                threads = []
                for i in range(num_threads):
                    start_index = i * chunk_size
                    end_index = start_index + chunk_size if i < num_threads - 1 else array_size
                    thread = threading.Thread(target=self.write_to_shared_array, args=(x, y, idx_ind, start_index, end_index))
                    thread.start()
                    threads.append(thread)

                for thread in threads:
                    thread.join()

                yield (x, y)
                self.current_ind += 1

        return _wrapper()


class StandardScaler():
    def __init__(self, mean, std):
        self.mean = torch.tensor(mean, dtype=torch.float32)
        self.std = torch.tensor(std, dtype=torch.float32)


    def transform(self, data):
        # Check data type, if it's a NumPy array, convert to PyTorch tensor
        if isinstance(data, np.ndarray):
            data = torch.from_numpy(data.astype(np.float32))
        
        # Ensure mean and std are on the same device as input data
        device = data.device
        mean = self.mean.to(device)
        std = self.std.to(device)
        # Ensure data type is float32
        return ((data.float() - mean) / std).float()


    def inverse_transform(self, data):
        # Check data type, if it's a NumPy array, convert to PyTorch tensor
        if isinstance(data, np.ndarray):
            data = torch.from_numpy(data.astype(np.float32))
            
        # Ensure mean and std are on the same device as input data
        device = data.device
        mean = self.mean.to(device)
        std = self.std.to(device)
        # Ensure data type is float32
        return ((data.float() * std) + mean).float()



def get_index(month):   # Generate time index
    if (month-1) % 2 == 0:
        day_gap=365
    else:
        day_gap=200
    day_high=365+(month-1)*30
    day_low=day_high-day_gap

    data_len=day_gap
    val_high=day_high
    val_len=int(data_len*0.3)
    val_low=val_high-val_len

    train_high=val_low
    train_low=train_high-(data_len-val_len)

    test_low=val_high
    test_high=test_low + 50
    return np.array([i for i in range(int(train_low),int(train_high))]),np.array([i for i in range(int(val_low),int(val_high))]),np.array([i for i in range(int(test_low),int(test_high))]) 



def load_dataset(args, logger=None):
    # Load crime data
    with open('dataset/CHI/crime_2023_2025.pkl', 'rb') as f:
        crime_data = pickle.load(f)  # [77, 334, 4]
    
    # Load multi-source data
    # 1. 311 service data
    with open('dataset/CHI/311service_2023_2025.pkl', 'rb') as f:
        service_data = pickle.load(f)  # [77, 334, 3]
    
    # 2. Static data
    static_df = pd.read_csv('dataset/CHI/CHI_static_data.csv')
    static_data = static_df.iloc[:, 1:].values  # Remove first column (area index), keep next 4 columns [77, 4]
    
    # 3. Weather data
    weather_df = pd.read_csv('dataset/CHI/processed_weather_data_new.csv')
    weather_data = weather_df.iloc[:, 1:].values  # Remove first column (time index), keep next 3 columns [445, 3]

    # 4. Time feature data
    time_features = np.load('dataset/CHI/time_features.npy')  # [77, 445, 2]
    
    # Extend static data to time dimension
    static_expanded = np.tile(static_data[:, np.newaxis, :], (1, 810, 1))  # [77, 445, 4]
    # Extend weather data to area dimension
    weather_expanded = np.tile(weather_data[np.newaxis, :, :], (77, 1, 1))  # [77, 445, 3]
    
    # Merge multi-source data: 311 service data + static data + weather data
    multi_source_data = np.concatenate([service_data, static_expanded, weather_expanded], axis=2)  # [77, 445, 10]
    # multi_source_data = np.concatenate([static_expanded, weather_expanded], axis=2)  # [77, 445, 10]
    
    # Record data shape
    if logger:
        logger.info('Crime data shape: ' + str(crime_data.shape))
        logger.info('Multi-source data shape: ' + str(multi_source_data.shape))
    
    vars(args)["year_length"] = crime_data.shape[1]  # 445 days
    
    # Get indices
    dataloader = {}
    idx_list = {}
    idx_list['train'], idx_list['val'], idx_list['test'] = get_index(args.month)
    
    # Create data loaders
    # First convert data dimensions from [77, 334, x] to [334, 77, x]
    crime_data = np.transpose(crime_data, (1, 0, 2))  # [445, 77, 4]
    multi_source_data = np.transpose(multi_source_data, (1, 0, 2))  # [445, 77, 10]
    time_features = np.transpose(time_features, (1, 0, 2))  # [445, 77, 2]
    
    if logger:
        logger.info('Converted Crime data shape: ' + str(crime_data.shape))
        logger.info('Converted Multi-source data shape: ' + str(multi_source_data.shape))
        logger.info('Converted Time feature data shape: ' + str(time_features.shape))
    # Calculate normalization parameters
    crime_mean = np.mean(crime_data, axis=(0, 1))
    crime_std = np.std(crime_data, axis=(0, 1))
    multi_mean = np.mean(multi_source_data, axis=(0, 1))
    multi_std = np.std(multi_source_data, axis=(0, 1))
    time_mean = np.mean(time_features, axis=(0, 1))
    time_std = np.std(time_features, axis=(0, 1))
    
    # Ensure standard deviation is not zero to avoid division by zero error
    crime_std = np.where(crime_std == 0, 1, crime_std)
    multi_std = np.where(multi_std == 0, 1, multi_std)
    time_std = np.where(time_std == 0, 1, time_std)
    # Create normalizer
    scaler = {
        'crime': StandardScaler(mean=crime_mean, std=crime_std),
        'multi_source': StandardScaler(mean=multi_mean, std=multi_std),
        'time': StandardScaler(mean=time_mean, std=time_std)
    }
    
   
    # Concatenate data, crime_data first
    combined_data = np.concatenate([crime_data, multi_source_data, time_features], axis=2)  # [445, 77, 4+10+2]
    
    # Create train, validation, and test data loaders
    for cat in ['train', 'val', 'test']:
        # Merge crime data and multi-source data loaders
        dataloader[cat + '_loader'] = DataLoader(
            combined_data, 
            idx_list[cat], 
            args.seq_len, 
            args.horizon, 
            args.input_dim,
            args.output_dim,
            args.bs, 
            logger, 
            pad_last_sample=True
        )
        
        if logger:
            logger.info(f'{cat} data length: {len(idx_list[cat])}')
    
    return dataloader, scaler




#     return idx_list
def dfs(adj_matrix, node, visited, hop_count):
    visited[node] = True
    if hop_count == 0:
        return
    for i in range(len(adj_matrix)):
        if adj_matrix[node][i] != 0 and not visited[i]:
            dfs(adj_matrix, i, visited, hop_count - 1)


def wasserstein_distance(p, q, D):
    A_eq = []
    for i in range(len(p)):
        A = np.zeros_like(D)
        A[i, :] = 1
        A_eq.append(A.reshape(-1))
    for i in range(len(q)):
        A = np.zeros_like(D)
        A[:, i] = 1
        A_eq.append(A.reshape(-1))
    A_eq = np.array(A_eq)
    b_eq = np.concatenate([p, q])
    D = np.array(D)
    D = D.reshape(-1)

    result = linprog(D, A_eq=A_eq[:-1], b_eq=b_eq[:-1])
    myresult = result.fun

    return myresult





