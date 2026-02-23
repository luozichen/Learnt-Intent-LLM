import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import math

class TurboSampler:
    """
    High-speed data sampler for memmapped training files.
    """
    def __init__(self, data_path, batch_size, seq_len, device):
        self.data = np.memmap(data_path, dtype=np.uint16, mode='r')
        self.batch_size = batch_size
        self.seq_len = seq_len
        self.device = device
        self.n_total = len(self.data)
        self.train_data = self.data[:int(self.n_total * 0.99)]
        self.val_data = self.data[int(self.n_total * 0.99):]

    def get_batch(self, split='train'):
        data = self.train_data if split == 'train' else self.val_data
        ix = torch.randint(len(data) - self.seq_len, (self.batch_size,))
        x = torch.stack([torch.from_numpy((data[i:i+self.seq_len]).astype(np.int64)) for i in ix])
        y = torch.stack([torch.from_numpy((data[i+1:i+1+self.seq_len]).astype(np.int64)) for i in ix])
        return x.to(self.device, non_blocking=True), y.to(self.device, non_blocking=True)

def get_participation_ratio(x):
    """
    Calculates Participation Ratio (PR) of a matrix X [N, D].
    PR = (sum(eig))^2 / sum(eig^2)
    A high PR indicates that the model is using its full dimensional capacity (no collapse).
    """
    if x.shape[0] < x.shape[1]:
        return 0.0 # Not enough samples for a valid rank
        
    # Standardize (Center)
    x = x - x.mean(dim=0, keepdim=True)
    
    # SVD for stability
    try:
        _, s, _ = torch.svd(x)
        eigs = s ** 2
        pr = (eigs.sum() ** 2) / (eigs ** 2).sum()
        return pr.item()
    except:
        return 0.0
