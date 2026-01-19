import torch
import torch.nn as nn
import numpy as np
import random


class SinCosPosEmbed(nn.Module):
    def __init__(self, max_seq_len, model_dim):
        super().__init__()
        self.model_dim = model_dim
        self.max_seq_len = max_seq_len
        f = np.array([1/(10000**(2*i/self.model_dim)) for i in range(self.model_dim//2)])[None, :]
        l = np.arange(self.max_seq_len)[:, None]
        lf = np.matmul(l, f)
        sin_embed = np.sin(lf)
        cos_embed = np.cos(lf)
        self.pos_embed = np.zeros((self.max_seq_len, self.model_dim))
        self.pos_embed[:, 0::2] = sin_embed
        self.pos_embed[:, 1::2] = cos_embed
        self.pos_embed = torch.tensor(self.pos_embed, requires_grad=False)
    
    def forward(self, x):
        L = x.shape[0]
        return self.pos_embed[0:L, :]


def set_random_seed():
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    torch.cuda.manual_seed_all(32)


class LRScheduler:
    def __init__(self):
        pass
    
    @staticmethod
    def get_LinearLR(optimizer, warmup_steps):
        return torch.optim.lr_scheduler.LinearLR(optimizer, total_iters=warmup_steps)
    
    @staticmethod
    def get_CosineLR(optimizer, total_steps):
        return torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, total_steps)
    
    @staticmethod
    def get_LinearWarmupCosineLR(optimizer,
                                 warmup_steps,
                                 total_steps):
        scheduler1 = torch.optim.lr_scheduler.LinearLR(optimizer, total_iters=warmup_steps)
        scheduler2 = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, total_steps)
        scheduler = torch.optim.lr_scheduler.ChainedScheduler([scheduler1, scheduler2], optimizer=optimizer)
        return scheduler

        

