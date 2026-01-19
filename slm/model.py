import torch
import torch.nn as nn
import numpy as np
import math

from slm.utils import SinCosPosEmbed

class MHA(nn.Module):
    def __init__(self, model_dim:int, n_heads:int):
        super().__init__()
        
        self.n_heads = n_heads
        self.Wq = nn.Linear(model_dim, model_dim)
        self.Wk = nn.Linear(model_dim, model_dim)
        self.Wv = nn.Linear(model_dim, model_dim)
        self.out = nn.Linear(model_dim, model_dim)
    
    def forward(self, 
                x:torch.tensor,
                attention_mask:torch.tensor):
        B, L, D = x.shape
        scale = (D//self.n_heads)**0.5

        q = self.Wq(x).reshape(B, L, self.n_heads, D//self.n_heads).permute(0, 2, 1, 3)
        k = self.Wk(x).reshape(B, L, self.n_heads, D//self.n_heads).permute(0, 2, 1, 3)
        v = self.Wv(x).reshape(B, L, self.n_heads, D//self.n_heads).permute(0, 2, 1, 3)

        att = torch.matmul(q, k.permute(0, 1, 3, 2))/scale

        causal_att_mask = torch.tril(torch.ones(L, L))[None, None, :, :] # (1, 1, L, L)
        pad_att_mask = attention_mask[:, None, None, :] # (B, 1, 1, L)
        att_mask = torch.multiply(causal_att_mask, pad_att_mask) # (B, 1, L, L)
        att = torch.masked_fill(att, ~att_mask.bool(), float('-inf'))
        att = nn.Softmax(dim=-1)(att)

        o = torch.matmul(att, v)
        o = o.permute(0, 2, 1, 3).reshape(B, L, -1)
        o = self.out(o)
        return o


class MLP(nn.Module):
    def __init__(self, model_dim):
        super().__init__()
        self.linear1 = nn.Linear(model_dim, 4*model_dim)
        self.linear2 = nn.Linear(4*model_dim, model_dim)
        self.act = nn.ReLU()
        self.dropout = nn.Dropout(0.1)
    
    def forward(self, x):
        x = self.dropout(self.act(self.linear1(x)))
        x = self.linear2(x)
        return x


class TansformerBlock(nn.Module):
    def __init__(self, model_dim, n_heads):
        super().__init__()
        self.ln1 = nn.LayerNorm(model_dim)
        self.mha = MHA(model_dim, n_heads)
        self.ln2 = nn.LayerNorm(model_dim)
        self.mlp = MLP(model_dim)
        self.dropout = nn.Dropout(0.1)
    
    def forward(self, x, attention_mask):
        x = x + self.dropout(self.mha(self.ln1(x), attention_mask))
        x = x + self.dropout(self.mlp(self.ln2(x)))
        return x


class Decoder(nn.Module):
    def __init__(self, model_dim, vocab_size):
        super().__init__()
        self.linear = nn.Linear(model_dim, vocab_size)
    
    def forward(self, x):
        return self.linear(x)


class SLMEmbedder(nn.Module):
    def __init__(self,
                 model_dim,
                 vocab_size,
                 max_seq_len,
                 pos_embed_type=None):
        super().__init__()
        self.token_embed = nn.Embedding(vocab_size, model_dim)
        
        self.pos_embed_type = pos_embed_type
        if pos_embed_type == 'sincos':
            self.pos_embed = SinCosPosEmbed(max_seq_len, model_dim)
        elif pos_embed_type == 'nn':
            self.pos_embed = nn.Embedding(max_seq_len, model_dim)
    
    def forward(self, x):
        B, L = x.shape
        x = self.token_embed(x)
        if self.pos_embed_type is not None:
            x += self.pos_embed(torch.arange(0, L, 1))
        return x


class SLM(nn.Module):
    def __init__(self,
                 model_dim, 
                 n_heads, 
                 n_layers, 
                 vocab_size, 
                 max_seq_len,
                 pos_embed_type=None):
        super().__init__()

        self.embedder = SLMEmbedder(model_dim, vocab_size, max_seq_len, pos_embed_type)
        self.encoder = nn.ModuleList([TansformerBlock(model_dim, n_heads) for n in range(n_layers)])
        self.decoder = Decoder(model_dim, vocab_size)
    
    def forward(self, batch):
        x = batch['input_ids']
        attention_mask = batch['attention_mask']
        x = self.embedder(x)
        for layer in self.encoder:
            x = layer(x, attention_mask)
        o = self.decoder(x)
        return o



        
