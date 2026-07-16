import torch.nn as nn
import math
import torch
from config import device,CONTEXT_WINDOW, DROPOUT

class InputEmbedding(nn.Module):
    def __init__(self,embedding_dim,vocab_size,max_len=CONTEXT_WINDOW):
        super().__init__()
        self.embedding_dim = embedding_dim
        self.vocab_size = vocab_size
        self.embedding = nn.Embedding(num_embeddings=self.vocab_size,embedding_dim=self.embedding_dim)
        self.pos_embedding = nn.Embedding(num_embeddings=max_len,embedding_dim=self.embedding_dim)
        self.dropout = nn.Dropout(DROPOUT)
    
    def forward(self,x):
        B,seq_len = x.shape
        positions = torch.arange(seq_len,device=x.device).unsqueeze(0)
        return self.dropout(self.embedding(x)+self.pos_embedding(positions))