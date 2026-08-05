import torch.nn as nn
import torch
import torch.nn.functional as F
from config import *        

class MultiHeadAttention(nn.Module):
    def __init__(self,number_of_heads=8,embed_dim=512,mask_attention=False):
        super().__init__()

        self.project_dim = embed_dim//number_of_heads
        self.number_of_heads = number_of_heads
        self.embed_dim = embed_dim
        self.mask_attention = mask_attention

        # The attention matrices
        self.W_q = nn.Linear(self.embed_dim,self.embed_dim)
        self.W_k = nn.Linear(self.embed_dim,self.embed_dim)
        self.W_v = nn.Linear(self.embed_dim,self.embed_dim)

        # get back the origin embeddings
        self.linear = nn.Linear(self.embed_dim,self.embed_dim)        

    def forward(self,query_embed,key_embed,value_embed,padding_mask=None):


        # batch_size, seq_length, embedding_dim
        B,L,_ = query_embed.shape

        # compute Q,K,V altogether
        Q = self.W_q(query_embed)
        K = self.W_k(key_embed)
        V = self.W_v(value_embed)

        # split the Q,K,V to heads dimensions
        Q = Q.view(B,L,self.number_of_heads,self.project_dim)
        K = K.view(B,L,self.number_of_heads,self.project_dim)
        V = V.view(B,L,self.number_of_heads,self.project_dim)

        # transpose them to perform attention calculation
        Q = Q.transpose(1,2)
        K = K.transpose(1,2)
        V = V.transpose(1,2)

        # perform attention mechanism
        score = torch.matmul(Q,K.transpose(-2,-1)) / (self.project_dim ** 0.5)

        if padding_mask is not None:
            score = score.masked_fill(padding_mask==0,torch.finfo(score.dtype).min)

        soft = F.softmax(score,dim=-1)
        soft = torch.nan_to_num(soft, nan=0.0)    
        out = torch.matmul(soft,V)

        # merge the heads
        out = out.transpose(1,2)
        out = out.contiguous().view(B,L,self.embed_dim)
        
        return self.linear(out)

class DecoderModule(nn.Module):
    
    # one Decoder-Module code
    def __init__(self,embed_dim=512,n_heads=8,dropout=0.1):
        super(DecoderModule,self).__init__()
        self.embed_dim = embed_dim
        self.n_heads = n_heads
        self.masked_mha = MultiHeadAttention(number_of_heads=self.n_heads, embed_dim=self.embed_dim,mask_attention=True)

        # Feed forward network
        self.fc1 = nn.Linear(self.embed_dim,4*self.embed_dim)
        self.fc2 = nn.Linear(4*self.embed_dim,self.embed_dim)

        # layer normalization for masked mha
        self.layerNorm1 = nn.LayerNorm(self.embed_dim)

        # layer normalization for feed forward n/w
        self.layerNorm2 = nn.LayerNorm(self.embed_dim)

        # dropout
        self.dropout = nn.Dropout(dropout)
    
    def forward(self,output_embedding,causal_mask):
        # GPT2 does layernorm before
        normed = self.layerNorm1(output_embedding)

        # add/Norm + Masked mha
        masked_embedding = self.masked_mha(normed,normed,normed,causal_mask)
        output_embedding = output_embedding + self.dropout(masked_embedding)

        # LayerNorm 2
        normed2 = self.layerNorm2(output_embedding)

        # feed forward network
        out = self.fc1(normed2)
        out = F.gelu(out)
        out = self.dropout(out)
        out = self.fc2(out)
        output_embedding = output_embedding + self.dropout(out)
        return output_embedding

class Decoder(nn.Module):
    def __init__(self,embed_dim=512,n_heads=8,n_decoder_modules=6,dropout=0.1):
        super(Decoder,self).__init__()
        self.n_decoder_modules = n_decoder_modules
        self.decoder = nn.ModuleList([DecoderModule(embed_dim=embed_dim,n_heads=n_heads,dropout=dropout) for _ in range(n_decoder_modules)])
        self.final_layernorm = nn.LayerNorm(embed_dim)

    def forward(self,output_embedding,causal_mask=None):

        # for the time-being pass all encoder_embeddings together in a list
        for decoder_module in self.decoder:
            output_embedding = decoder_module(output_embedding,causal_mask)
        return self.final_layernorm(output_embedding)

# Decoder only Transformer
class Transformer(nn.Module):
    def __init__(self,decoder,embedding_dim,target_embed,output_vocab_size):
        super().__init__()
        self.decoder = decoder
        self.target_embed = target_embed
        self.fc = nn.Linear(embedding_dim,output_vocab_size)
        self.fc.weight = self.target_embed.embedding.weight
    
    def make_tgt_mask(self,tgt):
        B,seq_len = tgt.shape
        casual_mask = torch.tril(torch.ones(seq_len,seq_len,device=tgt.device)).bool()
        return casual_mask

    def forward(self,x):
        tgt_mask = self.make_tgt_mask(x)
        embedding = self.target_embed(x)
        decoder_out = self.decoder(embedding,tgt_mask)
        logits = self.fc(decoder_out)
        return logits
    
    @torch.no_grad
    def generate(self,idx,max_new_tokens,eos_id=None):
        self.eval()
        context_window = self.target_embed.pos_embedding.num_embeddings
        for _ in range(max_new_tokens):
            idx_cond = idx if idx.size(1) <= context_window else idx[:, -context_window:]
            logits = self.forward(idx_cond)
            next_logits = logits[:, -1, :]
            next_id = torch.argmax(next_logits, dim=-1, keepdim=True)
            idx = torch.cat([idx, next_id], dim=1)
            if eos_id is not None and (next_id == eos_id).all():
                break
        return idx