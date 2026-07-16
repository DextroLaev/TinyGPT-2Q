import torch.nn as nn
import torch
import torch.nn.functional as F
from config import *

class Attention(nn.Module):
    def __init__(self,embedding_dim,projection_dim,mask_attention=False):
        super(Attention,self).__init__()

        # typically embedding_dim == projection_dim
        self.embedding_dim = embedding_dim
        self.projection_dim = projection_dim
        self.mask_attention = mask_attention

        # Transformation matrices used to extract 3 different vectors from a single vector
        self.W_q = nn.Linear(self.embedding_dim,self.projection_dim)
        self.W_k = nn.Linear(self.embedding_dim,self.projection_dim)
        self.W_v = nn.Linear(self.embedding_dim,self.projection_dim)
    
    def forward(self,query_embed, key_embed,value_embed,padding_mask=None):
        # perform Qk^T/sqrt(query**0.5)

        
        query  = self.W_q(query_embed)
        key = self.W_k(key_embed)
        value = self.W_v(value_embed)


        score = torch.matmul(query,key.transpose(-2,-1))/ (query.size(-1)**0.5)

        if padding_mask is not None:
            while padding_mask.dim() > score.dim():
                padding_mask = padding_mask.squeeze(1)
            score = score.masked_fill(padding_mask==0,torch.finfo(score.dtype).min)

        soft = F.softmax(score,dim=-1)
        soft = torch.nan_to_num(soft, nan=0.0)    
        out = torch.matmul(soft,value)
        return out
        

class MultiHeadAttention(nn.Module):
    def __init__(self,number_of_heads=8,embed_dim=512,mask_attention=False):
        super().__init__()

        self.project_dim = embed_dim//number_of_heads
        self.number_of_heads = number_of_heads
        
        # Multihead attention is nothing but collection of different attention modules
        self.attention_module = nn.ModuleList([Attention(embed_dim,self.project_dim,mask_attention) for i in range(self.number_of_heads)])

        # To get back the origin embedding_dim 
        self.linear = nn.Linear(self.project_dim*self.number_of_heads,embed_dim)

    def forward(self,query_embed,key_embed,value_embed,padding_mask=None):
        # Compute all attention head values -> concat them -> get the original embedding_dim
        head_output = [attention(query_embed,key_embed,value_embed,padding_mask) for attention in self.attention_module]
        concat = torch.cat(head_output,dim=-1)
        return self.linear(concat)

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