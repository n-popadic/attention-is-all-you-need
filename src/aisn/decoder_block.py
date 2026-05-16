from pathlib import Path
import sys

import torch.nn as nn

from .attention import MultiHeadAttention
from .transformer_block import TransformerBlock

class DecoderBlock(nn.Module):
    def __init__(self, emb_dim, num_heads, forward_dim, dropout):
        super().__init__()
        self.norm1 = nn.LayerNorm(emb_dim, eps=1e-6)
        self.attention = MultiHeadAttention(emb_dim, num_heads)     #this time it is going to be masked multi-head attention for the decoder
        self.transformer_block = TransformerBlock(emb_dim, num_heads, dropout, forward_dim)     #we can reuse the transformer block for the second attention and feed forward network in the decoder
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, value, key, src_mask, tgt_mask):
        attention_out = self.attention(x, x, x, tgt_mask)               #this time a masked multi-head attention, and the query, key and value are all the same
        query = self.norm1(x + self.dropout(attention_out))             #add the input to the output of the masked multi-head attention and then apply dropout and normalization
        out = self.transformer_block(query, key, value, src_mask)       #the output of the masked multi-head attention is the query for the second attention, and the key and value are from some encoder output, and we also pass the source mask to the transformer block

        return out
