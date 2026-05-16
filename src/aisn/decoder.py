from pathlib import Path
import sys

import torch
import torch.nn as nn

from .decoder_block import DecoderBlock

class Decoder(nn.Module):
    def __init__(
        self,
        vocab_size,
        emb_dim,
        num_layers,
        num_heads,
        forward_dim,
        dropout,
        max_len,
    ):
        super().__init__()                                                  #everything same as encoder
        self.embedding = nn.Embedding(vocab_size, emb_dim)
        self.dropout = nn.Dropout(dropout)
        self.layers = nn.ModuleList([
                DecoderBlock(emb_dim, num_heads, forward_dim, dropout)      #but now blocks are decoder blocks instead of transformer blocks
                for _ in range(num_layers)
            ])
        self.pos_embedding = nn.Embedding(max_len, emb_dim)
        self.fc_out = nn.Linear(emb_dim, vocab_size)                        #and we need a final linear layer to get the output for each token in the vocabulary

    def forward(self, x, encoder_out, src_mask, tgt_mask):
        batch_size = x.size(0)
        seq_len = x.size(1)

        positions = torch.arange(0, seq_len).unsqueeze(0).expand(batch_size, seq_len)     #arange create a 1d tensor of numbers from 0 to seq_len-1
        positions = positions.to(x.device)

        token_embeds = self.embedding(x)
        pos_embedding = self.pos_embedding(positions)
        out = self.dropout(token_embeds + pos_embedding)

        for layer in self.layers:
            out = layer(out, encoder_out, encoder_out, src_mask, tgt_mask)     #the key and value for the decoder block are the output of the encoder

        out = self.fc_out(out)     #final linear layer to get the output for each token in the vocabulary

        return out