from pathlib import Path
import sys

import torch.nn as nn

try:
    from .attention import MultiHeadAttention
except ImportError:                                         #allow running this file directly
    sys.path.append(str(Path(__file__).resolve().parents[1]))
    from aisn.attention import MultiHeadAttention


class TransformerBlock(nn.Module):
    def __init__(self, emb_dim, num_heads, dropout, forward_dim):
        super().__init__()
        self.attention = MultiHeadAttention(emb_dim, num_heads)
        self.dropout1 = nn.Dropout(dropout)             #just prevents the model from overfitting, randomly sets some of eleements to 0 during training, and does nothing during inference
                                                        #prevents the model from relying too much on specific neurons

        self.norm1 = nn.LayerNorm(emb_dim, eps=1e-6)    #normalization is needed so there is no exploding or vanishing gradients
                                                        #it normalizes the input to have mean 0 and variance 1

        self.ffn = nn.Sequential(                       #forwar dimension is usually 4x larger than embedding dimension, it is there so it can learn more complex patterns
                                                        #it is shrunk back to emb_dim in the next layer
            nn.Linear(emb_dim, forward_dim),            #transformation to increase the dimension from emb_dim to forward_dim
            nn.ReLU(),                                  #non-linearity to introduce non-linearity to the model, it is applied element-wise, it is 0 for negative values and x for positive values
            nn.Linear(forward_dim, emb_dim)             #transofrmation to shrink the dimension back to emb_dim
        )
        self.dropout2 = nn.Dropout(dropout)
        self.norm2 = nn.LayerNorm(emb_dim, eps=1e-6)

    def forward(self, query, key, value, mask):
        attention_out = self.attention(query, key, value, mask)     #this automatically calls the forward method of the MultiHeadAttention
        out1 = self.norm1(self.dropout1(attention_out + query))     #adding the input to the output of the MH attention and then applying dropout and normalization

        ffn_out = self.ffn(out1)                                    #this applies the linear, relu and linear transformations of the feed forward network
        out2 = self.norm2(self.dropout2(ffn_out + out1))            #adding the input to the output of the feed forward network and then applying dropout and normalization
        return out2


if __name__ == "__main__":                      #quick test to check the dimensions and that there are no NaN or inf values in the output
    import torch

    torch.manual_seed(0)
    batch_size = 2
    seq_len = 4
    emb_dim = 8
    num_heads = 2
    forward_dim = 16
    dropout = 0.1

    block = TransformerBlock(emb_dim, num_heads, dropout, forward_dim)
    x = torch.randn(batch_size, seq_len, emb_dim)
    mask = torch.ones(batch_size, seq_len, seq_len)
    out = block(x, x, x, mask)
    assert out.shape == (batch_size, seq_len, emb_dim)
    assert torch.isfinite(out).all()