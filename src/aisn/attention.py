import math
import torch
import torch.nn as nn


class MultiHeadAttention(nn.Module):                #class for multi-head attention mechanism, inherits from nn.Module, which is thousnd of lines of code that we don't have to write, it provides a lot of functionality
    def __init__(self, emb_dim, num_heads):
        super().__init__()                          #call the constructor of the parent class nn.Module, this is needed to initialize the parameters of the model
        self.emb_dim = emb_dim
        self.num_heads = num_heads
        self.head_dim = emb_dim // num_heads

        self.query_linear = nn.Linear(emb_dim, num_heads * self.head_dim)       #automatically makes A (weights) and bias (b)
        self.key_linear = nn.Linear(emb_dim,  num_heads * self.head_dim)        #moderent implementations of multi-head attention do not use bias
        self.value_linear = nn.Linear(emb_dim, num_heads * self.head_dim)       #it only performs on last dimensions in general, no matter the input tensors dimensions
        self.out_linear = nn.Linear(emb_dim, emb_dim)                           #just be careful that the last tensor dimensions matches with the input dimension of the linear layer
                                                                                #output is same tensorn dimension as input, but the last layer is transformed to nn.Linear output dimension

    def forward(self, query, key, value, mask=None):        #have to call it like this so nn.Model can use its __call__ method to call forward method
        batch_size = query.size(0)
        seq_len = query.size(1)

        Q = self.query_linear(query)        #PyTorch knows first 2 dimensions are batch and seq_len so it only applies the lin transofrmation to emb_dim
        K = self.key_linear(key)
        V = self.value_linear(value)

        Q = Q.view(batch_size, seq_len, self.num_heads, self.head_dim)      #view keeps the same memory but changes the shape
        K = K.view(batch_size, seq_len, self.num_heads, self.head_dim)      #we have to reshape to fit the multi-head attention mechanism
        V = V.view(batch_size, seq_len, self.num_heads, self.head_dim)      #we just split the embding dimension into num_heads and head_dim

        Q = Q.transpose(1, 2)      #transpose to get the shape (batch_size, num_heads, seq_len, head_dim)
        K = K.transpose(1, 2)      #indexing start at 0
        V = V.transpose(1, 2)

        key_out = Q @ K.transpose(-2, -1) / math.sqrt(self.head_dim)    #transpose to get the shape (batch_size, num_heads, head_dim, seq_len) for K
                                                                        #now the shape of key_out is (batch_size, num_heads, seq_len, seq_len)
        if mask is not None:
            key_out = key_out.masked_fill(mask == 0, -1e20)

        attention_weights = torch.softmax(key_out, dim=-1)     #softmax on the last dimension (seq_len)

        out = attention_weights @ V                         #now the dimensions are again (batch_size, num_heads, seq_len, head_dim)
        out = out.transpose(1, 2).contiguous()              #transpose back to (batch_size, seq_len, num_heads, head_dim) and then contiguous to make it a contiguous tensor in memory
        out = out.view(batch_size, seq_len, self.emb_dim)   #reshape back to (batch_size, seq_len, emb_dim)
        out = self.out_linear(out)                          #final linear transformation to get the output of the multi-head attention

        return out


if __name__ == "__main__":              #quick test to check the dimensions and that there are no NaN or inf values in the output
    batch_size = 2
    seq_len = 4
    emb_dim = 8
    num_heads = 2

    layer = MultiHeadAttention(emb_dim, num_heads)
    q = torch.randn(batch_size, seq_len, emb_dim)
    k = torch.randn(batch_size, seq_len, emb_dim)
    v = torch.randn(batch_size, seq_len, emb_dim)
    mask = torch.ones(batch_size, seq_len, seq_len)

    out = layer(q, k, v, mask=mask)
    assert out.shape == (batch_size, seq_len, emb_dim)
    assert torch.isfinite(out).all()