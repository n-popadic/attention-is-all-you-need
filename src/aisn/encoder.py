from pathlib import Path
import sys

import torch
import torch.nn as nn

try:
    from .positional_encoding import get_sinusoid_table
    from .transformer_block import TransformerBlock
except ImportError:  # Allow running this file directly.
    sys.path.append(str(Path(__file__).resolve().parents[1]))
    from aisn.positional_encoding import get_sinusoid_table
    from aisn.transformer_block import TransformerBlock


class Encoder(nn.Module):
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
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, emb_dim)
        self.pos_embedding = nn.Embedding.from_pretrained(get_sinusoid_table(max_len + 1, emb_dim), freeze=True)    #positional embedding is not learnable, it is fixed, so we set freeze to True
                                                                                                                    #both of these above use the smart low-level language of nn.Module class to extremely quickly create the embedding layers
        self.dropout = nn.Dropout(dropout)
        self.layers = nn.ModuleList(                                            #need to use ModuleList to register the layers, so that they can be trained
            [                                                                   #if we defined them as a list of layers, they would not be registered and would not be trained
                TransformerBlock(emb_dim, num_heads, dropout, forward_dim)
                for _ in range(num_layers)
            ]
        )

    def forward(self, x, mask):
        batch_size = x.size(0)
        seq_len = x.size(1)

        positions = torch.arange(0, seq_len).unsqueeze(0).expand(batch_size, seq_len)     #arange create a 1d tensor of numbers from 0 to seq_len-1
                                                                                    #unsqueeze to add an empty batch dimension
                                                                                    #make an illusion of expanding to repeat the positional indices for each batch, so we get a tensor of shape (batch_size, seq_len)
        positions = positions.to(x.device)              #move the positions tensor to the same device as x, so that we can add them together later
        positions = positions + 1                       #we add 1 to the positions because we want to reserve the position 0 for padding

        token_embeds = self.embedding(x)                #get the token embeddings, shape (batch_size, seq_len, emb_dim)
        pos_embeds = self.pos_embedding(positions)      #get the positional embeddings, again shape (batch_size, seq_len, emb_dim)
        out = self.dropout(token_embeds + pos_embeds)   #add the token and positional embeddings together and apply dropout, shape (batch_size, seq_len, emb_dim)

        for layer in self.layers:
            out = layer(query=out, key=out, value=out, mask=mask)

        return out


if __name__ == "__main__":          #quick test to check the dimensions and that there are no NaN or inf values in the output
    torch.manual_seed(0)
    batch_size = 2
    seq_len = 5
    vocab_size = 50
    emb_dim = 16
    num_layers = 2
    num_heads = 4
    forward_dim = 64
    dropout = 0.1
    max_len = 16

    model = Encoder(
        vocab_size,
        emb_dim,
        num_layers,
        num_heads,
        forward_dim,
        dropout,
        max_len,
    )
    tokens = torch.randint(0, vocab_size, (batch_size, seq_len))
    mask = torch.ones(batch_size, seq_len, seq_len)
    out = model(tokens, mask)
    assert out.shape == (batch_size, seq_len, emb_dim)
    assert torch.isfinite(out).all()