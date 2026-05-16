import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import torch
from aisn.attention import MultiHeadAttention
from aisn.positional_encoding import get_sinusoid_table
from aisn.transformer_block import TransformerBlock
from aisn.encoder import Encoder
from aisn.decoder_block import DecoderBlock
from aisn.decoder import Decoder
from aisn.transformer import Transformer

BATCH_SIZE = 2
SRC_LEN = 5
TGT_LEN = 6
EMB_DIM = 16
NUM_HEADS = 4
FORWARD_DIM = 64
DROPOUT = 0.1
VOCAB_SIZE = 50
MAX_LEN = 16
NUM_LAYERS = 2

def test_multi_head_attention():
    layer = MultiHeadAttention(EMB_DIM, NUM_HEADS)
    q = torch.randn(BATCH_SIZE, SRC_LEN, EMB_DIM)
    k = torch.randn(BATCH_SIZE, SRC_LEN, EMB_DIM)
    v = torch.randn(BATCH_SIZE, SRC_LEN, EMB_DIM)
    mask = torch.ones(BATCH_SIZE, 1, SRC_LEN, SRC_LEN)
    
    out = layer(q, k, v, mask=mask)
    assert out.shape == (BATCH_SIZE, SRC_LEN, EMB_DIM)
    assert torch.isfinite(out).all()

def test_positional_encoding():
    table1 = get_sinusoid_table(10, 6)
    table2 = get_sinusoid_table(10, 6)
    
    assert table1.shape == (10, 6)
    assert torch.allclose(table1, table2)

def test_transformer_block():
    block = TransformerBlock(EMB_DIM, NUM_HEADS, DROPOUT, FORWARD_DIM)
    x = torch.randn(BATCH_SIZE, SRC_LEN, EMB_DIM)
    mask = torch.ones(BATCH_SIZE, 1, SRC_LEN, SRC_LEN)
    
    out = block(x, x, x, mask)
    assert out.shape == (BATCH_SIZE, SRC_LEN, EMB_DIM)
    assert torch.isfinite(out).all()

def test_encoder():
    model = Encoder(VOCAB_SIZE, EMB_DIM, NUM_LAYERS, NUM_HEADS, FORWARD_DIM, DROPOUT, MAX_LEN)
    tokens = torch.randint(0, VOCAB_SIZE, (BATCH_SIZE, SRC_LEN))
    mask = torch.ones(BATCH_SIZE, 1, SRC_LEN, SRC_LEN)
    
    out = model(tokens, mask)
    assert out.shape == (BATCH_SIZE, SRC_LEN, EMB_DIM)
    assert torch.isfinite(out).all()

def test_decoder_block():
    block = DecoderBlock(EMB_DIM, NUM_HEADS, FORWARD_DIM, DROPOUT)
    x = torch.randn(BATCH_SIZE, TGT_LEN, EMB_DIM)
    key = torch.randn(BATCH_SIZE, SRC_LEN, EMB_DIM)
    value = torch.randn(BATCH_SIZE, SRC_LEN, EMB_DIM)
    src_mask = torch.ones(BATCH_SIZE, 1, 1, SRC_LEN)
    tgt_mask = torch.ones(BATCH_SIZE, 1, TGT_LEN, TGT_LEN)

    out = block(x, value, key, src_mask, tgt_mask)
    assert out.shape == (BATCH_SIZE, TGT_LEN, EMB_DIM)
    assert torch.isfinite(out).all()

def test_decoder():
    model = Decoder(VOCAB_SIZE, EMB_DIM, NUM_LAYERS, NUM_HEADS, FORWARD_DIM, DROPOUT, MAX_LEN)
    tokens = torch.randint(0, VOCAB_SIZE, (BATCH_SIZE, TGT_LEN))
    encoder_out = torch.randn(BATCH_SIZE, SRC_LEN, EMB_DIM)
    src_mask = torch.ones(BATCH_SIZE, 1, 1, SRC_LEN)
    tgt_mask = torch.ones(BATCH_SIZE, 1, TGT_LEN, TGT_LEN)
    
    out = model(tokens, encoder_out, src_mask, tgt_mask)
    assert out.shape == (BATCH_SIZE, TGT_LEN, VOCAB_SIZE)
    assert torch.isfinite(out).all()

def test_transformer():
    model = Transformer(
        src_vocab_size=VOCAB_SIZE,
        tgt_vocab_size=VOCAB_SIZE,
        src_pad_idx=0,
        tgt_pad_idx=0,
        emb_dim=EMB_DIM,
        num_layers=NUM_LAYERS,
        num_heads=NUM_HEADS,
        forward_dim=FORWARD_DIM,
        dropout=DROPOUT,
        max_len=MAX_LEN,
    )

    src_in = torch.randint(0, VOCAB_SIZE, (BATCH_SIZE, SRC_LEN))
    tgt_in = torch.randint(0, VOCAB_SIZE, (BATCH_SIZE, TGT_LEN))
    
    out = model(src_in, tgt_in)
    assert out.shape == (BATCH_SIZE, TGT_LEN, VOCAB_SIZE)
    assert torch.isfinite(out).all()

if __name__ == "__main__":
    print("Running tests...")
    test_multi_head_attention()
    print("✓ test_multi_head_attention passed")
    
    test_positional_encoding()
    print("✓ test_positional_encoding passed")
    
    test_transformer_block()
    print("✓ test_transformer_block passed")
    
    test_encoder()
    print("✓ test_encoder passed")
    
    test_decoder_block()
    print("✓ test_decoder_block passed")
    
    test_decoder()
    print("✓ test_decoder passed")
    
    test_transformer()
    print("✓ test_transformer passed")
    
    print("\nAll tests passed successfully! 🚀")
