# Attention Is All You Need (learning implementation)

This repository contains an implementation of the complete Transformer architecture from the paper "Attention Is All You Need".

## What is included

- Multi-head attention (self-attention and cross-attention)
- Positional encodings (sinusoidal)
- Transformer block & Decoder block (attention + feed-forward + residual + layer norm)
- Full Encoder and Decoder stacks
- Complete Transformer model
- Consolidated test suite

## Setup (conda)

```
conda env create -f environment.yml
conda activate dl4nlp
```

## Usage and Testing

The core Transformer components are available as a modular package under `src/aisn`. 

You can run the full suite of shape and logic tests for all components using pytest or by running the test file directly:

```bash
python tests/test_all.py
```

## Reference

Vaswani et al., 2017. "Attention Is All You Need". https://arxiv.org/abs/1706.03762

This repo contains no text from the paper. If you use this code, please cite the paper.
