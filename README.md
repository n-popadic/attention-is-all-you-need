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

## Attribution & Rights

- **Original ownership:** The paper "Attention Is All You Need" and its published content (text, figures, and any supplementary material) are the intellectual property of the original authors and their publishers.
- **This repository:** Provides an independent implementation, explanation, and educational commentary inspired by the paper. It does not claim ownership of the original paper or its published content.
- **Reuse and distribution:** If you wish to reproduce or redistribute content from the original paper (beyond short quotations and fair use), obtain permission from the original rights holders or follow the publisher's reuse policies.
- **Removal requests:** If you are a rights holder and would like specific content removed or attributed differently, please open an issue or contact the repository owner.

If you use this code or the materials in this repository in published work, please cite the original paper.
