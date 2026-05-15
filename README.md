# Attention Is All You Need (learning implementation)

This repository contains a learning-first implementation of the core encoder stack from the paper "Attention Is All You Need".

## What is included

- Multi-head attention
- Transformer block (attention + feed-forward + residual + layer norm)
- Sinusoidal positional encodings
- Encoder stack

## Setup (conda)

```
conda env create -f environment.yml
conda activate aisn
```

## Usage

At this stage the code is modular and split into files under src/aisn. The top-level main.py re-exports the classes for convenience.

## Reference

Vaswani et al., 2017. "Attention Is All You Need". https://arxiv.org/abs/1706.03762

This repo contains no text from the paper. If you use this code, please cite the paper.
