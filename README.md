## TinyGPT-2Q

A PyTorch implementation of **GPT-2 Small** built completely from scratch and trained on the **TinyStories** dataset. The project focuses on understanding every component of a decoder-only Transformer, from tokenization to autoregressive text generation.

---

## Features
- GPT-2 Small architecture
- Decoder-only Transformer implemented from scratch
- Multi-Head Self-Attention implemented from scratch
- Feed Forward Network with GELU activation
- Pre-LayerNorm architecture
- Learned token and positional embeddings
- Weight tying between input embedding and output projection
- Causal masking for autoregressive generation
- Byte Pair Encoding (BPE) implementation from scratch
- Support for HuggingFace ByteLevelBPETokenizer for faster training
- Weights & Biases logging

---

## Model Configuration

| Parameter | Value |
|-----------|------:|
| Architecture | GPT-2 Small |
| Decoder Blocks | 12 |
| Attention Heads | 12 |
| Embedding Size | 768 |
| Feed Forward Size | 3072 |
| Vocabulary Size | 12,000 |
| Context Window | 512 |
| Parameters | ~95M |

---

## Dataset

The model is trained on the **TinyStories** dataset.

TinyStories is a dataset of simple English stories designed to evaluate language modeling capabilities while keeping vocabulary and sentence structure relatively simple.

---

## Training Configuration

| Parameter | Value |
|-----------|------:|
| Batch Size | 28 |
| Gradient Accumulation | 8 |
| Learning Rate | 2e-4 |
| Weight Decay | 0.1 |
| Warmup Steps | 2000 |
| Dropout | 0.1 |
| Optimizer | AdamW |
| Loss | Cross Entropy + Label Smoothing |
| MAX_STEPS | 40000 |

---

## Training

To train the model from scratch again. Delete the ```checkpoints/``` folder and then do the following.
```bash
python main.py
```

## Inference
To run the GPT2 model to generate stories do the following.
```bash
python test.py
```

This will load the model and you can type in your prompt

This is what you will see in the terminal
<p align="center">
  <img src="images/Screenshot from 2026-07-16 21-18-53.png" width="900"/>
  <br>
  <em>Figure 1. Sample generation from TinyGPT-2Q.</em>
</p>


## Hardware

The model was trained on:

- **GPU:** 1x NVIDIA RTX 4090 (24 GB VRAM)
- **Framework:** PyTorch

---

## Roadmap

> **Note:** The current implementation uses three independent linear projection layers for Query, Key, and Value. A future update will replace this with a fused QKV projection to match the original GPT-2 architecture and improve efficiency.

The following features are planned for future releases:

- [ ] Replace the current independent Q/K/V projection layers with a fused QKV projection (GPT-2 style)
- [ ] Distributed Data Parallel (DDP) training
- [ ] Custom post-training quantization for GPT-2
- [ ] Temperature sampling
- [ ] Top-k sampling
- [ ] Top-p (Nucleus) sampling
- [ ] Mixture of Experts (MoE) architecture
- [ ] KV Cache for faster autoregressive inference
- [ ] Flash Attention
- [ ] Export to ONNX / TensorRT