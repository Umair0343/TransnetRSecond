# TransNetR Dynamic Head - Architecture Changes

## Overview

This document describes the modifications made to the original TransNetR model to integrate a HATs-style dynamic head for multi-task partially labeled segmentation.

---

## Original TransNetR Architecture

```
INPUT (3, 512, 512)
    │
    ▼
┌───────────────────────────────────────────────────────┐
│ ENCODER (ResNet50)                                    │
│   layer0: (3)    → (64, 256, 256)                     │
│   layer1: (64)   → (256, 128, 128)                    │
│   layer2: (256)  → (512, 64, 64)                      │
│   layer3: (512)  → (1024, 32, 32)                     │
│   layer4: (1024) → (2048, 16, 16) [defined, unused]   │
└───────────────────────────────────────────────────────┘
    │
    ▼ (skip connections: e1, e2, e3, e4 → all 64 channels)
┌───────────────────────────────────────────────────────┐
│ DECODER                                               │
│   up(e4) + e3 → r1 (Transformer, dim=64)              │
│   up     + e2 → r2 (Transformer, dim=256)             │
│   up     + e1 → r3 (CNN residual block)               │
│   up                                                  │
└───────────────────────────────────────────────────────┘
    │
    ▼
┌───────────────────────────────────────────────────────┐
│ OUTPUT HEAD                                           │
│   Conv2d(64, 1) → Single channel output               │
└───────────────────────────────────────────────────────┘
```

---

## Modified Architecture (Dynamic Head)

```
INPUT (3, 512, 512) + task_id + scale_id
    │
    ▼
┌───────────────────────────────────────────────────────┐
│ ENCODER (ResNet50 - pretrained=False)                 │
│   layer0 + task_tok(64) + scale_tok(64)   [ADD]       │
│   layer1 + task_tok(256) + scale_tok(256) [ADD]       │
│   layer2 + task_tok(512) + scale_tok(512) [ADD]       │
│   layer3 + task_tok(1024)+ scale_tok(1024)[ADD]       │
└───────────────────────────────────────────────────────┘
    │
    ▼
┌───────────────────────────────────────────────────────┐
│ DECODER                                               │
│   r1 + cat([task, scale, x]) [CONCAT]  Transformer    │
│   r2 + cat([task, scale, x]) [CONCAT]  Transformer    │
│   r3 (no tokens)                       CNN            │
└───────────────────────────────────────────────────────┘
    │
    ▼
┌───────────────────────────────────────────────────────┐
│ DYNAMIC HEAD                                          │
│   GAP(x) + task_proj + scale_proj → Controller        │
│   Controller → 162 parameters                         │
│   Dynamic Conv: 8→8→8→2 (task-specific weights)       │
└───────────────────────────────────────────────────────┘
    │
    ▼
OUTPUT (2, 512, 512)  # Background + Foreground
```

---

## Key Changes

### 1. Token Embeddings (NEW)
```python
# Learnable task and scale tokens (total 2240 dimensions)
self.task_emb = nn.Parameter(torch.randn(1, 6, 2240))   # 6 tasks
self.scale_emb = nn.Parameter(torch.randn(1, 4, 2240))  # 4 scales
```

### 2. Token Injection Strategy (NEW)

| Location | Method | Dimensions |
|----------|--------|------------|
| Encoder (CNN) | ADD to feature maps | 64, 256, 512, 1024 |
| Decoder (Transformer) | CONCAT to patch sequence | 64, 256 |
| Controller | Conditioning | 64 |

### 3. Dynamic Head (Replaces Conv2d)
```python
# Original
self.outputs = nn.Conv2d(64, 1)

# New - Dynamic convolution head
self.controller = nn.Conv2d(192, 162)  # Generates weights/biases
self.precls_conv = nn.Conv2d(64, 8)    # Pre-classification
# heads_forward: 8→8→8→2 (dynamic convolution)
```

### 4. ResNet50 Training Strategy
```python
# Original
resnet50(pretrained=True)   # ImageNet pretrained

# New - Train from scratch (HATs style)
resnet50(pretrained=False)  # Random initialization
```

### 5. Normalization
```python
# Original (implied by pretrained)
# ImageNet mean/std normalization

# New - HATs style
image = image / 255.0  # Simple 0-1 scaling only
```

### 6. Output Channels
```python
# Original
Output: (B, 1, H, W)  # Single channel

# New
Output: (B, 2, H, W)  # Background + Foreground (softmax)
```

---

## Token Dimension Breakdown

| Layer | Dimension | Purpose |
|-------|-----------|---------|
| enc_0 | 64 | Layer0 feature conditioning |
| enc_1 | 256 | Layer1 feature conditioning |
| enc_2 | 512 | Layer2 feature conditioning |
| enc_3 | 1024 | Layer3 feature conditioning |
| dec_0 | 64 | r1 transformer attention |
| dec_1 | 256 | r2 transformer attention |
| controller | 64 | Dynamic head generation |
| **Total** | **2240** | Per-task/scale embedding |

---

## File Changes Summary

| File | Change |
|------|--------|
| `model_dynamic.py` | New model with tokens + dynamic head |
| `resnet.py` | `pretrained=False` by default |
| `dataset.py` | HATs-style 0-1 normalization |
| `train_dynamic.py` | ImagePool for homogeneous batches |
| `loss_functions.py` | Dice + CE loss for 2-channel output |
| `generate_csv.py` | CSV generator for data pipeline |
