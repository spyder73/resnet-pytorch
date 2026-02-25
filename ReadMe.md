# ResNet — Implementation Notes

This is my implementation of a ResNet-style CNN in PyTorch, based on the "Deep Residual Learning for Image Recognition" paper (He et al., 2015).
Trained on CIFAR-100. Everything is built with PyTorch.
This ReadMe is an AI-written summary of my notes and code.

---

## Architecture Overview

The core idea behind ResNets is the **residual (skip) connection** — instead of learning a direct mapping $H(x)$, we let the network learn the residual $F(x) = H(x) - x$, and add the input back:

$$\text{out} = F(x) + x$$

This makes it much easier to train very deep networks, since gradients can flow directly through the skip connection without vanishing. It also means that in the worst case, the block can just learn $F(x) = 0$ and become an identity — the network can never do worse by adding more layers.

The model follows the standard ResNet structure:
1. **Initial conv layer** — single 3×3 conv, BN, ReLU
2. **Stacked residual groups** — each group contains `n` BasicBlocks, with the first block of each group (except the first) halving the spatial dimensions and doubling the channels via stride=2
3. **Global Average Pooling** — collapses spatial dimensions to (1,1)
4. **Fully connected layer** — maps to `num_classes`

The total depth follows $6n + 2$ for the CIFAR variants (ResNet32: $n=5$, ResNet56: $n=9$).

---

## BasicBlock

Each BasicBlock contains two 3×3 conv layers, each followed by BatchNorm. ReLU is applied between them but **not** after the last conv — instead the skip connection is added first, then ReLU is applied:

```
x → Conv → BN → ReLU → Conv → BN → (+x) → ReLU
```

The skip connection adds the original input `x` back to the output before the final ReLU. This is the residual.

---

## Shortcut Connections

When the input and output dimensions match (same channels, same spatial size), the shortcut is just an **identity** — we add `x` directly, no parameters needed.

When dimensions change (stride=2 or channel count increases), we have two options:

- **Option A (used here)** — zero-padding shortcut. We subsample `x` spatially (taking every `stride`-th pixel) and pad the extra channels with zeros. No learned parameters, which is what the paper uses for CIFAR.
- **Option B** — projection shortcut. A 1×1 conv with the appropriate stride maps `x` to the right shape. More expressive but adds parameters.

The zero-padding is done via `F.pad(x, (0,0, 0,0, 0, pad))` which appends `pad` zero-filled channels at the back of the channel dimension.

---

## Model Variants

Three variants are defined:

| Model    | Layers         | Channels          | Initial Channels | MaxPool | Classes |
|----------|----------------|-------------------|------------------|---------|---------|
| ResNet32 | [5, 5, 5]      | [16, 32, 64]      | 16               | No      | 100     |
| ResNet56 | [9, 9, 9]      | [16, 32, 64]      | 16               | No      | 100     |
| ResNet34* | [3, 4, 6, 3]  | [64, 128, 256, 512] | 64             | Yes     | 100     |

\*ResNet34-style architecture — originally designed for ImageNet but adapted here for CIFAR-100.

---

## Dataset & Preprocessing

Trained on **CIFAR-100** (50k train / 10k test images, 100 classes, 32×32 pixels). The training set is split 90/10 into train and validation.

**Per-pixel mean subtraction** is used as in the paper — we compute the mean value at each pixel position across the entire training set, and subtract it from every image. This centers the data around zero, which helps SGD converge faster.

Data augmentation on training set:
- Random crop with padding=4
- Random horizontal flip

No augmentation on validation/test — just mean subtraction.

---

## Training Setup

Training follows the paper's setup exactly:

- **Optimizer**: SGD with momentum 0.9, weight decay 1e-4
- **Initial LR**: 0.1
- **LR schedule**: MultiStep decay — divide by 10 at epochs 91 and 137
- **Epochs**: 182 total
- **Batch size**: 128

The milestones roughly correspond to 32k and 48k iterations out of ~64k total (as in the paper).

The best model (by validation accuracy) is saved and used for final test evaluation.

---

## Notes

- `bias=False` in all conv layers — every conv is followed immediately by BatchNorm, which has its own learnable shift parameter $\beta$, making the bias redundant.
- `inplace=True` in ReLU — modifies the tensor in place to reduce memory usage.
- `nn.AdaptiveAvgPool2d((1,1))` collapses any spatial size to (1,1), making the architecture flexible across input resolutions.
- The final linear layer uses `channels[-1]` as input size, so it automatically adapts to whichever model variant is used.