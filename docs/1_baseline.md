# Model 1: ISO-Baseline (Standard Transformer)

## Overview
This model serves as the strict control point for the ablation study. It implements the standard architectural conventions of modern Small Language Models (SLMs) without any experimental modifications (no spatial convolutions, no Learnt Intent gating).

## Architecture Details
*   **Scale**: Exactly 27.2M active parameters.
*   **Geometry**: $L=8$, $H=8$, $D=512$, $D_h=64$.
*   **Embedding**: Standard GPT-2 tokenization ($V=50257$), consuming $\approx 25.7M$ parameters.
*   **Attention Mechanism**: Standard Multi-Head Attention (MHA) with Rotary Position Embeddings (RoPE).
    *   Projections: Q, K, V are derived from a single contiguous linear projection $3 \times D_{model}$.
*   **Feed Forward Network (MLP)**: Standard SwiGLU gating.
    *   Hidden Dimension ($D_{ff}$): 1536 (unadjusted).
    *   Structure: `w2(silu(w_gate(x)) * w1(x))`
*   **Normalization**: Pre-norm architecture using RMSNorm, applied before Attention and before the MLP blocks to stabilize the deep residual branches. Q and K embeddings are also RMS-normalized before the dot-product.

## Ablation Significance
This model establishes the base capability of a 25M SLM trained on the 10BT FineWeb-Edu subset. By holding the parameter count mathematically constant across the rest of the study, any performance gains observed in subsequent models can be strictly attributed to architectural supremum rather than a raw parameter advantage.
