# Model 4: Spatial-Base (Standard + Convolutions)

## Overview
This model investigates the secondary hypothesis of the paper: "Convolutional Advantage." It introduces local spatial awareness to the token sequence prior to the global attention mechanism, using fixed large-kernel 1D depthwise convolutions.

## Architecture Details
*   **Scale**: Exactly 27.2M active parameters.
*   **Geometry**: $L=8$, $H=8$, $D=512$, $D_h=64$.
*   **Attention Mechanism**: Spatially-Aware Multi-Head Attention.
    *   No Intent gating is used in this variant (Standard Q, K, V only).
    *   **Depthwise Convolutions**: After the linear projection, $Q$, $K$, and $V$ are individually passed through 1D depthwise convolutions across the sequence dimension.
    *   **Kernel Size ($k$)**: Statically fixed at 21.
    *   Information from up to 21 neighboring tokens is blended into each tensor before RoPE and the dot-product attention are computed.
*   **Feed Forward Network (MLP)**: Spatially-Gated SwiGLU.
    *   The `w_gate` projection is replaced with a depthwise 1D convolution ($k=21$) followed by a linear projection, allowing the SwiGLU gate to evaluate a local spatial window rather than a single isolated token state.
    *   Hidden Dimension ($D_{ff}$): Dynamically reduced from 1536 to perfectly offset the parameter cost of the added convolution weights.

## Ablation Significance
This model isolates the impact of spatial convolutions. By comparing its performance directly to the Baseline (Model 1), the study can quantify the advantage of allowing the attention queries and keys to be "locally aware" before searching globally.
