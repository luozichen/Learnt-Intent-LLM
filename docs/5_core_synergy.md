# Model 5: Core Synergy (Learnt Intent + Fixed Convolutions)

## Overview
This model combines the two primary architectural modifications—Dedicated Learnt Intent (Model 3) and Spatial Convolutions (Model 4)—into a single unified architecture. It tests whether the two mechanisms are strictly orthogonal and additive, or if they synergize to produce performance greater than the sum of their parts.

## Architecture Details
*   **Scale**: Exactly 27.2M active parameters.
*   **Geometry**: $L=8$, $H=8$, $D=512$, $D_h=64$.
*   **Attention Mechanism**: Spatially-Aware Learnt Intent Gated MHA.
    *   **Dedicated Projections**: The linear layer outputs $Q$, $K$, $V$, and an independent $I$ (Intent) tensor ($4 \times D_{model}$).
    *   **Depthwise Convolutions**: *All four tensors* ($Q$, $K$, $V$, and crucially, $I$) are passed through their own dedicated 1D depthwise convolutions across the sequence dimension.
    *   **Kernel Size ($k$)**: Statically fixed at 21.
    *   **Gating Equation**: $Y = \sigma(\text{Conv}(I)) \odot \text{Attention}(\text{Conv}(Q), \text{Conv}(K), \text{Conv}(V))$
*   **Feed Forward Network (MLP)**: Spatially-Gated SwiGLU.
    *   The `w_gate` operates on a locally aggregated spatial window via a depthwise convolution ($k=21$).
    *   Hidden Dimension ($D_{ff}$): Dynamically reduced from 1536 to offset the parameter cost of the extra Intent projection matrix *and* the five sets of convolution weights (Q, K, V, I, and MLP gate).

## Ablation Significance
This variant is expected to show high performance. The hypothesis is that computing the Intent gate ($\sigma(I)$) is significantly more accurate when the vector analyzing a token is allowed to "look around" its local $k=21$ neighborhood before making the binary keep/drop decision. If this model outperforms the sum of Model 3 and Model 4 gains, the synergy hypothesis is confirmed.
