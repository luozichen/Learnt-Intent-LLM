# Model 2: Calculated Gating (Qwen-Style)

## Overview
This model introduces the concept of attention gating, but strictly adheres to the "calculated" design paradigm popularized by architectures like Qwen. In this paradigm, the gating vector is not learned completely independently; rather, it is derived as a secondary projection from the Query ($Q$) tensor itself.

## Architecture Details
*   **Scale**: Exactly 27.2M active parameters.
*   **Geometry**: $L=8$, $H=8$, $D=512$, $D_h=64$.
*   **Attention Mechanism**: Gated Multi-Head Attention.
    *   The primary c_attn mathematically remains $3 \times D_{model}$ (producing Q, K, V).
    *   **The Calculated Gate**: A secondary linear projection `gate_proj` maps the head dimension to itself (`head_dim -> head_dim`). This projection operates *upon* the reshaped $Q$ tensor to produce the Intent gate.
    *   **Gating Equation**: $Y = \text{SiLU}(\text{Intent}) \odot \text{Attention}(Q, K, V)$
*   **Feed Forward Network (MLP)**: SwiGLU gating.
    *   Hidden Dimension ($D_{ff}$): Dynamically reduced from 1536 to perfectly account for the added weight cost of the `gate_proj` matrix ($\approx 4096$ parameters per layer), maintaining the strict iso-parameter rule.

## Ablation Significance
This model tests whether simply having an attention gate is sufficient. If this model underperforms the dedicated Learnt Intent model (Model 3), it empirically proves that deriving the gating mechanism from the Query tensor creates a crippling representation bottleneck. The network is forced to compromise the semantic integrity of $Q$ (which must find $K$) to simultaneously construct an effective scalar gate.
