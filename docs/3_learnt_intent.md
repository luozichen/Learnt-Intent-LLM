# Model 3: Pure Learnt Intent

## Overview
This is the foundational model for the core hypothesis of the paper. It severs the dependency between the Query vector and the Attention Gate, proposing that a language model requires a wholly independent vector space to calculate "Intent" (i.e., *should* this attention head activate, and by how much?).

## Architecture Details
*   **Scale**: Exactly 27.2M active parameters.
*   **Geometry**: $L=8$, $H=8$, $D=512$, $D_h=64$.
*   **Attention Mechanism**: Learnt Intent Gated Multi-Head Attention.
    *   **Dedicated Projection**: The primary projection matrix is expanded from 3 to 4 projections ($4 \times D_{model}$).
    *   The linear layer now outputs $Q$, $K$, $V$, and $I$ (Intent) simultaneously and independently.
    *   **Gating Equation**: $Y = \sigma(I) \odot \text{Attention}(Q, K, V)$
*   **Feed Forward Network (MLP)**: SwiGLU gating.
    *   Hidden Dimension ($D_{ff}$): Dynamically reduced from 1536 to cleanly compensate for the massive parameter cost of the extra $I$ projection matrix ($512 \times 512$ weights per layer), maintaining the strict 27.2M iso-parameter rule.

## Ablation Significance
This model tests the "Learnt Intent Superiority" hypothesis. By having dedicated parameters to route information flow ($\sigma(I)$) independently of semantic search ($Q \times K$), this model should exhibit higher reasoning capacity and dimensional utilization (Participation Ratio) than both the baseline (Model 1) and the calculated gating architecture (Model 2).
