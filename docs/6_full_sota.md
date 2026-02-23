# Model 6: Full SOTA (Core Synergy + Progressive Growth)

## Overview
This is the ultimate expression of the Learnt Intent architecture. It implements all the features of Model 5 (Dedicated Learnt Intent + Spatial Convolutions), but radically alters *how* the convolutions are trained via a structural curriculum called "Progressive Kernel Growth."

## Architecture Details
*   **Scale**: Exactly 27.2M active parameters (at maximum size).
*   **Geometry**: $L=8$, $H=8$, $D=512$, $D_h=64$.
*   **Attention Mechanism & MLP**: Same computational graph as Model 5 (Core Synergy).
*   **Progressive Kernel Growth Schedule**:
    *   Unlike Model 5, which starts training with a fixed $k=21$ kernel, Model 6 begins training exactly like Model 3 (Pure Learnt Intent) with a kernel size of $k=1$ (a pointwise convolution, effectively a linear transform).
    *   Every 1,000 steps, the architecture is dynamically modified during the training loop. The script calls `model.set_kernel_size(k)`.
    *   Growth Schedule: $1 \to 3 \to 5 \to 7 \to 9 \to 11 \to 13 \to 15 \to 17 \to 19 \to 21$.
    *   **Zero-Padding Expansion**: When expanding from $k \to k+2$, the existing trained weights from the smaller kernel are preserved in the center of the new weight tensor, and the newly added spatial dimensions on the edges are initialized to zero.

## Ablation Significance
The theoretical justification is that initializing a massive $k=21$ convolution on random noise is chaotic and inefficient. By starting at $k=1$, the model learns strict, high-quality pointwise representations (like a standard Transformer). As the kernel slowly expands, the network gracefully learns how to incorporate neighboring spatial information into its mature representations without destructive interference.

If Model 6 empirically surpasses Model 5, it proves that the *curriculum of structural growth* is a superior training technique for spatially-aware LLMs compared to static initialization. It establishes the final State-Of-The-Art (SOTA) for the target architecture.
