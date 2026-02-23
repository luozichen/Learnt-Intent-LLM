import torch
from torch.optim import Optimizer

@torch.no_grad()
def zeropower_polar_express(G: torch.Tensor, steps: int = 5):
    """
    Newton-Schulz iteration for orthogonalization (V4 Reference Aligned).
    Ensures weight matrices maintain maximum dimensional diversity (PR).
    """
    coeffs_list = [
        (8.156554524902461, -22.48329292557795, 15.878769915207462),
        (4.042929935166739, -2.808917465908714, 0.5000178451051316),
        (3.8916678022926607, -2.772484153217685, 0.5060648178503393),
        (3.285753657755655, -2.3681294933425376, 0.46449024233003106),
        (2.3465413258596377, -1.7097828382687081, 0.42323551169305323)
    ]
    
    X = G.to(torch.float32)
    transpose_needed = X.size(-2) > X.size(-1) 
    if transpose_needed: X = X.mT 
    
    # Normalize
    X = X / (X.norm(dim=(-2, -1), keepdim=True) * 1.01 + 1e-7)
    
    # Newton-Schulz Iterations
    for a, b, c in coeffs_list[:steps]:
        A = X @ X.mT 
        A2 = A @ A 
        B = b * A + c * A2
        X = a * X + B @ X 
        
    if transpose_needed: X = X.mT 
    return X

class Muon(Optimizer):
    """
    Muon Optimizer: Maintains orthogonal weight matrices for enhanced dimensional throughput.
    Designed for Scale-Inavriant LLM training.
    """
    def __init__(self, params, lr=0.005, momentum=0.95, ns_steps=5):
        defaults = dict(lr=lr, momentum=momentum, ns_steps=ns_steps)
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self):
        for group in self.param_groups:
            for p in group["params"]:
                if p.grad is None: continue
                g = p.grad
                state = self.state[p]
                
                if "momentum_buffer" not in state:
                    state["momentum_buffer"] = torch.zeros_like(g)
                buf = state["momentum_buffer"]
                
                # Momentum update
                buf.lerp_(g, 1 - group["momentum"])
                g = g.lerp_(buf, group["momentum"])
                
                # Orthogonalize
                g = zeropower_polar_express(g, steps=group["ns_steps"])
                g = g.to(p.dtype)
                
                # Apply update with scale compensation
                scale = max(1, p.size(-2) / p.size(-1))**0.5
                p.add_(g.view_as(p), alpha=-group["lr"] * scale)
