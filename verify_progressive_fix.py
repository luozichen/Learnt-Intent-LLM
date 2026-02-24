import torch
import sys
import os

# Project Imports
sys.path.append(os.getcwd())
from models.base_model import LearntIntentModel
from config import MODEL_VARIANTS, CONFIG_25M

def verify_progressive_stability():
    print("--- Verifying Parameter Stability ---")
    variant_cfg = MODEL_VARIANTS["6_full_sota"]
    full_config = {**CONFIG_25M, **variant_cfg}
    
    model = LearntIntentModel(full_config)
    
    # Capture initial parameter IDs
    param_ids = {name: id(p) for name, p in model.named_parameters()}
    
    print(f"Initial Kernel Size: {model.blocks[0].attn.conv_q.current_k}")
    
    # Trigger growth
    model.set_kernel_size(3)
    print(f"New Kernel Size: {model.blocks[0].attn.conv_q.current_k}")
    
    # Verify IDs are identical
    new_param_ids = {name: id(p) for name, p in model.named_parameters()}
    
    for name in param_ids:
        if param_ids[name] != new_param_ids[name]:
            print(f"FAILURE: Parameter {name} changed ID!")
            return False
    
    print("SUCCESS: All parameter IDs remained stable.")
    
    print("\n--- Verifying Masking Gradient Flow ---")
    # Small test on one progressive conv
    conv = model.blocks[0].attn.conv_q
    conv.set_k(1)
    
    x = torch.randn(1, 512, 10, requires_grad=True)
    out = conv(x)
    loss = out.sum()
    loss.backward()
    
    # When k=1, gradients for weight indices 0 to 19 should be 0
    grads = conv.conv.weight.grad
    masked_grads = grads[:, :, :-1]
    active_grads = grads[:, :, -1:]
    
    if masked_grads.abs().sum() != 0:
        print("FAILURE: Masked weights received gradients at k=1!")
        return False
        
    if active_grads.abs().sum() == 0:
        print("FAILURE: Active weight received no gradients at k=1!")
        return False

    print("SUCCESS: Gradients are correctly masked at k=1.")
    
    # Reset grads and grow to k=3
    model.zero_grad()
    conv.set_k(3)
    out = conv(x)
    loss = out.sum()
    loss.backward()
    
    new_grads = conv.conv.weight.grad
    new_masked_grads = new_grads[:, :, :-3]
    new_active_grads = new_grads[:, :, -3:]
    
    if new_masked_grads.abs().sum() != 0:
        print("FAILURE: Masked weights received gradients at k=3!")
        return False
        
    if new_active_grads.abs().sum() == 0:
        print("FAILURE: Active weights received no gradients at k=3!")
        return False

    print("SUCCESS: Gradients are correctly masked at k=3.")
    return True

if __name__ == "__main__":
    if verify_progressive_stability():
        print("\nALL VERIFICATIONS PASSED")
    else:
        sys.exit(1)
