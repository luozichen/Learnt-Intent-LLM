import sys
sys.path.append('.')
from models.base_model import LearntIntentModel
import torch

base_config = {
    'd_model': 512,
    'n_head': 8,
    'n_layers': 6,
    'vocab_size': 50257,
    'block_size': 256
}

variants = {
    "neon261": {"use_intent": False, "use_conv": False, "progressive": False},
    "neon262": {"use_intent": True, "use_conv": False, "progressive": False},
    "neon263": {"use_intent": False, "use_conv": True, "conv_k": 3, "mlp_k": 9, "progressive": False},
    "neon264": {"use_intent": True, "use_conv": True, "conv_k": 3, "mlp_k": 9, "progressive": False},
}

def count_non_embed(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad) - model.token_emb.weight.numel()

# 1. Baseline Target
cfg_261 = {**base_config, **variants['neon261'], 'd_ff': 2048}
model_261 = LearntIntentModel(cfg_261)
target_params = count_non_embed(model_261)
print(f"neon261 (Baseline - d_ff=2048): {target_params:,} parameters")

# 2. Find Parity for others
for name, variant_cfg in variants.items():
    if name == 'neon261': continue
    
    for d_ff in range(2048, 1000, -1):
        test_cfg = {**base_config, **variant_cfg, 'd_ff': d_ff}
        model = LearntIntentModel(test_cfg)
        count = count_non_embed(model)
        
        if count <= target_params:
            print(f"{name} (Target: {target_params:,}) -> d_ff={d_ff} yields {count:,} parameters. Diff: {target_params - count}")
            break
