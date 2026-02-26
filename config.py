# Repository Configuration for Learnt Intent Research

CONFIG_25M = {
    'd_model': 512,
    'n_head': 8,
    'n_layers': 8,
    'd_ff': 1536,  # This will be dynamically adjusted per variant
    'vocab_size': 50257, # Standard GPT-2 tokenizer
    'block_size': 256,
    'batch_size': 64,  # Auto-handled by gradient accumulation in train_ablation
    'muon_lr': 0.005,
    'adam_lr': 0.00015,
}

CONFIG_100M = {
    'd_model': 768,
    'n_head': 12,
    'n_layers': 12,
    'd_ff': 3072,
    'vocab_size': 16384,
    'block_size': 256,
    'batch_size': 256,
    'muon_lr': 0.002,
    'adam_lr': 0.0001,
}

CONFIG_25M_ISO = {
    'd_model': 512,
    'n_head': 8,
    'n_layers': 6,
    'd_ff': 2048,
    'vocab_size': 50257,
    'block_size': 256,
    'batch_size': 64, # Auto-handled by gradient accumulation
    'muon_lr': 0.005,
    'adam_lr': 0.00015,
}

# The 6 Ablation Variants
MODEL_VARIANTS = {
    "1_baseline": {"use_intent": False, "use_conv": False, "progressive": False},
    "2_qwen_style": {"use_intent": "calculated", "use_conv": False, "progressive": False},
    "3_learnt_intent": {"use_intent": True, "use_conv": False, "progressive": False},
    "4_spatial_base": {"use_intent": False, "use_conv": True, "conv_k": 21, "mlp_k": 21, "progressive": False},
    "5_core_synergy": {"use_intent": True, "use_conv": True, "conv_k": 21, "mlp_k": 21, "progressive": False},
    "6_full_sota": {"use_intent": True, "use_conv": True, "conv_k": 1, "mlp_k": 1, "progressive": True},
    
    # Phase 13 ISO Ablations (25M Non-Embed, Pure Causal)
    "iso_baseline": {"use_intent": False, "use_conv": False, "progressive": False},
    "iso_intent": {"use_intent": True, "use_conv": False, "progressive": False},
    "iso_conv": {"use_intent": False, "use_conv": True, "conv_k": 3, "mlp_k": 9, "progressive": False},
    "iso_intent_conv": {"use_intent": True, "use_conv": True, "conv_k": 3, "mlp_k": 9, "progressive": False},
}
