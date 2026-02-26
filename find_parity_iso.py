import sys
sys.path.append('.')
from models.base_model import LearntIntentModel
from config import CONFIG_25M_ISO, MODEL_VARIANTS

def count_non_embed(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad) - model.token_emb.weight.numel()

print("Phase 13: 25M Parameter Sweet Spot Target Verification")

for variant in ["iso_baseline", "iso_intent", "iso_conv", "iso_intent_conv"]:
    cfg = {**CONFIG_25M_ISO, **MODEL_VARIANTS[variant]}
    model = LearntIntentModel(cfg)
    print(f"{variant}: {count_non_embed(model):,} non-embed parameters")
