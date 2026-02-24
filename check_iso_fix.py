import torch
import sys
import os

# Project Imports
sys.path.append(os.getcwd())
from models.base_model import LearntIntentModel
from config import MODEL_VARIANTS, CONFIG_25M

def count_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

def check_iso():
    print("--- Comparing Model 3 vs Model 6 ---")
    
    # Model 3
    cfg3 = {**CONFIG_25M, **MODEL_VARIANTS["3_learnt_intent"]}
    m3 = LearntIntentModel(cfg3)
    p3 = count_params(m3)
    
    # Model 6
    cfg6 = {**CONFIG_25M, **MODEL_VARIANTS["6_full_sota"]}
    m6 = LearntIntentModel(cfg6)
    p6 = count_params(m6)
    
    print(f"Model 3 Params: {p3:,}")
    print(f"Model 6 Params: {p6:,}")
    print(f"Difference: {p6 - p3:,}")
    
    if abs(p6 - p3) < 5000:
        print("SUCCESS: Models are iso-parameter (within tolerance)")
    else:
        print("FAILURE: Models have significant parameter discrepancy!")

if __name__ == "__main__":
    check_iso()
