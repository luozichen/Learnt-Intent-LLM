import os
import sys
import torch
import torch.nn as nn
from torch.cuda.amp import autocast, GradScaler
from tqdm import tqdm
import argparse
import math

# Project Imports
sys.path.append(os.getcwd())
from models.base_model import LearntIntentModel
from optimizer.muon import Muon
from utils.data_utils import TurboSampler, get_participation_ratio
from config import CONFIG_25M, CONFIG_100M, MODEL_VARIANTS

def get_model(variant_name, scale='25M'):
    config = CONFIG_25M if scale == '25M' else CONFIG_100M
    variant_cfg = MODEL_VARIANTS[variant_name]
    
    # Merge configs
    full_config = {**config, **variant_cfg}
    
    model = LearntIntentModel(full_config)
    return model, full_config

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--variant", type=str, required=True, choices=list(MODEL_VARIANTS.keys()))
    parser.add_argument("--scale", type=str, default="25M", choices=["25M", "100M"])
    parser.add_argument("--data", type=str, required=True)
    parser.add_argument("--steps", type=int, default=30000)
    args = parser.parse_args()

    DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
    
    # 1. Initialize Model
    model, config = get_model(args.variant, args.scale)
    model.to(DEVICE)
    print(f"Initialized {args.variant} ({args.scale} scale) | Steps: {args.steps}")
    
    # 2. Setup Optimizers
    muon_params = []
    adam_params = []
    for name, p in model.named_parameters():
        # Muon for 2D weight matrices (excluding embeddings and head)
        if p.ndim == 2 and "token_emb" not in name and "head" not in name:
            muon_params.append(p)
        else:
            adam_params.append(p)
            
    optimizer_muon = Muon(muon_params, lr=config['muon_lr'])
    optimizer_adam = torch.optim.AdamW(adam_params, lr=config['adam_lr'], weight_decay=0.1)
    
    # 3. Data & Scaler
    sampler = TurboSampler(args.data, config['block_size'], config['batch_size'], DEVICE)
    scaler = GradScaler()
    
    # 4. Logging & Growth Setup
    log_dir = f"logs/{args.variant}_{args.scale}"
    os.makedirs(log_dir, exist_ok=True)
    log_file = os.path.join(log_dir, "training.log")
    
    progressive_schedule = [1, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21]
    growth_interval = 1000 # Grow every 1k steps
    current_k = config.get('conv_k', 1)
    
    # 5. Training Loop
    model.train()
    pbar = tqdm(range(args.steps), desc=f"Training {args.variant}")
    
    for step in pbar:
        # Progressive Kernel Growth (Model 6 only)
        if config.get('progressive', False) and (step % growth_interval == 0):
            stage_idx = min(step // growth_interval, len(progressive_schedule) - 1)
            target_k = progressive_schedule[stage_idx]
            if target_k > current_k:
                print(f"\n[Growth] Step {step}: Growing kernel size {current_k} -> {target_k}")
                model.set_kernel_size(target_k)
                current_k = target_k
                # Reset Muon for new parameters
                muon_params = []
                for name, p in model.named_parameters():
                    if p.ndim == 2 and "token_emb" not in name and "head" not in name:
                        muon_params.append(p)
                optimizer_muon = Muon(muon_params, lr=config['muon_lr'])

        # Cosine Learning Rate Decay
        progress = step / args.steps
        lr_mult = 0.5 * (1.0 + math.cos(math.pi * progress))
        
        for g in optimizer_muon.param_groups: g['lr'] = config['muon_lr'] * lr_mult
        for g in optimizer_adam.param_groups: g['lr'] = config['adam_lr'] * lr_mult
        
        # Batch
        x, y = sampler.get_batch('train')
        
        with autocast():
            logits, loss = model(x, y)
            
        optimizer_muon.zero_grad()
        optimizer_adam.zero_grad()
        
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer_muon)
        scaler.unscale_(optimizer_adam)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        
        scaler.step(optimizer_muon)
        scaler.step(optimizer_adam)
        scaler.update()
        
        pbar.set_postfix(loss=f"{loss.item():.4f}")
        
        # Periodic Eval & PR Logging
        if (step + 1) % 500 == 0:
            model.eval()
            with torch.no_grad():
                # Eval Loss
                v_iters = 50
                vl = torch.zeros(v_iters)
                for vi in range(v_iters):
                    vx, vy = sampler.get_batch('val')
                    _, vloss = model(vx, vy)
                    vl[vi] = vloss.item()
                val_loss = vl.mean().item()
                
                # PR Audit (Layer 4/Middle layer residual)
                mid_layer = config['n_layers'] // 2
                x_sample, _ = sampler.get_batch('val')
                # Simple forward to get middle state (not implemented hook-free yet, 
                # but for the paper we'll add formal hooks)
                # For now just log loss
                
                msg = f"Step {step+1}: Val Loss {val_loss:.4f}"
                tqdm.write(msg)
                with open(log_file, "a") as f:
                    f.write(msg + "\n")
            model.train()

    # Save Final
    save_path = f"checkpoints/{args.variant}_{args.scale}_final.pth"
    os.makedirs("checkpoints", exist_ok=True)
    torch.save(model.state_dict(), save_path)
    print(f"Training Complete. Saved to {save_path}")

if __name__ == "__main__":
    main()
