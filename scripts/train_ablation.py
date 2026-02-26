import os
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
import sys
import torch
import torch.nn as nn
from torch.cuda.amp import autocast, GradScaler
from tqdm import tqdm
import argparse
import math
import wandb

# Project Imports
sys.path.append(os.getcwd())
import torch._dynamo
torch._dynamo.config.cache_size_limit = 64
from models.base_model import LearntIntentModel
from optimizer.muon import Muon
from utils.data_utils import TurboSampler, get_participation_ratio
from config import CONFIG_25M, CONFIG_25M_ISO, CONFIG_100M, MODEL_VARIANTS

def get_model(variant_name, scale='25M'):
    if scale == '25M': config = CONFIG_25M
    elif scale == '25M_ISO': config = CONFIG_25M_ISO
    else: config = CONFIG_100M
    variant_cfg = MODEL_VARIANTS[variant_name]
    
    # Merge configs
    full_config = {**config, **variant_cfg}
    
    model = LearntIntentModel(full_config)
    return model, full_config

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--variant", type=str, required=True, choices=list(MODEL_VARIANTS.keys()))
    parser.add_argument("--scale", type=str, default="25M", choices=["25M", "25M_ISO", "100M"])
    parser.add_argument("--data", type=str, required=True)
    parser.add_argument("--steps", type=int, default=30000)
    args = parser.parse_args()

    # Remote Paratera Paths for FineWeb-Edu 10BT
    REMOTE_DATA_PATH = "/data/Learnt-Intent-LLM/data/fineweb-edu/shard_0.npy"
    if args.data and args.data != REMOTE_DATA_PATH:
        print(f"Warning: Overriding provided --data with hardcoded remote path: {REMOTE_DATA_PATH}")

    # Set hardcoded data path
    args.data = REMOTE_DATA_PATH

    wandb.init(project="Learnt-Intent-LLM", name=f"{args.variant}_{args.scale}", config=vars(args))

    DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
    
    # 1. Initialize Model
    model, config = get_model(args.variant, args.scale)
    model.to(DEVICE)
    
    # 1.5 PyTorch 2.x Compilation
    # Fusing operations to drastically speed up execution iterations
    print(f"Compiling model {args.variant} ({args.scale} scale)...")
    model = torch.compile(model)
    print(f"Initialized & Compiled Model | Steps: {args.steps}")
    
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
    
    growth_schedule = {
        15000: 3, 20000: 5, 23000: 7, 25000: 9, 26000: 11,
        27000: 13, 28000: 15, 28500: 17, 29000: 19, 29500: 21
    }
    current_k = config.get('conv_k', 1)
    
    # 5. Training Loop
    model.train()
    
    # Gradient Accumulation Logic
    # We target an effective batch size of 256
    TARGET_BATCH_SIZE = 256
    grad_accum_steps = max(1, TARGET_BATCH_SIZE // config['batch_size'])
    print(f"Target Batch: {TARGET_BATCH_SIZE} | Physical Batch: {config['batch_size']} | Accum Steps: {grad_accum_steps}")
    
    pbar = tqdm(range(args.steps), desc=f"Training {args.variant}")
    
    for step in pbar:
        # Progressive Kernel Growth (Model 6 only)
        if config.get('progressive', False) and step in growth_schedule:
            target_k = growth_schedule[step]
            if target_k > current_k:
                print(f"\n[Growth] Step {step}: Growing kernel size {current_k} -> {target_k}")
                model.set_kernel_size(target_k)
                current_k = target_k
                torch.cuda.empty_cache() # Clear old compiled graphs
        # Cosine Learning Rate Decay
        progress = step / args.steps
        lr_mult = 0.5 * (1.0 + math.cos(math.pi * progress))
        
        for g in optimizer_muon.param_groups: g['lr'] = config['muon_lr'] * lr_mult
        for g in optimizer_adam.param_groups: g['lr'] = config['adam_lr'] * lr_mult
        
        optimizer_muon.zero_grad()
        optimizer_adam.zero_grad()
        
        # Gradient Accumulation Loop
        accum_loss = 0.0
        for micro_step in range(grad_accum_steps):
            x, y = sampler.get_batch('train')
            
            with torch.amp.autocast('cuda'):
                logits, loss = model(x, y)
                loss = loss / grad_accum_steps # Scale loss
                
            scaler.scale(loss).backward()
            accum_loss += loss.item() * grad_accum_steps # Track unscaled loss for logging
            
        scaler.unscale_(optimizer_muon)
        scaler.unscale_(optimizer_adam)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        
        scaler.step(optimizer_muon)
        scaler.step(optimizer_adam)
        scaler.update()
        
        pbar.set_postfix(loss=f"{accum_loss:.4f}")
        
        # Periodic Eval & PR Logging
        if (step + 1) % 500 == 0:
            model.eval()
            
            # Setup PR Hook for middle layer
            mid_layer_idx = config['n_layers'] // 2
            captured_activations = {}
            
            def get_activation(name):
                def hook(model, input, output):
                    # Capture and detach to prevent memory leak
                    captured_activations[name] = output.detach()
                return hook
                
            # Register the hook
            target_layer = model.blocks[mid_layer_idx]
            handle = target_layer.register_forward_hook(get_activation('mid_layer'))
            
            with torch.no_grad():
                # Eval Loss
                v_iters = 50
                vl = torch.zeros(v_iters)
                for vi in range(v_iters):
                    vx, vy = sampler.get_batch('val')
                    _, vloss = model(vx, vy)
                    vl[vi] = vloss.item()
                val_loss = vl.mean().item()
                
                # PR Audit Validation Batch
                x_sample, _ = sampler.get_batch('val')
                _ = model(x_sample)
                
                # Extract and reshape activations for PR: [B, T, D] -> [B*T, D]
                mid_act = captured_activations['mid_layer']
                B, T, D = mid_act.shape
                mid_act_flat = mid_act.view(B * T, D)
                
                pr_value = get_participation_ratio(mid_act_flat)
                
                msg = f"Step {step+1}: Val Loss {val_loss:.4f} | PR: {pr_value:.4f}"
                tqdm.write(msg)
                with open(log_file, "a") as f:
                    f.write(msg + "\n")
                    
                wandb.log({
                    "step": step + 1,
                    "val_loss": val_loss,
                    "mid_layer_pr": pr_value,
                    "learning_rate_muon": optimizer_muon.param_groups[0]['lr']
                })
                
            # Remove hook to prevent memory leaks during training
            handle.remove()
            captured_activations.clear()
            model.train()

    # Save Final
    save_path = f"checkpoints/{args.variant}_{args.scale}_final.pth"
    os.makedirs("checkpoints", exist_ok=True)
    torch.save(model.state_dict(), save_path)
    print(f"Training Complete. Saved to {save_path}")

if __name__ == "__main__":
    main()
