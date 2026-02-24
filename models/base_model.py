import torch
import torch.nn as nn
import torch.nn.functional as F

class RMSNorm(nn.Module):
    def __init__(self, dim, eps=1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))
    def forward(self, x):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * self.weight

def apply_rotary_emb(x, freqs_cos, freqs_sin):
    d = x.shape[-1]
    x_even, x_odd = x[..., :d:2], x[..., 1:d:2]
    cos = freqs_cos[:x.shape[1]].view(1, x.shape[1], 1, -1)
    sin = freqs_sin[:x.shape[1]].view(1, x.shape[1], 1, -1)
    return torch.cat([x_even * cos - x_odd * sin, x_even * sin + x_odd * cos], dim=-1)

class ProgressiveConv1d(nn.Module):
    def __init__(self, d_model, max_k=21):
        super().__init__()
        self.max_k = max_k
        self.current_k = 1
        self.conv = nn.Conv1d(d_model, d_model, kernel_size=max_k, groups=d_model, bias=False)
        # Identity initialization (last weight is 1.0)
        nn.init.zeros_(self.conv.weight)
        self.conv.weight.data[:, :, -1] = 1.0
        # Freeze until growth starts (to match baseline behavior)
        self.conv.weight.requires_grad = False

    def set_k(self, new_k):
        self.current_k = min(new_k, self.max_k)
        if self.current_k > 1:
            self.conv.weight.requires_grad = True

    def forward(self, x):
        # Create a binary mask [out_channels, in_channels/groups, kernel_size]
        mask = torch.zeros_like(self.conv.weight)
        mask[:, :, -self.current_k:] = 1.0
        
        # Apply mask to weight for fixed-size convolution
        effective_weight = self.conv.weight * mask
        
        # Apply causal padding for the maximum kernel size
        x = F.pad(x, (self.max_k - 1, 0))
        return F.conv1d(x, effective_weight, groups=x.size(1))

class ModularAttention(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.n_head = config['n_head']
        self.head_dim = config['d_model'] // config['n_head']
        d_model = config['d_model']
        
        # Ablation Flags
        self.use_intent = config.get('use_intent', True)
        self.use_conv = config.get('use_conv', True)
        self.k = config.get('conv_k', 1)
        self.progressive = config.get('progressive', False)

        # Projections
        if self.use_intent == "calculated":
            self.c_attn = nn.Linear(d_model, 3 * d_model, bias=False)
            self.gate_proj = nn.Linear(self.head_dim, self.head_dim, bias=False)
        else:
            n_proj = 4 if self.use_intent else 3
            self.c_attn = nn.Linear(d_model, n_proj * d_model, bias=False)
        
        if self.use_conv:
            if self.progressive:
                self.conv_q = ProgressiveConv1d(d_model, max_k=21)
                self.conv_k = ProgressiveConv1d(d_model, max_k=21)
                self.conv_v = ProgressiveConv1d(d_model, max_k=21)
                if self.use_intent is True:
                    self.conv_i = ProgressiveConv1d(d_model, max_k=21)
            else:
                self.conv_q = nn.Conv1d(d_model, d_model, kernel_size=self.k, groups=d_model, bias=False)
                self.conv_k = nn.Conv1d(d_model, d_model, kernel_size=self.k, groups=d_model, bias=False)
                self.conv_v = nn.Conv1d(d_model, d_model, kernel_size=self.k, groups=d_model, bias=False)
                if self.use_intent is True:
                    self.conv_i = nn.Conv1d(d_model, d_model, kernel_size=self.k, groups=d_model, bias=False)

        self.q_norm = RMSNorm(self.head_dim)
        self.k_norm = RMSNorm(self.head_dim)
        self.c_proj = nn.Linear(d_model, d_model, bias=False)

    def forward(self, x, freqs_cos, freqs_sin):
        B, T, C = x.shape
        proj_out = self.c_attn(x)
        
        if self.use_intent == "calculated":
            q, k, v = proj_out.split(C, dim=2)
            q_temp = q.view(B, T, self.n_head, self.head_dim)
            intent = self.gate_proj(q_temp).view(B, T, C)
        elif self.use_intent is True:
            q, k, v, intent = proj_out.split(C, dim=2)
        else:
            q, k, v = proj_out.split(C, dim=2)
            intent = None

        if self.use_conv:
            if self.progressive:
                # ProgressiveConv1d handles padding internally
                q = self.conv_q(q.transpose(1, 2)).transpose(1, 2)
                k = self.conv_k(k.transpose(1, 2)).transpose(1, 2)
                v = self.conv_v(v.transpose(1, 2)).transpose(1, 2)
                if self.use_intent is True:
                    intent = self.conv_i(intent.transpose(1, 2)).transpose(1, 2)
            else:
                pad = self.k - 1
                q = self.conv_q(F.pad(q.transpose(1, 2), (pad, 0))).transpose(1, 2)
                k = self.conv_k(F.pad(k.transpose(1, 2), (pad, 0))).transpose(1, 2)
                v = self.conv_v(F.pad(v_raw.transpose(1, 2), (pad, 0))).transpose(1, 2)
                if self.use_intent is True:
                    intent = self.conv_i(F.pad(intent.transpose(1, 2), (pad, 0))).transpose(1, 2)

        # Standard Attention Operations
        q = q.view(B, T, self.n_head, self.head_dim)
        k = k.view(B, T, self.n_head, self.head_dim)
        v = v.view(B, T, self.n_head, self.head_dim)
        
        q, k = self.q_norm(q), self.k_norm(k)
        q = apply_rotary_emb(q, freqs_cos, freqs_sin)
        k = apply_rotary_emb(k, freqs_cos, freqs_sin)
        
        q, k, v = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
        
        attn_out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        
        # Gating Logic
        if self.use_intent == "calculated":
            intent = intent.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
            y = F.silu(intent) * attn_out
        elif self.use_intent is True:
            intent = intent.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
            y = torch.sigmoid(intent) * attn_out
        else:
            y = attn_out
            
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        return self.c_proj(y)

class ModularMLP(nn.Module):
    def __init__(self, config):
        super().__init__()
        d_model = config['d_model']
        d_ff = config['d_ff']
        self.use_conv = config.get('use_conv', True)
        self.k = config.get('mlp_k', 1)
        self.progressive = config.get('progressive', False)
        
        if self.use_conv:
            if self.progressive:
                self.conv_gate = ProgressiveConv1d(d_model, max_k=21)
            else:
                self.conv_gate = nn.Conv1d(d_model, d_model, kernel_size=self.k, groups=d_model, bias=False)
            self.c_gate_proj = nn.Linear(d_model, d_ff, bias=False)
        else:
            self.w_gate = nn.Linear(d_model, d_ff, bias=False)
            
        self.w1 = nn.Linear(d_model, d_ff, bias=False)
        self.w2 = nn.Linear(d_ff, d_model, bias=False)

    def forward(self, x):
        if self.use_conv:
            if self.progressive:
                c = self.conv_gate(x.transpose(1, 2)).transpose(1, 2)
            else:
                pad = self.k - 1
                c = self.conv_gate(F.pad(x.transpose(1, 2), (pad, 0))).transpose(1, 2)
            gate = F.silu(self.c_gate_proj(c))
        else:
            gate = F.silu(self.w_gate(x))
            
        return self.w2(gate * self.w1(x))

class Block(nn.Module):
    def __init__(self, config_original):
        super().__init__()
        # We need to compute the exact number of parameters added by the experimental features
        # and subtract that from the MLP hidden dimension (d_ff) to keep the total block 
        # parameters constant.
        
        config = config_original.copy()
        d_model = config['d_model']
        base_d_ff = config['d_ff']
        use_intent = config.get('use_intent', False)
        use_conv = config.get('use_conv', False)
        conv_k = config.get('conv_k', 1)
        mlp_k = config.get('mlp_k', 1)
        head_dim = d_model // config['n_head']
        
        # Calculate added parameters
        added_params = 0
        
        # 1. Intent Projection params
        if use_intent == "calculated":
            added_params += head_dim * head_dim # gate_proj
        elif use_intent is True:
            added_params += d_model * d_model # extra d_model in c_attn

        # 2. Convolution params
        if use_conv:
            effective_k = 21 if config.get('progressive', False) else conv_k
            effective_mlp_k = 21 if config.get('progressive', False) else mlp_k
            
            added_params += d_model * effective_k # conv_q
            added_params += d_model * effective_k # conv_k
            added_params += d_model * effective_k # conv_v
            if use_intent is True:
                added_params += d_model * effective_k # conv_i
            
            added_params += d_model * effective_mlp_k # conv_gate in MLP
            
        # 3. Adjust d_ff
        # The base MLP has parameters for w_gate (d_model * d_ff), w1 (d_model * d_ff), and w2 (d_ff * d_model).
        # When use_conv is true, w_gate is effectively replaced by a Conv1d and c_gate_proj.
        # Let's see the MLP parameter cost depending on use_conv:
        # If use_conv == False: MLP params = 3 * d_model * d_ff
        # If use_conv == True: MLP params = d_model * mlp_k (counted above) + d_model * d_ff (c_gate_proj) + 2 * d_model * d_ff (w1, w2) = 3 * d_model * d_ff + d_model * mlp_k
        # 
        # So we just subtract the extra params from the baseline 3 * d_model * d_ff
        # Target MLP params = 3 * d_model * base_d_ff - added_params
        # Target d_ff = Target MLP params / (3 * d_model)
        
        target_mlp_params = 3 * d_model * base_d_ff - added_params
        # Calculate the new d_ff, ensuring it's an integer
        adjusted_d_ff = max(1, target_mlp_params // (3 * d_model))
        
        config['d_ff'] = adjusted_d_ff
        
        self.ln1 = RMSNorm(config['d_model'])
        self.attn = ModularAttention(config)
        self.ln2 = RMSNorm(config['d_model'])
        self.mlp = ModularMLP(config)
        
    def forward(self, x, f_cos, f_sin):
        x = x + self.attn(self.ln1(x), f_cos, f_sin)
        x = x + self.mlp(self.ln2(x))
        return x

class LearntIntentModel(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.token_emb = nn.Embedding(config['vocab_size'], config['d_model'])
        self.blocks = nn.ModuleList([Block(config) for _ in range(config['n_layers'])])
        self.ln_f = RMSNorm(config['d_model'])
        self.head = nn.Linear(config['d_model'], config['vocab_size'], bias=False)
        
        # Weight tying
        self.token_emb.weight = self.head.weight
        
        # RoPE Pre-computation
        dim = config['d_model'] // config['n_head']
        inv_freq = 1.0 / (10000.0 ** (torch.arange(0, dim, 2).float() / dim))
        t = torch.arange(config['block_size']).float()
        freqs = torch.outer(t, inv_freq)
        self.register_buffer("freqs_cos", torch.cos(freqs))
        self.register_buffer("freqs_sin", torch.sin(freqs))

    def forward(self, idx, targets=None):
        x = self.token_emb(idx)
        for block in self.blocks:
            x = block(x, self.freqs_cos, self.freqs_sin)
        
        logits = self.head(self.ln_f(x))
        
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.view(-1, self.config['vocab_size']), targets.view(-1))
            
        return logits, loss

    def set_kernel_size(self, k):
        """
        Dynamically update kernel sizes for progressive growth using masking.
        Non-destructive to model structure/parameters.
        """
        for block in self.blocks:
            # Update Attention Progressive Convs
            if hasattr(block.attn, 'conv_q') and isinstance(block.attn.conv_q, ProgressiveConv1d):
                block.attn.conv_q.set_k(k)
                block.attn.conv_k.set_k(k)
                block.attn.conv_v.set_k(k)
                if hasattr(block.attn, 'conv_i'):
                    block.attn.conv_i.set_k(k)
            
            # Update MLP Progressive Conv
            if hasattr(block.mlp, 'conv_gate') and isinstance(block.mlp.conv_gate, ProgressiveConv1d):
                block.mlp.conv_gate.set_k(k)
