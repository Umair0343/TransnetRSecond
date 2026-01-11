"""
TransNetR with Dynamic Head for Partially Labeled Multi-Task Segmentation

This model extends TransNetR with:
1. Task and Scale token embeddings (hybrid injection)
2. Controller for generating dynamic head parameters
3. Dynamic convolution head for task-specific predictions

Based on HATs (Transformer) and PrPSeg (CNN) token injection strategies.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from resnet import resnet50


def get_norm(num_channels, num_groups=16):
    """Get GroupNorm with appropriate number of groups (PrPSeg-style)."""
    # Ensure num_groups doesn't exceed num_channels
    num_groups = min(num_groups, num_channels)
    # Ensure num_channels is divisible by num_groups
    while num_channels % num_groups != 0:
        num_groups -= 1
    return nn.GroupNorm(num_groups, num_channels)


class Conv2D(nn.Module):
    def __init__(self, in_c, out_c, kernel_size=3, padding=1, stride=1, dilation=1, bias=True, act=True):
        super().__init__()
        self.act = act
        self.conv = nn.Sequential(
            nn.Conv2d(in_c, out_c, kernel_size, padding=padding, dilation=dilation, stride=stride, bias=bias),
            get_norm(out_c)  # GroupNorm instead of BatchNorm (batch-size independent)
        )
        self.relu = nn.LeakyReLU(negative_slope=0.1, inplace=True)

    def forward(self, x):
        x = self.conv(x)
        if self.act:
            x = self.relu(x)
        return x


class residual_block(nn.Module):
    def __init__(self, in_c, out_c):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_c, out_c, kernel_size=3, padding=1),
            get_norm(out_c),  # GroupNorm
            nn.LeakyReLU(negative_slope=0.1, inplace=True),
            nn.Conv2d(out_c, out_c, kernel_size=3, padding=1),
            get_norm(out_c)  # GroupNorm
        )
        self.shortcut = nn.Sequential(
            nn.Conv2d(in_c, out_c, kernel_size=1, padding=0),
            get_norm(out_c)  # GroupNorm
        )
        self.relu = nn.LeakyReLU(negative_slope=0.1, inplace=True)

    def forward(self, inputs):
        x = self.conv(inputs)
        s = self.shortcut(inputs)
        return self.relu(x + s)


class residual_transformer_block_dynamic(nn.Module):
    """
    Residual Transformer Block with optional token injection.
    Tokens can be concatenated to the patch sequence (HATs style).
    """
    def __init__(self, in_c, out_c, patch_size=4, num_heads=4, num_layers=2, dim=None, use_tokens=True):
        super().__init__()
        self.ps = patch_size
        self.use_tokens = use_tokens
        self.out_c = out_c
        self.c1 = Conv2D(in_c, out_c)

        # Linear projection to match transformer dimension
        patch_dim = (patch_size ** 2) * out_c
        self.patch_proj_in = nn.Linear(patch_dim, dim) if patch_dim != dim else nn.Identity()
        self.patch_proj_out = nn.Linear(dim, patch_dim) if patch_dim != dim else nn.Identity()

        encoder_layer = nn.TransformerEncoderLayer(d_model=dim, nhead=num_heads, batch_first=True)
        self.te = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)

        self.c2 = Conv2D(out_c, out_c, kernel_size=1, padding=0, act=False)
        self.c3 = Conv2D(in_c, out_c, kernel_size=1, padding=0, act=False)
        self.relu = nn.LeakyReLU(negative_slope=0.1, inplace=True)
        self.r1 = residual_block(out_c, out_c)
        
        self.dim = dim

    def forward(self, inputs, task_token=None, scale_token=None):
        x = self.c1(inputs)

        b, c, h, w = x.shape
        
        # Reshape to patches: (B, num_patches, patch_size^2 * C)
        # Make sure h and w are divisible by patch_size
        h_pad = (self.ps - h % self.ps) % self.ps
        w_pad = (self.ps - w % self.ps) % self.ps
        if h_pad > 0 or w_pad > 0:
            x = F.pad(x, (0, w_pad, 0, h_pad))
            b, c, h_new, w_new = x.shape
        else:
            h_new, w_new = h, w
        
        num_patches_h = h_new // self.ps
        num_patches_w = w_new // self.ps
        num_patches = num_patches_h * num_patches_w
        
        # Reshape: (B, C, H, W) -> (B, num_patches, patch_dim)
        x = x.reshape(b, c, num_patches_h, self.ps, num_patches_w, self.ps)
        x = x.permute(0, 2, 4, 3, 5, 1).reshape(b, num_patches, -1)  # (B, num_patches, ps*ps*c)
        
        # Project to transformer dimension
        x = self.patch_proj_in(x)  # (B, num_patches, dim)
        
        # HATs-style token injection: concatenate tokens to sequence
        if self.use_tokens and task_token is not None:
            if scale_token is not None:
                # Both task and scale tokens
                x = torch.cat([task_token, scale_token, x], dim=1)  # (B, 2+num_patches, dim)
                x = self.te(x)
                x = x[:, 2:, :]  # Remove tokens after attention
            else:
                # Only task token (scale disabled)
                x = torch.cat([task_token, x], dim=1)  # (B, 1+num_patches, dim)
                x = self.te(x)
                x = x[:, 1:, :]  # Remove token after attention
        else:
            x = self.te(x)
        
        # Project back to patch dimension
        x = self.patch_proj_out(x)  # (B, num_patches, ps*ps*c)
        
        # Reshape back to spatial: (B, num_patches, patch_dim) -> (B, C, H, W)
        x = x.reshape(b, num_patches_h, num_patches_w, self.ps, self.ps, self.out_c)
        x = x.permute(0, 5, 1, 3, 2, 4).reshape(b, self.out_c, h_new, w_new)
        
        # Remove padding if added
        if h_pad > 0 or w_pad > 0:
            x = x[:, :, :h, :w]

        x = self.c2(x)
        s = self.c3(inputs)
        x = self.relu(x + s)
        x = self.r1(x)
        return x


class TransNetR_Dynamic(nn.Module):
    """
    TransNetR with Dynamic Head for Multi-Task Partially Labeled Segmentation.
    
    Features:
    - Hybrid token injection (CNN encoder + Transformer decoder)
    - Dynamic convolution head generated by controller
    - Task and scale conditioning
    
    Args:
        num_tasks: Number of segmentation tasks (default: 6)
        num_scales: Number of stain/scale types (default: 4)
    """
    def __init__(self, num_tasks=6, num_scales=4):
        super().__init__()
        
        self.num_tasks = num_tasks
        self.num_scales = num_scales
        
        # Token embedding dimensions for each layer
        # Encoder: 64, 256, 512, 1024
        # Decoder transformers: 64, 256
        # Controller: 64
        # Total: 64 + 256 + 512 + 1024 + 64 + 256 + 64 = 2240
        self.token_dims = [64, 256, 512, 1024, 64, 256, 64]
        total_token_dim = sum(self.token_dims)
        
        # Learnable task and scale embeddings
        self.task_emb = nn.Parameter(torch.randn(1, num_tasks, total_token_dim) * 0.02)
        self.scale_emb = nn.Parameter(torch.randn(1, num_scales, total_token_dim) * 0.02)
        
        # ============ ENCODER (ResNet50 - CNN) ============
        backbone = resnet50()
        self.layer0 = nn.Sequential(backbone.conv1, backbone.bn1, backbone.relu)
        self.layer1 = nn.Sequential(backbone.maxpool, backbone.layer1)
        self.layer2 = backbone.layer2
        self.layer3 = backbone.layer3
        self.layer4 = backbone.layer4  # Defined to match original TransNetR (2048 channels)

        # Projection layers for skip connections
        self.e1 = Conv2D(64, 64, kernel_size=1, padding=0)
        self.e2 = Conv2D(256, 64, kernel_size=1, padding=0)
        self.e3 = Conv2D(512, 64, kernel_size=1, padding=0)
        self.e4 = Conv2D(1024, 64, kernel_size=1, padding=0)

        # ============ DECODER (Hybrid CNN + Transformer) ============
        self.up = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=True)
        
        # Transformer decoder blocks with token injection
        self.r1 = residual_transformer_block_dynamic(64+64, 64, dim=64, use_tokens=True)
        self.r2 = residual_transformer_block_dynamic(64+64, 64, dim=256, use_tokens=True)
        
        # Final residual block (CNN only, tokens added to features)
        self.r3 = residual_block(64+64, 64)

        # ============ DYNAMIC HEAD COMPONENTS ============
        # Global Average Pooling (GroupNorm like PrPSeg)
        self.GAP = nn.Sequential(
            get_norm(64),  # GroupNorm instead of BatchNorm
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((1, 1))
        )
        
        # Pre-classification conv (64 -> 8 channels)
        self.precls_conv = nn.Sequential(
            get_norm(64),  # GroupNorm instead of BatchNorm
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 8, kernel_size=1)
        )
        
        # Controller: generates 162 parameters for dynamic head
        # Input: GAP features (64) + task token (64) + scale token (64) = 192
        # Output: 162 (for 3 conv layers: 8->8->8->2)
        self.controller = nn.Conv2d(64 + 64 + 64, 162, kernel_size=1, stride=1, padding=0)
        
        # Token projectors for controller conditioning
        self.task_proj = nn.Linear(64, 64)
        self.scale_proj = nn.Linear(64, 64)

    def _get_tokens(self, task_id, scale_id, batch_size):
        """
        Extract and split tokens for each layer based on task_id and scale_id.
        
        Returns:
            Dictionary with tokens for each component
        """
        # Get full token vectors
        task_token = self.task_emb[:, task_id[0].long(), :].repeat(batch_size, 1)  # (B, 2240)
        scale_token = self.scale_emb[:, scale_id[0].long(), :].repeat(batch_size, 1)  # (B, 2240)
        
        # Split into layer-specific tokens
        tokens = {}
        start = 0
        
        # Encoder tokens (add to feature maps)
        for i, dim in enumerate(self.token_dims[:4]):
            end = start + dim
            tokens[f'enc_{i}'] = {
                'task': task_token[:, start:end].unsqueeze(-1).unsqueeze(-1),  # (B, C, 1, 1)
                'scale': scale_token[:, start:end].unsqueeze(-1).unsqueeze(-1)
            }
            start = end
        
        # Decoder transformer tokens (concatenate to sequence)
        for i, dim in enumerate(self.token_dims[4:6]):
            end = start + dim
            tokens[f'dec_{i}'] = {
                'task': task_token[:, start:end].unsqueeze(1),  # (B, 1, D)
                'scale': scale_token[:, start:end].unsqueeze(1)
            }
            start = end
        
        # Controller token
        end = start + self.token_dims[6]
        tokens['controller'] = {
            'task': task_token[:, start:end],  # (B, 64)
            'scale': scale_token[:, start:end]
        }
        
        return tokens

    def parse_dynamic_params(self, params, channels, weight_nums, bias_nums):
        """
        Parse flattened parameters into weights and biases for dynamic convolutions.
        """
        assert params.dim() == 2
        assert len(weight_nums) == len(bias_nums)
        assert params.size(1) == sum(weight_nums) + sum(bias_nums)

        num_insts = params.size(0)
        num_layers = len(weight_nums)

        params_splits = list(torch.split_with_sizes(
            params, weight_nums + bias_nums, dim=1
        ))

        weight_splits = params_splits[:num_layers]
        bias_splits = params_splits[num_layers:]

        for l in range(num_layers):
            if l < num_layers - 1:
                weight_splits[l] = weight_splits[l].reshape(num_insts * channels, -1, 1, 1)
                bias_splits[l] = bias_splits[l].reshape(num_insts * channels)
            else:
                weight_splits[l] = weight_splits[l].reshape(num_insts * 2, -1, 1, 1)
                bias_splits[l] = bias_splits[l].reshape(num_insts * 2)

        return weight_splits, bias_splits

    def heads_forward(self, features, weights, biases, num_insts):
        """
        Apply dynamic convolutions with instance-specific weights.
        """
        assert features.dim() == 4
        n_layers = len(weights)
        x = features
        for i, (w, b) in enumerate(zip(weights, biases)):
            x = F.conv2d(x, w, bias=b, stride=1, padding=0, groups=num_insts)
            if i < n_layers - 1:
                x = F.relu(x)
        return x

    def forward(self, inputs, task_id, scale_id):
        """
        Forward pass with task conditioning.
        
        NOTE: Scale tokens are currently DISABLED due to uneven data distribution
        (Scale 2 has 0 samples, Scale 3 has only 6%).
        
        Args:
            inputs: Input images (B, 3, H, W)
            task_id: Task index tensor (B,)
            scale_id: Scale/stain index tensor (B,) - currently unused
            
        Returns:
            logits: Segmentation logits (B, 2, H, W)
        """
        batch_size = inputs.shape[0]
        
        # Get tokens for all layers
        tokens = self._get_tokens(task_id, scale_id, batch_size)
        
        # ============ ENCODER with CNN-style token injection ============
        x0 = inputs
        
        # Layer 0
        x1 = self.layer0(x0)
        x1 = x1 + tokens['enc_0']['task']  # ONLY task token (scale disabled)
        
        # Layer 1
        x2 = self.layer1(x1)
        x2 = x2 + tokens['enc_1']['task']  # ONLY task token (scale disabled)
        
        # Layer 2
        x3 = self.layer2(x2)
        x3 = x3 + tokens['enc_2']['task']  # ONLY task token (scale disabled)
        
        # Layer 3
        x4 = self.layer3(x3)
        x4 = x4 + tokens['enc_3']['task']  # ONLY task token (scale disabled)

        # Project for skip connections
        e1 = self.e1(x1)
        e2 = self.e2(x2)
        e3 = self.e3(x3)
        e4 = self.e4(x4)

        # ============ DECODER with Transformer-style token injection ============
        x = self.up(e4)
        x = torch.cat([x, e3], dim=1)
        x = self.r1(x, tokens['dec_0']['task'], None)  # ONLY task token (scale disabled)

        x = self.up(x)
        x = torch.cat([x, e2], dim=1)
        x = self.r2(x, tokens['dec_1']['task'], None)  # ONLY task token (scale disabled)

        x = self.up(x)
        x = torch.cat([x, e1], dim=1)
        x = self.r3(x)  # No transformer tokens, just CNN

        x = self.up(x)

        # ============ DYNAMIC HEAD ============
        # Global features
        x_feat = self.GAP(x)  # (B, 64, 1, 1)
        
        # Project controller tokens - ONLY task token (scale disabled)
        ctrl_task = self.task_proj(tokens['controller']['task']).unsqueeze(-1).unsqueeze(-1)  # (B, 64, 1, 1)
        
        # Condition controller on features + task token (PrPSeg-style: addition)
        # Changed from concat [x_feat, ctrl_task, ctrl_scale] to addition
        x_cond = torch.cat([x_feat, ctrl_task, ctrl_task], dim=1)  # Keep 192 dim with duplicate task token
        
        # Generate dynamic head parameters
        params = self.controller(x_cond)  # (B, 162, 1, 1)
        params = params.squeeze(-1).squeeze(-1)  # (B, 162)
        
        # Prepare features for dynamic head
        head_inputs = self.precls_conv(x)  # (B, 8, H, W)
        N, _, H, W = head_inputs.size()
        head_inputs = head_inputs.reshape(1, -1, H, W)  # (1, B*8, H, W)
        
        # Dynamic convolution parameters
        weight_nums = [8*8, 8*8, 8*2]  # 64, 64, 16
        bias_nums = [8, 8, 2]
        
        weights, biases = self.parse_dynamic_params(params, 8, weight_nums, bias_nums)
        
        # Apply dynamic head
        logits = self.heads_forward(head_inputs, weights, biases, N)
        logits = logits.reshape(-1, 2, H, W)  # (B, 2, H, W)
        
        return logits


def TransNetR_DynamicHead(num_tasks=6, num_scales=4):
    """
    Factory function to create TransNetR with Dynamic Head.
    
    Args:
        num_tasks: Number of segmentation tasks
        num_scales: Number of stain/scale types (NOTE: scale tokens currently disabled)
        
    Returns:
        TransNetR_Dynamic model
    """
    print(f"Creating TransNetR with Dynamic Head: {num_tasks} tasks, {num_scales} scales")
    print("Using DynConv 8,8,2 | GroupNorm (batch-size independent) | Scale tokens DISABLED")
    return TransNetR_Dynamic(num_tasks=num_tasks, num_scales=num_scales)


if __name__ == "__main__":
    # Test model
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    model = TransNetR_DynamicHead(num_tasks=6, num_scales=4).to(device)
    
    # Test input
    x = torch.randn(4, 3, 512, 512).to(device)
    task_id = torch.tensor([0, 1, 2, 3]).to(device)
    scale_id = torch.tensor([1, 1, 2, 0]).to(device)
    
    # Forward pass
    y = model(x, task_id, scale_id)
    
    print(f"Input shape: {x.shape}")
    print(f"Output shape: {y.shape}")
    print(f"Total parameters: {sum(p.numel() for p in model.parameters()):,}")
    print("Model test PASSED!")
