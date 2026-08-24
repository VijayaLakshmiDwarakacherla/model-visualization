"""
methods.py: Implementations of Vision Transformer (ViT) interpretability algorithms.
Includes mathematically rigorous Gradient-weighted Attention Rollout (with row normalization),
Standard Attention Rollout (Abnar & Zuidema 2020), and Last-Layer Attention.
"""

from typing import List, Tuple
import torch
import torch.nn.functional as F


class GradientAttentionRollout:
    """
    Computes class-specific gradient-weighted attention rollout for Vision Transformers.
    Combines self-attention maps with positive target class gradients dS / dA,
    adds identity skip connections, applies row normalization, and propagates relevance across layers.
    """
    def __init__(self, use_relu: bool = True, normalize_rows: bool = True):
        self.use_relu = use_relu
        self.normalize_rows = normalize_rows

    def __call__(
        self,
        attentions: List[torch.Tensor],
        gradients: List[torch.Tensor]
    ) -> torch.Tensor:
        """
        Args:
            attentions: List of L tensors of shape (1, H, N, N)
            gradients: List of L tensors of shape (1, H, N, N)

        Returns:
            heatmap_grid: (14, 14) 2D tensor of patch attributions
        """
        num_layers = len(attentions)
        batch_size, num_heads, seq_len, _ = attentions[0].shape
        device = attentions[0].device

        # Initialize joint relevance matrix R as Identity (N, N)
        relevance = torch.eye(seq_len, device=device)

        for l in range(num_layers):
            attn = attentions[l][0]  # Shape: (H, N, N)
            grad = gradients[l][0]   # Shape: (H, N, N)

            # Positive gradient gating: G = max(0, dS/dA)
            if self.use_relu:
                grad_weight = F.relu(grad)
            else:
                grad_weight = grad

            # Elementwise weighting: A_weighted = A * G
            weighted_attn = attn * grad_weight  # Shape: (H, N, N)

            # Head aggregation: A_layer = Mean_h(A_weighted)
            layer_relevance = weighted_attn.mean(dim=0)  # Shape: (N, N)
            layer_relevance = F.relu(layer_relevance)

            # Add identity matrix for residual connection
            identity = torch.eye(seq_len, device=device)
            a_hat = layer_relevance + identity

            # Row Normalization: Ensure rows sum to 1 to preserve probability distribution
            if self.normalize_rows:
                row_sums = a_hat.sum(dim=-1, keepdim=True)
                row_sums = torch.where(row_sums > 1e-8, row_sums, torch.ones_like(row_sums))
                a_hat = a_hat / row_sums

            # Layer-wise propagation: R_{l+1} = A_hat_{l} * R_{l}
            relevance = torch.matmul(a_hat, relevance)

        # Extract CLS token row (index 0) looking at spatial patch tokens (indices 1:)
        cls_to_patches = relevance[0, 1:]  # Length 196 for 14x14 grid

        # Reshape to 14x14 grid
        grid_size = int(cls_to_patches.shape[0] ** 0.5)
        heatmap_grid = cls_to_patches.reshape(grid_size, grid_size)

        return heatmap_grid


class AttentionRollout:
    """
    Computes standard (class-agnostic) Attention Rollout (Abnar & Zuidema 2020).
    Averages attention across heads and recursively multiplies matrices across layers.
    """
    def __init__(self, discard_ratio: float = 0.9):
        self.discard_ratio = discard_ratio

    def __call__(self, attentions: List[torch.Tensor]) -> torch.Tensor:
        num_layers = len(attentions)
        batch_size, num_heads, seq_len, _ = attentions[0].shape
        device = attentions[0].device

        result = torch.eye(seq_len, device=device)

        for l in range(num_layers):
            attn = attentions[l][0]  # (H, N, N)
            
            # Mean across heads
            attn_heads_fused = attn.mean(dim=0)  # (N, N)

            # Optionally discard lowest attention weights to reduce noise
            if self.discard_ratio > 0:
                flat = attn_heads_fused.view(-1)
                num_elements = flat.size(0)
                k = int(num_elements * self.discard_ratio)
                if k > 0:
                    threshold = torch.kthvalue(flat, k).values
                    attn_heads_fused = torch.where(
                        attn_heads_fused < threshold,
                        torch.zeros_like(attn_heads_fused),
                        attn_heads_fused
                    )

            # Add identity matrix for residual skip connection & normalize rows
            identity = torch.eye(seq_len, device=device)
            a_with_residual = 0.5 * attn_heads_fused + 0.5 * identity
            row_sums = a_with_residual.sum(dim=-1, keepdim=True)
            row_sums = torch.where(row_sums > 1e-8, row_sums, torch.ones_like(row_sums))
            a_norm = a_with_residual / row_sums

            result = torch.matmul(a_norm, result)

        cls_to_patches = result[0, 1:]
        grid_size = int(cls_to_patches.shape[0] ** 0.5)
        return cls_to_patches.reshape(grid_size, grid_size)


class LastLayerAttention:
    """
    Direct attention map from the CLS token to spatial patch tokens at the final Transformer layer.
    """
    def __call__(self, attentions: List[torch.Tensor]) -> torch.Tensor:
        last_attn = attentions[-1][0]  # (H, N, N)
        mean_attn = last_attn.mean(dim=0)  # (N, N)
        cls_to_patches = mean_attn[0, 1:]
        grid_size = int(cls_to_patches.shape[0] ** 0.5)
        return cls_to_patches.reshape(grid_size, grid_size)
