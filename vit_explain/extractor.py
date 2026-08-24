"""
ViTExtractor: Module to extract self-attention weights and compute gradients
with respect to the target class logit in Vision Transformer (ViT) models.
"""

from typing import List, Tuple, Optional
import torch
import torch.nn as nn


class ViTExtractor:
    """
    Extracts attention matrices A^{(l)} and gradients dS / dA^{(l)} for a Vision Transformer.
    Directly interfaces with Hugging Face transformers (e.g. google/vit-base-patch16-224)
    and PyTorch VisionTransformer architectures.
    """
    def __init__(self, model: nn.Module):
        self.model = model
        self.model.eval()

    def forward_and_backward(
        self,
        pixel_values: torch.Tensor,
        target_class_idx: Optional[int] = None
    ) -> Tuple[torch.Tensor, int, float, List[torch.Tensor], List[torch.Tensor]]:
        """
        Runs forward pass to get logits & attention matrices, followed by backward pass
        on target_class_idx to compute gradients with respect to attention weights.

        Args:
            pixel_values: Preprocessed image tensor (1, 3, 224, 224)
            target_class_idx: Target class index to explain. If None, uses top-1 predicted class.

        Returns:
            logits: (1, num_classes) tensor of predicted logits
            target_class_idx: Selected class index (int)
            target_score: Target logit value (float)
            attentions: List of attention matrices [layer_idx] -> Tensor(1, H, N, N)
            gradients: List of attention gradient matrices [layer_idx] -> Tensor(1, H, N, N)
        """
        self.model.zero_grad()
        
        # Enable gradient computation on input tensor
        if not pixel_values.requires_grad:
            pixel_values = pixel_values.clone().detach().requires_grad_(True)

        # Forward pass requesting attention output
        outputs = self.model(pixel_values, output_attentions=True)
        logits = outputs.logits
        raw_attentions = outputs.attentions  # Tuple of 12 tensors (1, H, N, N)

        # Retain gradients for each layer's attention map in autograd graph
        for layer_attn in raw_attentions:
            layer_attn.retain_grad()

        # Target class resolution
        if target_class_idx is None:
            target_class_idx = logits.argmax(dim=-1).item()

        score = logits[0, target_class_idx]

        # Backward pass to obtain dScore / dAttn
        score.backward(retain_graph=True)

        attentions_list = []
        gradients_list = []

        for layer_attn in raw_attentions:
            attentions_list.append(layer_attn.detach().clone())
            if layer_attn.grad is not None:
                gradients_list.append(layer_attn.grad.detach().clone())
            else:
                gradients_list.append(torch.zeros_like(layer_attn))

        return logits.detach(), target_class_idx, score.item(), attentions_list, gradients_list
