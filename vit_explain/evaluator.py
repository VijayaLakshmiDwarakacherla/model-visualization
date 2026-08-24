"""
evaluator.py: Comprehensive quantitative validation suite for Vision Transformer interpretability maps.
Implements Deletion Curve & AUC, Insertion Curve & AUC, and Weight Randomization sanity checks.
"""

from typing import Tuple, Dict, Any, List, Optional
import copy
import json
import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt


class ViTEvaluator:
    """
    Quantitative Validation Suite for ViT Model Interpretability.
    Computes Deletion AUC, Insertion AUC, and Weight Randomization Sanity Checks.
    """

    def __init__(self, model: nn.Module, processor: Any):
        self.model = model
        self.processor = processor

    def evaluate_deletion_and_insertion(
        self,
        pixel_values: torch.Tensor,
        heatmap_grid: torch.Tensor,
        target_class_idx: int,
        steps: int = 10,
        patch_size: int = 16,
        save_plot_path: Optional[str] = None
    ) -> Dict[str, Any]:
        """
        Executes Deletion and Insertion tests across a full spectrum of patch ratios,
        calculates Area Under Curve (AUC) for both, and optionally saves the evaluation plot.

        Note on Insertion Baseline:
            Masked baseline patches are initialized to 0.0 in preprocessed tensor space.
            Because ViTImageProcessor normalizes inputs to zero mean, tensor 0.0 corresponds
            to the neutral dataset mean pixel value.

        Args:
            pixel_values: Preprocessed image tensor of shape (1, 3, 224, 224)
            heatmap_grid: (14, 14) patch attribution tensor
            target_class_idx: Target class index to evaluate
            steps: Number of evaluation steps from 0% to 100% masking/restoration
            patch_size: Size of patch in pixels (default 16)
            save_plot_path: File path to save Deletion/Insertion curve figure

        Returns:
            Dictionary containing deletion probs, insertion probs, deletion AUC, insertion AUC.
        """
        self.model.eval()

        with torch.no_grad():
            orig_logits = self.model(pixel_values).logits
            orig_probs = torch.softmax(orig_logits, dim=-1)
            orig_target_prob = orig_probs[0, target_class_idx].item()

        flat_heatmap = heatmap_grid.view(-1)  # Length 196
        num_patches = flat_heatmap.size(0)

        # Patch indices sorted by importance (descending for top patches)
        top_indices = torch.argsort(flat_heatmap, descending=True).cpu().numpy()
        # Patch indices sorted by importance (ascending for bottom patches)
        bottom_indices = torch.argsort(flat_heatmap, descending=False).cpu().numpy()

        grid_h, grid_w = heatmap_grid.shape
        ratios = np.linspace(0.0, 1.0, steps + 1)

        def create_deleted_pixel_values(indices_to_mask: np.ndarray) -> torch.Tensor:
            masked = pixel_values.clone()
            for idx in indices_to_mask:
                row = idx // grid_w
                col = idx % grid_w
                y1, y2 = row * patch_size, (row + 1) * patch_size
                x1, x2 = col * patch_size, (col + 1) * patch_size
                masked[:, :, y1:y2, x1:x2] = 0.0
            return masked

        def create_inserted_pixel_values(indices_to_keep: np.ndarray) -> torch.Tensor:
            masked = torch.zeros_like(pixel_values)
            for idx in indices_to_keep:
                row = idx // grid_w
                col = idx % grid_w
                y1, y2 = row * patch_size, (row + 1) * patch_size
                x1, x2 = col * patch_size, (col + 1) * patch_size
                masked[:, :, y1:y2, x1:x2] = pixel_values[:, :, y1:y2, x1:x2]
            return masked

        deletion_probs = []
        insertion_probs = []
        deletion_bottom_probs = []

        with torch.no_grad():
            for r in ratios:
                k = int(num_patches * r)

                # Deletion Top: Progressively remove top k important patches
                img_deleted = create_deleted_pixel_values(top_indices[:k])
                p_del = torch.softmax(self.model(img_deleted).logits, dim=-1)[0, target_class_idx].item()
                deletion_probs.append(p_del)

                # Deletion Bottom: Progressively remove bottom k least important patches (Control)
                img_bot_deleted = create_deleted_pixel_values(bottom_indices[:k])
                p_bot_del = torch.softmax(self.model(img_bot_deleted).logits, dim=-1)[0, target_class_idx].item()
                deletion_bottom_probs.append(p_bot_del)

                # Insertion Top: Progressively restore top k important patches into neutral mean image
                img_inserted = create_inserted_pixel_values(top_indices[:k])
                p_ins = torch.softmax(self.model(img_inserted).logits, dim=-1)[0, target_class_idx].item()
                insertion_probs.append(p_ins)

        # Compute Area Under the Curve (AUC) using trapezoidal integration compatible with numpy 1.x & 2.x
        trapz_func = getattr(np, "trapezoid", getattr(np, "trapz", None))
        deletion_auc = float(trapz_func(deletion_probs, ratios))
        insertion_auc = float(trapz_func(insertion_probs, ratios))

        # Optionally save publication-quality Deletion/Insertion curve plot
        if save_plot_path:
            fig, ax = plt.subplots(figsize=(7, 5), dpi=200)
            ax.plot(ratios * 100, deletion_probs, "r-o", linewidth=2.5, label=f"Deletion (Top Patches Removed) - AUC: {deletion_auc:.3f}")
            ax.plot(ratios * 100, deletion_bottom_probs, "g--s", linewidth=1.5, label="Control (Bottom Patches Removed)")
            ax.plot(ratios * 100, insertion_probs, "b-^", linewidth=2.5, label=f"Insertion (Top Patches Restored) - AUC: {insertion_auc:.3f}")
            
            ax.set_title("Quantitative Faithfulness: Deletion & Insertion Curves", fontsize=12, fontweight="bold")
            ax.set_xlabel("Percentage of Patches Masked / Restored (%)", fontsize=10)
            ax.set_ylabel("Target Class Probability", fontsize=10)
            ax.set_ylim(-0.02, 1.02)
            ax.grid(True, linestyle="--", alpha=0.6)
            ax.legend(fontsize=9, loc="best")
            
            plt.tight_layout()
            plt.savefig(save_plot_path, bbox_inches="tight")
            plt.close(fig)

        return {
            "original_target_prob": float(orig_target_prob),
            "ratios": ratios.tolist(),
            "deletion_probs": [float(p) for p in deletion_probs],
            "deletion_bottom_probs": [float(p) for p in deletion_bottom_probs],
            "insertion_probs": [float(p) for p in insertion_probs],
            "deletion_auc": deletion_auc,
            "insertion_auc": insertion_auc,
        }

    def weight_randomization_sanity_check(
        self,
        extractor_fn: Any,
        pixel_values: torch.Tensor,
        orig_heatmap_grid: torch.Tensor,
        target_class_idx: int
    ) -> Dict[str, Any]:
        """
        Executes Adebayo et al. (2018) Weight Randomization Sanity Check.
        Thoroughly re-initializes all model parameters (weights, biases, embeddings)
        and measures attribution correlation between trained and randomized models.
        """
        randomized_model = copy.deepcopy(self.model)
        for name, param in randomized_model.named_parameters():
            if param.requires_grad:
                if "weight" in name:
                    nn.init.normal_(param, std=0.02)
                elif "bias" in name:
                    nn.init.zeros_(param)
                else:
                    nn.init.normal_(param, std=0.02)

        rand_logits, _, _, rand_attns, rand_grads = extractor_fn(randomized_model, pixel_values, target_class_idx)
        
        from .methods import GradientAttentionRollout
        grad_rollout = GradientAttentionRollout()
        rand_heatmap = grad_rollout(rand_attns, rand_grads)

        h1 = orig_heatmap_grid.detach().cpu().numpy().flatten()
        h2 = rand_heatmap.detach().cpu().numpy().flatten()
        
        corr = np.corrcoef(h1, h2)[0, 1] if (h1.std() > 1e-6 and h2.std() > 1e-6) else 0.0

        return {
            "correlation_with_randomized_model": float(corr),
            "orig_heatmap_std": float(h1.std()),
            "rand_heatmap_std": float(h2.std()),
            "passed_sanity_check": bool(abs(corr) < 0.5)
        }
