"""
visualizer.py: Utilities for heatmaps processing, colormap overlays, patch grid rendering, and figure generation.
"""

from typing import Tuple, Optional, Union
import numpy as np
import cv2
from PIL import Image
import torch
import matplotlib.pyplot as plt


class ViTVisualizer:
    """
    Utilities for scaling 14x14 ViT patch heatmaps to image resolution,
    applying colormaps, overlaying heatmaps onto images, and saving side-by-side comparison figures.
    """

    @staticmethod
    def normalize_heatmap(
        heatmap: Union[torch.Tensor, np.ndarray],
        percentile_clip: Tuple[float, float] = (1.0, 99.0)
    ) -> np.ndarray:
        """
        Normalizes 2D heatmap tensor/array to [0, 1] interval with optional percentile clipping.
        """
        if isinstance(heatmap, torch.Tensor):
            heatmap = heatmap.detach().cpu().numpy()

        heatmap = heatmap.astype(np.float32)

        if percentile_clip is not None:
            p_min, p_max = np.percentile(heatmap, percentile_clip)
            if p_max > p_min:
                heatmap = np.clip(heatmap, p_min, p_max)

        h_min = heatmap.min()
        h_max = heatmap.max()

        if h_max - h_min > 1e-8:
            normalized = (heatmap - h_min) / (h_max - h_min)
        else:
            normalized = np.zeros_like(heatmap)

        return normalized

    @staticmethod
    def resize_heatmap(
        heatmap: np.ndarray,
        target_size: Tuple[int, int] = (224, 224)
    ) -> np.ndarray:
        """
        Resizes 14x14 grid heatmap to target image resolution (height, width) via cubic interpolation.
        """
        resized = cv2.resize(heatmap, (target_size[1], target_size[0]), interpolation=cv2.INTER_CUBIC)
        resized = np.clip(resized, 0.0, 1.0)
        return resized

    @classmethod
    def overlay_heatmap(
        cls,
        image: Union[Image.Image, np.ndarray, torch.Tensor],
        heatmap_grid: Union[torch.Tensor, np.ndarray],
        alpha: float = 0.5,
        colormap: int = cv2.COLORMAP_JET,
        draw_patch_grid: bool = False
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Overlays heatmap onto original image.

        Args:
            image: PIL Image, (H, W, 3) uint8 numpy array, or (3, H, W) normalized tensor
            heatmap_grid: 14x14 grid of patch attributions
            alpha: Heatmap blend ratio (0.0 = image only, 1.0 = heatmap only)
            colormap: OpenCV colormap constant (e.g. cv2.COLORMAP_JET)
            draw_patch_grid: If True, draws subtle 14x14 patch boundary grid lines.

        Returns:
            overlay_bgr: (H, W, 3) uint8 BGR array of blended image
            heatmap_colored_bgr: (H, W, 3) uint8 BGR array of colormapped heatmap
        """
        if isinstance(image, Image.Image):
            img_rgb = np.array(image.convert("RGB"))
        elif isinstance(image, torch.Tensor):
            img_np = image.detach().cpu().numpy()
            if img_np.ndim == 3 and img_np.shape[0] in [1, 3]:
                img_np = np.transpose(img_np, (1, 2, 0))
            if img_np.max() <= 1.0:
                img_np = (img_np * 255.0).astype(np.uint8)
            img_rgb = img_np.astype(np.uint8)
        else:
            img_rgb = np.array(image, dtype=np.uint8)

        img_h, img_w = img_rgb.shape[:2]

        norm_map = cls.normalize_heatmap(heatmap_grid)
        resized_map = cls.resize_heatmap(norm_map, target_size=(img_h, img_w))

        heatmap_uint8 = (resized_map * 255.0).astype(np.uint8)
        heatmap_colored_bgr = cv2.applyColorMap(heatmap_uint8, colormap)

        img_bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)
        overlay_bgr = cv2.addWeighted(img_bgr, 1.0 - alpha, heatmap_colored_bgr, alpha, 0)

        # Draw subtle 14x14 patch grid lines if requested
        if draw_patch_grid:
            grid_h, grid_w = heatmap_grid.shape
            step_y = img_h / grid_h
            step_x = img_w / grid_w
            grid_color = (255, 255, 255)  # White lines
            
            for i in range(1, grid_h):
                y = int(i * step_y)
                cv2.line(overlay_bgr, (0, y), (img_w, y), grid_color, 1, cv2.LINE_AA)
            for j in range(1, grid_w):
                x = int(j * step_x)
                cv2.line(overlay_bgr, (x, 0), (x, img_h), grid_color, 1, cv2.LINE_AA)

        return overlay_bgr, heatmap_colored_bgr

    @classmethod
    def save_comparison_figure(
        cls,
        image_rgb: np.ndarray,
        heatmap_grid: Union[torch.Tensor, np.ndarray],
        overlay_bgr: np.ndarray,
        save_path: str,
        class_name: str,
        confidence: float,
        method_name: str = "Gradient-weighted Attention Rollout"
    ):
        """
        Saves a publication-quality 3-panel figure:
        [Original Image] | [Method Heatmap Overlay] | [Pure Heatmap]
        with prediction label and confidence score.
        """
        norm_map = cls.normalize_heatmap(heatmap_grid)
        resized_map = cls.resize_heatmap(norm_map, target_size=(image_rgb.shape[0], image_rgb.shape[1]))
        overlay_rgb = cv2.cvtColor(overlay_bgr, cv2.COLOR_BGR2RGB)

        fig, axes = plt.subplots(1, 3, figsize=(15, 5), dpi=200)
        
        # Panel 1: Original Image
        axes[0].imshow(image_rgb)
        axes[0].set_title("Original Input Image", fontsize=12, fontweight="bold")
        axes[0].axis("off")

        # Panel 2: Heatmap Overlay
        axes[1].imshow(overlay_rgb)
        axes[1].set_title(f"{method_name}\nOverlay", fontsize=12, fontweight="bold")
        axes[1].axis("off")

        # Panel 3: Pure Heatmap Map
        im = axes[2].imshow(resized_map, cmap="jet")
        axes[2].set_title("Attribution Heatmap", fontsize=12, fontweight="bold")
        axes[2].axis("off")
        fig.colorbar(im, ax=axes[2], fraction=0.046, pad=0.04)

        plt.suptitle(
            f"Prediction: {class_name} | Confidence: {confidence*100:.2f}%",
            fontsize=14,
            fontweight="bold",
            y=0.98
        )
        plt.tight_layout()
        plt.savefig(save_path, bbox_inches="tight")
        plt.close(fig)
