"""
test_vit_explain.py: Comprehensive Unit & Integration Test Suite.
Tests tensor shapes, gradient computation, relevance propagation math, overlay visualizer, and evaluation suite.
"""

import unittest
import numpy as np
import torch
from PIL import Image
from transformers import ViTForImageClassification, ViTImageProcessor

from vit_explain import (
    ViTExtractor,
    GradientAttentionRollout,
    AttentionRollout,
    LastLayerAttention,
    ViTVisualizer,
    ViTEvaluator,
)


class TestViTExplain(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model_name = "google/vit-base-patch16-224"
        cls.processor = ViTImageProcessor.from_pretrained(cls.model_name)
        cls.model = ViTForImageClassification.from_pretrained(
            cls.model_name, attn_implementation="eager"
        )
        cls.model.eval()

        # Dummy synthetic image
        cls.dummy_img = Image.new("RGB", (224, 224), color=(128, 64, 200))
        cls.inputs = cls.processor(images=cls.dummy_img, return_tensors="pt")
        cls.pixel_values = cls.inputs["pixel_values"]

    def test_01_extractor_forward_backward(self):
        extractor = ViTExtractor(self.model)
        logits, cls_idx, score, attentions, gradients = extractor.forward_and_backward(
            self.pixel_values
        )

        self.assertEqual(logits.shape, (1, 1000))
        self.assertIsInstance(cls_idx, int)
        self.assertIsInstance(score, float)
        self.assertEqual(len(attentions), 12)
        self.assertEqual(len(gradients), 12)

        # Check tensor dimensions: (1, 12, 197, 197)
        self.assertEqual(attentions[0].shape, (1, 12, 197, 197))
        self.assertEqual(gradients[0].shape, (1, 12, 197, 197))
        self.assertFalse(torch.isnan(attentions[0]).any())
        self.assertFalse(torch.isnan(gradients[0]).any())

    def test_02_gradient_attention_rollout(self):
        extractor = ViTExtractor(self.model)
        _, _, _, attentions, gradients = extractor.forward_and_backward(self.pixel_values)

        grad_rollout = GradientAttentionRollout()
        heatmap_grid = grad_rollout(attentions, gradients)

        self.assertEqual(heatmap_grid.shape, (14, 14))
        self.assertFalse(torch.isnan(heatmap_grid).any())
        self.assertGreaterEqual(heatmap_grid.min().item(), 0.0)

    def test_03_attention_rollout_and_last_layer(self):
        extractor = ViTExtractor(self.model)
        _, _, _, attentions, _ = extractor.forward_and_backward(self.pixel_values)

        rollout = AttentionRollout()
        h_rollout = rollout(attentions)
        self.assertEqual(h_rollout.shape, (14, 14))

        last_layer = LastLayerAttention()
        h_last = last_layer(attentions)
        self.assertEqual(h_last.shape, (14, 14))

    def test_04_visualizer(self):
        heatmap_grid = torch.rand(14, 14)
        img_np = np.array(self.dummy_img)

        norm_map = ViTVisualizer.normalize_heatmap(heatmap_grid)
        self.assertEqual(norm_map.shape, (14, 14))
        self.assertAlmostEqual(norm_map.min(), 0.0, places=5)
        self.assertAlmostEqual(norm_map.max(), 1.0, places=5)

        overlay_bgr, heat_bgr = ViTVisualizer.overlay_heatmap(img_np, heatmap_grid)
        self.assertEqual(overlay_bgr.shape, (224, 224, 3))
        self.assertEqual(heat_bgr.shape, (224, 224, 3))
        self.assertEqual(overlay_bgr.dtype, np.uint8)

    def test_05_evaluator(self):
        extractor = ViTExtractor(self.model)
        _, cls_idx, _, attentions, gradients = extractor.forward_and_backward(self.pixel_values)
        heatmap_grid = GradientAttentionRollout()(attentions, gradients)

        evaluator = ViTEvaluator(self.model, self.processor)
        res = evaluator.evaluate_deletion_and_insertion(
            pixel_values=self.pixel_values,
            heatmap_grid=heatmap_grid,
            target_class_idx=cls_idx,
            steps=5
        )

        self.assertIn("original_target_prob", res)
        self.assertIn("deletion_auc", res)
        self.assertIn("insertion_auc", res)
        self.assertEqual(len(res["deletion_probs"]), 6)
        self.assertEqual(len(res["insertion_probs"]), 6)


if __name__ == "__main__":
    unittest.main()
