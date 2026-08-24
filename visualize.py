"""
visualize.py: Command-line interface and main entry point for ViT Model Visualization & Interpretability.

Usage examples:
    python visualize.py --image sample_images/dog.jpg
    python visualize.py --image sample_images/cats.png --method all --validate
    python visualize.py --image sample_images/cats.png --draw-grid --validate
"""

import os
import json
import argparse
import numpy as np
from PIL import Image
import torch
from transformers import ViTForImageClassification, ViTImageProcessor

from vit_explain import (
    ViTExtractor,
    GradientAttentionRollout,
    AttentionRollout,
    LastLayerAttention,
    ViTVisualizer,
    ViTEvaluator,
)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Vision Transformer (ViT) Model Interpretability & Visualization CLI"
    )
    parser.add_argument(
        "--image",
        type=str,
        default="sample_images/cats.png",
        help="Path to input RGB image file."
    )
    parser.add_argument(
        "--model-name",
        type=str,
        default="google/vit-base-patch16-224",
        help="Pretrained Hugging Face ViT model identifier."
    )
    parser.add_argument(
        "--class-idx",
        type=int,
        default=None,
        help="Target class index to explain. Defaults to top-1 predicted class."
    )
    parser.add_argument(
        "--method",
        type=str,
        choices=["grad_rollout", "rollout", "last_layer", "all"],
        default="grad_rollout",
        help="Visualization algorithm to execute."
    )
    parser.add_argument(
        "--alpha",
        type=float,
        default=0.5,
        help="Heatmap overlay opacity blend factor [0.0 - 1.0]."
    )
    parser.add_argument(
        "--draw-grid",
        action="store_true",
        help="Draw 14x14 patch boundary grid outline on overlay."
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="outputs",
        help="Directory where output visualization images and validation curves will be saved."
    )
    parser.add_argument(
        "--validate",
        action="store_true",
        help="Execute quantitative validation suite (Deletion AUC, Insertion AUC & Weight Randomization test)."
    )
    return parser.parse_args()


def main():
    args = parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    if not os.path.exists(args.image):
        raise FileNotFoundError(f"Input image file not found: {args.image}")

    print(f"Loading pretrained ViT model: {args.model_name}...")
    processor = ViTImageProcessor.from_pretrained(args.model_name)
    model = ViTForImageClassification.from_pretrained(args.model_name, attn_implementation="eager")
    model.eval()

    # Load and preprocess image
    orig_img = Image.open(args.image).convert("RGB")
    inputs = processor(images=orig_img, return_tensors="pt")
    pixel_values = inputs["pixel_values"]

    # Initialize Extractor
    extractor = ViTExtractor(model)
    logits, target_idx, target_score, attentions, gradients = extractor.forward_and_backward(
        pixel_values=pixel_values,
        target_class_idx=args.class_idx
    )

    probs = torch.softmax(logits, dim=-1)
    confidence = probs[0, target_idx].item()
    class_label = model.config.id2label[target_idx]

    print("\n" + "=" * 65)
    print("MODEL PREDICTION & EXPLANATION TARGET")
    print("=" * 65)
    print(f"Image File      : {args.image}")
    print(f"Target Class ID : {target_idx}")
    print(f"Class Label     : {class_label}")
    print(f"Logit Score     : {target_score:.4f}")
    print(f"Confidence      : {confidence * 100:.2f}%")
    print("=" * 65 + "\n")

    img_rgb = np.array(orig_img)
    base_name = os.path.splitext(os.path.basename(args.image))[0]

    methods_to_run = []
    if args.method == "all":
        methods_to_run = ["grad_rollout", "rollout", "last_layer"]
    else:
        methods_to_run = [args.method]

    generated_heatmaps = {}

    for m_name in methods_to_run:
        print(f"Executing interpretability method: {m_name}...")
        if m_name == "grad_rollout":
            method_obj = GradientAttentionRollout()
            heatmap_grid = method_obj(attentions, gradients)
            title_str = "Gradient-weighted Attention Rollout"
        elif m_name == "rollout":
            method_obj = AttentionRollout()
            heatmap_grid = method_obj(attentions)
            title_str = "Attention Rollout (Class-Agnostic)"
        elif m_name == "last_layer":
            method_obj = LastLayerAttention()
            heatmap_grid = method_obj(attentions)
            title_str = "Last-Layer Attention"

        generated_heatmaps[m_name] = heatmap_grid

        # Generate overlay
        overlay_bgr, heat_bgr = ViTVisualizer.overlay_heatmap(
            image=img_rgb,
            heatmap_grid=heatmap_grid,
            alpha=args.alpha,
            draw_patch_grid=args.draw_grid
        )

        save_path = os.path.join(args.output_dir, f"{base_name}_{m_name}_explanation.png")
        ViTVisualizer.save_comparison_figure(
            image_rgb=img_rgb,
            heatmap_grid=heatmap_grid,
            overlay_bgr=overlay_bgr,
            save_path=save_path,
            class_name=class_label,
            confidence=confidence,
            method_name=title_str
        )
        print(f"Saved visualization to: {save_path}")

    # Quantitative Validation
    if args.validate or "grad_rollout" in generated_heatmaps:
        target_heatmap = generated_heatmaps.get("grad_rollout", list(generated_heatmaps.values())[0])
        print("\n" + "=" * 65)
        print("QUANTITATIVE VALIDATION SUITE (DELETION & INSERTION AUC)")
        print("=" * 65)

        evaluator = ViTEvaluator(model, processor)
        
        curve_plot_path = os.path.join(args.output_dir, f"{base_name}_deletion_insertion_curves.png")
        eval_res = evaluator.evaluate_deletion_and_insertion(
            pixel_values=pixel_values,
            heatmap_grid=target_heatmap,
            target_class_idx=target_idx,
            steps=10,
            save_plot_path=curve_plot_path
        )

        print(f"\n[1] Deletion & Insertion Metrics for '{class_label}':")
        print(f"    • Original Target Class Probability : {eval_res['original_target_prob']*100:.2f}%")
        print(f"    • Deletion AUC (Lower is better)   : {eval_res['deletion_auc']:.4f}")
        print(f"    • Insertion AUC (Higher is better)  : {eval_res['insertion_auc']:.4f}")
        print(f"    • Saved Faithfulness Curve Plot    : {curve_plot_path}")

        print("\n[2] Weight Randomization Sanity Check (Adebayo et al. 2018):")
        sanity_res = evaluator.weight_randomization_sanity_check(
            extractor_fn=lambda m, px, c: ViTExtractor(m).forward_and_backward(px, c),
            pixel_values=pixel_values,
            orig_heatmap_grid=target_heatmap,
            target_class_idx=target_idx
        )

        corr = sanity_res["correlation_with_randomized_model"]
        passed = sanity_res["passed_sanity_check"]
        print(f"    • Heatmap Correlation with Randomized Model: {corr:.4f}")
        print(f"    • Sanity Check Result: {'PASSED (Attribution depends on learned weights)' if passed else 'FAILED'}")

        # Save JSON validation metrics
        json_path = os.path.join(args.output_dir, f"{base_name}_validation_results.json")
        val_summary = {
            "image": args.image,
            "target_class_id": target_idx,
            "class_label": class_label,
            "original_confidence": eval_res["original_target_prob"],
            "deletion_auc": eval_res["deletion_auc"],
            "insertion_auc": eval_res["insertion_auc"],
            "randomized_model_correlation": corr,
            "sanity_check_passed": passed
        }
        with open(json_path, "w") as f:
            json.dump(val_summary, f, indent=2)
        print(f"    • Saved JSON Validation Results     : {json_path}")
        print("=" * 65 + "\n")


if __name__ == "__main__":
    main()
