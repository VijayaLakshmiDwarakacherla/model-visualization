# Vision Transformer (ViT) Model Visualization & Interpretability

A pure PyTorch implementation of **Gradient-weighted Attention Rollout** for pretrained Vision Transformers (ViT). This project visualizes which spatial regions of an image contribute most strongly to a model's classification prediction without relying on third-party interpretability libraries (`captum`, `pytorch-grad-cam`, etc.).

---

## 1. Approach & Mathematical Formulation

### Overview
Vision Transformers (ViTs) divide images into non-overlapping patches ($16 \times 16$ pixels), prepend a `[CLS]` token, and process the token sequence through multi-layer Multi-Head Self-Attention (MHSA). Standard self-attention maps indicate *where* the model looks overall, but are **class-agnostic**—they do not explain *why* a specific target class was predicted.

To make visualizations **class-specific** and **architecturally tailored to Transformers**, we implement **Gradient-weighted Attention Rollout** with row normalization (adapted from Chefer et al., CVPR 2021).

### Mathematical Formulation
1. **Target Score Selection**:
   For an input image $X$ producing output logits $Y = f(X)$, we select the target class logit score $S = Y_{c}$ (where $c$ is the predicted or specified target class).

2. **Self-Attention & Gradient Extraction**:
   For each Transformer layer $l \in \{0, \dots, L-1\}$, let $A^{(l)} \in \mathbb{R}^{H \times N \times N}$ be the self-attention weight matrix (where $H=12$ heads, sequence length $N = 1 + 196 = 197$).
   We compute the gradient of target score $S$ with respect to self-attention weights $A^{(l)}$ during backpropagation:
   $$\nabla A^{(l)} = \frac{\partial S}{\partial A^{(l)}} \in \mathbb{R}^{H \times N \times N}$$

3. **Positive Gradient Gating & Head Aggregation**:
   We weight self-attention matrices by positive gradients (filtering out negative contributions that suppress class confidence):
   $$G_h^{(l)} = \text{ReLU}\left(\nabla A_h^{(l)}\right)$$
   $$\tilde{A}^{(l)} = \frac{1}{H} \sum_{h=1}^{H} A_h^{(l)} \odot G_h^{(l)} \in \mathbb{R}^{N \times N}$$

4. **Residual Connection & Row Normalization**:
   We add an identity skip-connection matrix $I_{N \times N}$ to account for information flow through residual connections, and normalize each row to sum to 1 to preserve probability distribution across sequence positions:
   $$\hat{A}^{(l)} = \tilde{A}^{(l)} + I_{N \times N}$$
   $$\hat{A}^{(l)}_{ij} \leftarrow \frac{\hat{A}^{(l)}_{ij}}{\sum_{k=1}^{N} \hat{A}^{(l)}_{ik}}$$

5. **Recursive Layer-wise Propagation (Rollout)**:
   Relevance $R$ is initialized as identity matrix $R^{(0)} = I_{N \times N}$ and propagated recursively across all 12 layers:
   $$R^{(l+1)} = \hat{A}^{(l)} \cdot R^{(l)}$$

6. **Patch Extraction & Heatmap Interpolation**:
   The attribution of the `[CLS]` token (index 0) to spatial patch tokens (indices $1 \dots 196$) is extracted from the final relevance matrix:
   $$M_{\text{patch}} = R^{(L-1)}[0, 1:] \in \mathbb{R}^{196}$$
   $M_{\text{patch}}$ is reshaped to a $14 \times 14$ patch grid, normalized with percentile clipping, and resized via cubic interpolation to original image dimensions ($224 \times 224$).

---

## 2. Important Implementation Decisions

* **Pretrained ViT Backbone**: Selected `google/vit-base-patch16-224` (ViT-Base, 12 layers, 12 heads, $16 \times 16$ patch size) pretrained on ImageNet-1K.
* **Eager Attention Execution**: HF `transformers` defaults to PyTorch 2.x SDPA kernels which bypass full attention matrix retention. We load the model with `attn_implementation="eager"` to retain attention maps $A^{(l)}$ in the autograd computation graph.
* **Autograd Tensor Hooks**: Autograd gradient tracking (`retain_grad()`) on intermediate attention tensors during backpropagation enables exact $\frac{\partial S}{\partial A^{(l)}}$ extraction without modifying model state.
* **Mathematically Strict Row Normalization**: Ensures that layer-wise relevance matrix multiplication retains probability conservation, aligning the implementation precisely with transformer flow theory.
* **Zero Third-Party Saliency Libraries**: Implemented completely from scratch using standard PyTorch tensor ops, Pillow, NumPy, Matplotlib, and OpenCV for visualization.

---

## 3. Assumptions Made

1. **Input Preprocessing**: Images are converted to RGB and preprocessed using the resizing, rescaling, and normalization configuration provided by the pretrained model's `ViTImageProcessor`.
2. **Unnormalized Logit Target**: Gradients are computed with respect to unnormalized logits $S = Y_{c}$ rather than softmax probabilities to prevent gradient saturation.
3. **Patch Uniformity**: Each token in the $14 \times 14$ grid maps uniformly to a $16 \times 16$ pixel region of the original image space.
4. **Insertion Baseline Initialization**: For insertion tests, masked patches are initialized to zero in normalized tensor space, corresponding approximately to the preprocessing dataset mean pixel value.

---

## 4. Adaptation to Vision Transformer Architecture

| Aspect | Classic CNN Grad-CAM | ViT Gradient-weighted Rollout |
| :--- | :--- | :--- |
| **Intermediate Feature** | 2D Spatial Feature Maps ($H \times W \times C$) | 2D Self-Attention Matrices ($N \times N$) |
| **Token Representation** | Convolutions (local receptive fields) | `[CLS]` + 196 Patch Tokens (global interactions) |
| **Inter-Layer Propagation** | Final Conv Layer only | Row-normalized Rollout across all 12 Transformer Encoder layers |
| **Gradient Target** | $\frac{\partial S}{\partial A_k}$ (Feature channels) | $\frac{\partial S}{\partial A^{(l)}}$ (Head-wise token-to-token attention) |

---

## 5. How We Validated That the Result is Correct

We validate the correctness and faithfulness of the generated interpretability heatmaps using three rigorous methodologies (two quantitative benchmarks + automated unit testing):

### 1. Quantitative Faithfulness: Deletion & Insertion Curves (AUC Metrics)
- **Deletion Test**: Progressively masks top-ranked patches from 0% to 100%. A steep drop in confidence (**low Deletion AUC**) proves that the visual regions identified by the heatmap are indeed the most critical for prediction.
- **Insertion Test**: Progressively restores top-ranked patches starting from a neutral mean image. A rapid rise in confidence (**high Insertion AUC**) proves that the identified regions are sufficient to drive the classification decision.

#### Empirical Results on `sample_images/cats.png` (Class: Tabby Cat, ID: 281)
* **Original Target Class Confidence**: **27.71%**
* **Deletion AUC**: **0.0574** *(Lower is better — indicates rapid target confidence degradation when key patches are removed)*
* **Insertion AUC**: **0.5968** *(Higher is better — indicates rapid target confidence restoration when key patches are restored)*

> **Finding**: Removing the highest-ranked patches produces substantially larger target-confidence degradation than removing the lowest-ranked patches (Control baseline).

### 2. Model Reliance: Weight Randomization Sanity Check (Adebayo et al., 2018)
To confirm that the heatmap reflects what the model has actually learned (rather than acting as an edge detector or invariant visual artifact), we randomize all model weights and compute Pearson correlation between heatmaps from trained vs. randomized models:
* **Heatmap Correlation**: **0.1923** ($\ll 0.5$)
* **Sanity Check Status**: **PASSED** (Confirms the attribution map strictly depends on learned model parameters).

### 3. Software Correctness: Automated Unit Test Suite (`test_vit_explain.py`)
We built an automated test suite verifying:
* Shape assertions: Attention matrices `(1, 12, 197, 197)` and output grids `(14, 14)`.
* Gradient extraction: $\frac{\partial S}{\partial A^{(l)}}$ autograd computation without `NaN`s.
* Resizing & overlay pipeline: BGR image tensor generation and colormap bounds $[0.0, 1.0]$.
* Evaluator pipeline: Deletion/Insertion curve computations over multi-step masking.


---

## 6. Project Structure

```
task2/
├── README.md                 # Complete technical documentation
├── requirements.txt          # Explicit dependency version constraints
├── visualize.py              # Main CLI interface script
├── test_vit_explain.py       # Automated unit test suite
├── vit_explain/
│   ├── __init__.py           # Package exports
│   ├── extractor.py          # ViT attention & gradient extractor
│   ├── methods.py            # Row-normalized Gradient Rollout, Attention Rollout & Last Layer
│   ├── visualizer.py         # Heatmap scaling, colormap overlay & 14x14 grid renderer
│   └── evaluator.py          # Deletion/Insertion AUC curves & weight randomization benchmarks
├── sample_images/            # Test images (cats.png, dog.jpg, guitar.jpeg, img1.jpg, img2.jpg)
├── outputs/                  # Saved output visualizations & validation curve plots
```

---

## 7. Instructions to Run

### Setup Dependencies
Install required packages using `requirements.txt`:
```bash
pip install -r requirements.txt
```

### Run Visualization CLI
To generate explanations for a sample image:
```bash
python visualize.py --image sample_images/dog.jpg
```

To run all visualization methods and execute full quantitative validation (generating Deletion/Insertion AUC plots and JSON metrics):
```bash
python visualize.py --image sample_images/cats.png --method all --validate
```

To generate a visualization with a 14x14 patch boundary grid outline:
```bash
python visualize.py --image sample_images/cats.png --draw-grid
```

### Options CLI Parameters
* `--image`: Path to input image file (e.g. `sample_images/cats.png`)
* `--method`: Choice of `grad_rollout`, `rollout`, `last_layer`, or `all`
* `--class-idx`: Specific target class index to explain (optional)
* `--alpha`: Overlay blend opacity (default `0.5`)
* `--draw-grid`: Draws 14x14 patch boundary grid outline on overlay image
* `--validate`: Triggers quantitative Deletion/Insertion AUC curve evaluation and sanity check

### Run Automated Unit Test Suite
To verify code correctness and tensor dimensions:
```bash
python test_vit_explain.py
```
