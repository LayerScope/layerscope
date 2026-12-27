# Reproducing the LayerScope Paper Results

This folder contains the reproducible code and summary artifacts for *LayerScope: Tracing Adversarial Perturbations from Input to Output*.

## Environment

Core dependencies (`layerscope`, `torch >= 2.0`, `numpy >= 1.24`) run the Digits CNN workflow. The Imagenette (`ResNet-18`, `ViT-B/16`) and figure scripts additionally require `torchvision`, `pillow`, and `matplotlib`:

```sh
pip install "layerscope[examples]" matplotlib
```

Node.js (v18+) is required only when regenerating the browser Digits reference inputs from `dist/network.js` or running the JavaScript parity tests (`node tests/trace.cjs`, `node tests/compare_study.cjs`).

## 1. Fast Digits CNN Reproduction (~5 seconds, no downloads)

Reproduces the 360-image Digits CNN paired study (PGD vs. matched-$\ell_\infty$ random sign at $\varepsilon = 0.125$, 12 clean-start PGD steps of size $\varepsilon/4$, true labels, deterministic seed `76` for 2,000 paired bootstrap resamples):

```sh
python examples/reproduce_digits.py --dtype float64 --bootstrap 2000 --seed 76 --out-dir artifacts/digits_reference
```

## 2. Full Paper Study (Digits + Pretrained ResNet-18 & ViT-B/16 on Imagenette)

### One-time asset download
Downloads the `torchvision.datasets.Imagenette` (`split="val"`, `size="320px"`) dataset and caches `ResNet18_Weights.IMAGENET1K_V1` and `ViT_B_16_Weights.IMAGENET1K_V1` under `paper/data/` (git-ignored):

```sh
python paper/download_assets.py
```

### Run full paired studies + unit concentration + worked path attributions
Protocol details recorded in `paper/results/summary.json`:
- **Imagenette subset:** Deterministic first 10 validation images per class (`N = 100` balanced images across 10 classes), mapped to native ImageNet-1k class indices (`0, 217, 482, 491, 497, 566, 569, 571, 574, 701`).
- **Transforms:** `Resize(256)`, `CenterCrop(224)`, pixel tensors in `[0, 1]`; standard ImageNet RGB normalization applied inside `preprocess` (`input_space="pixel"`).
- **Budgets & attacks:** $\varepsilon \in \{2/255, 4/255, 8/255\}$; 10-step clean-start $\ell_\infty$ PGD (step size $\varepsilon/4$, cross-entropy on true labels `y_true` including clean-incorrect samples, clipped to `[0, 1]`) vs. 3 independent Rademacher $\pm\varepsilon$ random-sign draws (`seed = 1000 + round(255*eps)*100 + s`, `s in {0, 1, 2}`).
- **Aggregation & bootstrap:** Within-image median across the 3 random draws before across-image paired differences; 2,000 image-clustered bootstrap resamples (`seed=76`, `numpy.quantile` linear percentiles, sorted sample IDs).
- **Attribution target policy:** Perturbed pass top-1 predicted class (`argmax`), evaluated on both clean and perturbed passes.

```sh
python paper/run_experiments.py
```

## 3. Broad Cut-Conservation & Quadrature Convergence Audit

Audits prefix-cut conservation (`abs_error <= atol + rtol * |delta_z|`, `atol = rtol = 1e-9`) across fixed pre-selected denominators:
- All **720 Digits CNN pairs** (`7,920` prefix cuts)
- **60 pretrained ResNet-18 pairs** (10 balanced classes x 3 budgets x 2 conditions = `4,140` prefix cuts)
- **30 pretrained ViT-B/16 pairs** (5 balanced even classes x 3 budgets x 2 conditions = `4,680` prefix cuts)
- **Gauss-Legendre quadrature convergence** comparing `8`, `16`, and `32` quadrature points on pretrained ViT-B/16 (`eps = 4/255` and `8/255`)

```sh
python paper/audit_conservation.py
python paper/audit_vit_quadrature.py
```

Outputs `paper/results/conservation_audit.csv`, `paper/results/conservation_audit_summary.json`, `paper/results/vit_quadrature_audit.csv`, and `paper/results/vit_quadrature_audit.json` (comparing fixed 16-pt, fixed 32-pt, and adaptive 16->32->64 Gauss-Legendre quadrature across all 30 ViT-B/16 pairs plus 64-pt reference convergence).

## 4. Regenerate Figures From Saved Measurements (no model execution)

```sh
python paper/generate_figures.py
```

Writes vector PDFs and PNG previews into `paper/figures/` directly from `paper/results/summary.json` and `paper/results/conservation_audit_summary.json`.
