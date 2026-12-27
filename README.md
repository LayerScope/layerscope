# LayerScope

Analysis library for studying how input perturbations change neural representations, paired with the interactive LayerScope web front end in `dist/`.

Every reported statistic can be reproduced locally in Python with no browser or hosted service required, while single-pair exports remain directly readable by the existing LayerScope website (`/import/`).

## Installation

Install locally in editable mode from the repository root (Python ≥ 3.10, PyTorch ≥ 2.0, NumPy ≥ 1.24):

```sh
python -m pip install -e ".[dev]"
```

Or with `uv`:

```sh
uv venv .venv --python 3.12
uv pip install --python .venv/bin/python -e ".[dev]"
```

Optional examples for `torchvision` and `timm` models:

```sh
python -m pip install -e ".[examples]"
```

> The standalone downloadable script [dist/layerscope.py](dist/layerscope.py) remains usable on its own without installing the package. Because the installable package uses the `src/layerscope/` layout, `dist/layerscope.py` does not shadow `import layerscope`.

## Quickstart

### 1. Single-pair comparison and website export

```python
import layerscope as ls

model.eval()
sites = ls.preset_layers(model)  # or inspect with ls.inspect_layers(model, clean)

run = ls.compare(
    model,
    clean,
    perturbed,
    layers=sites,
    preprocess=normalize,
    name="My Model",
    method="PGD · ε = 4/255",
    thumbnails=True,
    maps=True,
)
run.export_json("run.json")  # Open on the existing Layers page (/import/)
print(run.ratio("l2"))       # Last-to-first ratio naming both endpoints
```

A drop-in compatibility wrapper `ls.export_pair(...)` matching `dist/layerscope.py` is also provided.

### 2. Paired dataset evaluation

```python
import layerscope as ls

study = ls.evaluate(
    model,
    batches,  # Iterable of ls.PairedBatch(sample_ids, clean, conditions={...}, labels=...)
    layers=sites,
    preprocess=normalize,
    model_name="Digits CNN",
    input_space="pixel",
)
study.save("artifacts/my_study")  # Writes measurements.csv + manifest.json

# Reload later without rerunning the model:
reloaded = ls.StudyResult.from_csv(
    "artifacts/my_study/measurements.csv",
    manifest_path="artifacts/my_study/manifest.json",
)
print(reloaded.paired_table("pgd", "random", metric="linf", include_diff=True))
print(reloaded.outcomes())
```

### 3. Static vector figures, notebooks, and offline HTML (Milestone 2)

All figures use the shared LayerScope web rendering module ([dist/charts.js](dist/charts.js) / packaged `layerscope._assets.charts.js`) and can be reproduced directly from saved CSV/manifest/JSON files without rerunning any model:

```python
import layerscope as ls

study = ls.StudyResult.from_csv(
    "artifacts/digits_reference/measurements.csv",
    manifest_path="artifacts/digits_reference/manifest.json",
)

# Static vector plots (.svg, .html, .json spec, or .pdf with cairosvg/rsvg-convert)
study.plot_layers(metric="linf", conditions=["pgd", "random"]).save("layers_linf.svg")
study.plot_paired_diff("pgd", "random", metric="linf", n_bootstrap=1000, seed=76).save("paired_diff.svg")
study.plot_outcomes().save("outcomes.svg")

# Self-contained offline interactive HTML report (zero external requests)
study.to_html("study_report.html", default_metric="linf")

# Single-pair figure directly from a saved v1 run.json
ls.plot_single_pair("dist/examples/vit-china-pgd.json", metric="l2").save("vit_china_l2.svg")
```

In Jupyter notebooks, `Figure` and `ComparisonRun` implement `_repr_svg_()`, while `StudyResult` and `StudyReport` (`study.to_report()`) implement `_repr_html_()`.

You can also regenerate all figures from saved results via CLI (no model loaded):

```sh
.venv/bin/python -m layerscope.figures \
    --csv artifacts/digits_reference/measurements.csv \
    --manifest artifacts/digits_reference/manifest.json \
    --out-dir artifacts/digits_figures \
    --metric linf --bootstrap 1000
```

Or run the worked Digits figure script:

```sh
.venv/bin/python examples/reproduce_figures.py \
    --csv artifacts/digits_reference/measurements.csv \
    --manifest artifacts/digits_reference/manifest.json \
    --run-json artifacts/digits_reference/sample_001_pgd_run.json \
    --out-dir artifacts/digits_figures
```

### 4. Optional torchvision and timm examples

- [examples/torchvision_example.py](examples/torchvision_example.py): ResNet-50 and ViT-B/16 using `inspect_layers`, `preset_layers`, `compare`, and `evaluate`.
- [examples/timm_example.py](examples/timm_example.py): `timm` models with automatic data-config normalization and site presets.

### 5. Local web front end & Study Comparison page (Milestone 3)

The existing static website in `dist/` (all 10 original routes) is preserved unchanged, and now includes a dedicated **Compare** page (`/compare/`) powered by the shared [dist/charts.js](dist/charts.js) renderer and [dist/compare.js](dist/compare.js):

```sh
.venv/bin/python -m http.server 8000 --bind 127.0.0.1 --directory dist
```

Open `http://127.0.0.1:8000/compare/` to:
- Explore the bundled 360-image Digits CNN study ([dist/examples/digits-study.json](dist/examples/digits-study.json)) or import your own study files directly in the browser (either tidy `measurements.csv` from `study.to_csv(...)` or versioned study JSON from `study.export_study_json("study.json")`).
- Switch models/studies, metrics (`ℓ∞`, `ℓ₂`, `RMS`), scales (`Linear`, `Log`), paired conditions, outcome strata (e.g., the 116 clean-correct PGD stayed-correct cases), and ground-truth classes.
- Click any individual example to open an inline per-sample paired inspector right inside Compare, or jump straight into live **Layers** (`/`), **Neurons** (`/neurons/`), or **Output trace** (`/trace/`) with a one-click **← Back to Compare** banner that preserves all aggregate filters and state.

### 6. Neuron analysis: rankings, ReLU switching, spatial maps & concentration (Milestone 4)

Compute unit and channel rankings, ReLU gate switch rates (`0 ↔ >0`), full-resolution `[H, W]` spatial maps, and concentration curves (`k80`, effective units $N_{\mathrm{eff}}$, Gini index) on full activation tensors:

```python
import layerscope as ls

neurons = ls.evaluate_neurons(model, batches, layers=sites, top_k=10)
neurons.save("artifacts/digits_neurons")  # Writes neuron_measurements.csv + neuron_summary.json

neurons.plot_concentration("dense", conditions=["pgd", "random"]).save("concentration_dense.svg")
neurons.plot_channel_ranking("conv3", condition="pgd").save("ranking_conv3.svg")
neurons.plot_switch_rates(conditions=["pgd", "random"], nonnegative_only=True).save("switch_rates.svg")
neurons.plot_spatial_map("conv2", conditions=["pgd", "random"], map_kind="l2").save("spatial_conv2.svg")
```

Run the worked 360-image Digits CNN neuron analysis script:

```sh
.venv/bin/python examples/reproduce_neurons.py --out-dir artifacts/digits_neurons
```

The live `/neurons/` page also includes an interactive **Dominance, gate switching & spatial breakdown** panel powered by [dist/neuron_analysis.js](dist/neuron_analysis.js) and the shared [dist/charts.js](dist/charts.js) renderer.

### 7. Conservation-checked path attribution (Milestone 5)

Trace exact signed flow contributions through tested PyTorch FX computation graphs (including residual skip connections and multi-branch concatenations) with automatic conservation checks at every complete $s$-$t$ graph cut:

```python
import layerscope as ls

report, _ = ls.check_attribution_support(model)  # Inspect supported vs. unsupported ops
attr = ls.attribute_paths(model, clean, perturbed, target_class=5)
assert attr.all_cuts_conserved
print(attr.logit_delta, attr.max_cut_abs_error, attr.strongest_path)
attr.plot_cuts().save("cut_conservation.svg")
attr.export_json("attribution.json")
```

- **Supported operations**: `Linear`, `Conv2d`, `BatchNorm1d`/`BatchNorm2d` (eval), `LayerNorm`, `MultiheadAttention`, `TransformerEncoderLayer`, `TransformerEncoder`, `softmax`, `scaled_dot_product_attention`, `ReLU`, `LeakyReLU`, `GELU`, `SiLU`, `Sigmoid`, `Tanh`, `ELU`, `Identity`, `Dropout` (eval), `MaxPool2d` (exact linear-segment winner shares), `AvgPool2d`, `AdaptiveAvgPool2d`, `Flatten`/`reshape`/`view`/`permute`/`transpose`, residual `add`/`sub`/`neg`, `mul`/`div`, `matmul`/`bmm`, `torch.cat`, `mean`, `sum`.
- **Attribution rules**: affine/pooling/shape ops use exact linear weights; single-input activations use exact secant slopes $(f(u') - f(u)) / (u' - u)$; `MaxPool2d` uses exact straight-line segment winner shares; `mul`/`matmul`/`bmm` use the exact bilinear midpoint identity $\frac{b+b'}{2}\Delta a + \frac{a+a'}{2}\Delta b$; smooth multi-input ops (`LayerNorm`, `softmax`, `MultiheadAttention`, `div`) use 16-point Gauss-Legendre path integration along $(1-t)u + t u'$; `TransformerEncoderLayer` combines path integration on attention/norm with exact secant slopes on the FFN activation.
- Custom unregistered modules or data-dependent Python control flow that cannot be symbolically traced raise `UnsupportedOperationError` with a structured `GraphSupportReport`.

Run the worked example (Digits CNN parity with `dist/trace.js`, residual skip-connection DAG, and unsupported Transformer report):

```sh
.venv/bin/python examples/reproduce_attribution.py --out-dir artifacts/digits_attribution
```

## Reproducing the Digits CNN reference study

Reproduce the full 360-image Digits CNN baseline (PGD vs. seeded random-sign at ε = 0.125 using the fixed paired inputs from `dist/network.js` and weights from `dist/model.js`), verify numerical parity against [layerscope_digits_baseline.csv](layerscope_digits_baseline.csv), export sample #001 (dataset ID 203) as a browser-compatible `run.json`, and regenerate the paired summary table from saved CSV measurements:

```sh
.venv/bin/python examples/reproduce_digits.py --out-dir artifacts/digits_reference
```

### Verified numerical parity

Measured across all 720 `(sample_id, condition)` pairs and 10,080 per-site distance checks (`input`, `conv1`, `conv2`, `maxpool`, `conv3`, `dense`, `logits` × `{l2, linf}`):

- **PyTorch `float32`** vs. Node.js reference CSV: `0 / 720` prediction mismatches, max abs diff `1.75e-5`, max rel diff `8.07e-6` (passes `rtol=1e-4, atol=1e-5`).
- **PyTorch `float64`** vs. Node.js reference CSV: `0 / 720` prediction mismatches, max abs diff `3.55e-14`, max rel diff `1.73e-14`.
- Regenerated paired ℓ∞ summary matches every entry of the handoff reference table (median paired logit ℓ∞ difference `5.081`; `354` clean-correct images, `238` PGD errors, `3` random errors, and `116 / 116` PGD stayed-correct cases with larger logit ℓ∞ change than random noise).

## Running the test suite

Run both the Python and JavaScript test suites from the repository root:

```sh
.venv/bin/pytest -v
node tests/trace.cjs
```

### What is tested

- **Identical inputs**: zero distances at every site, `None` / excluded zero-denominator amplification ratios reported explicitly in `ratios()` and `manifest.json`, valid v1 JSON import.
- **Repeated modules**: reused `nn.Module` calls tracked with `invocation_index`, `execution_order`, and `#2`, `#3` suffixes.
- **Mismatched call sequences**: dynamic branches producing different module invocation sequences between clean and perturbed passes raise `ValueError`.
- **Hook cleanup**: forward hooks are guaranteed to be removed in `finally` blocks on model, preprocess, selector, or pairing errors (verified via `_forward_hooks`).
- **Batch-size invariance**: variable final batch sizes (`batch_size` 1, 7, 13 on 17 samples) produce identical per-sample distances and predictions on both CNN and transformer models.
- **Labeled and unlabeled evaluation**: separate denominators for flips among all pairs vs. errors among clean-correct samples; unlabeled evaluation reports flips only and omits error rates.
- **Pairing validation**: rejects missing conditions across batches, duplicate `(sample_id, condition, replicate)` keys, shape mismatches, mixed labeled/unlabeled batches, and training-mode models.
- **Replicates and paired bootstrap**: within-image replicate aggregation before cross-image summarization, and deterministic paired bootstrap confidence intervals resampling image IDs together across conditions.
- **Architectures**: small CNN (`SmallCNN`), browser `DigitsCNN`, and transformer-style model (`TinyTransformer`) with custom dict outputs via `logits_selector` and `SiteSpec`.
- **Site importer validation**: Python v1 JSON exports are validated directly through the website's actual `dist/records.js` `validate()` function under Node.js, and `ls.export_pair` is checked against standalone `dist/layerscope.py`.
- **End-to-end Digits CNN parity**: full 360-image float32 and float64 parity against `layerscope_digits_baseline.csv` plus CSV reload round-trip.

## Scientific definitions and current limitations

- **Measurement definitions**: At each site, $\Delta = a(x') - a(x)$ is evaluated on full tensors in `float64` excluding the batch dimension: $\ell_2 = \|\Delta\|_2$, $\ell_\infty = \max |\Delta|$, $\mathrm{RMS} = \|\Delta\|_2 / \sqrt{N}$. Activation previews in v1 JSON exports are computed *after* full-tensor norms and are never used to derive distances or neuron paths.
- **Site traces vs. full computation graphs**: Captured hook sequences record execution order and invocation counts, not full residual/skip graph topology. Conservation-checked path attribution for general PyTorch graphs is deferred to Milestone 4.
- **Unsupported / out-of-scope operations in Milestone 1**:
  - In-place tensor mutations inside hooked modules that overwrite inputs/outputs before hook reads can distort activations (standard PyTorch forward-hook limitation; prefer out-of-place ops or hook post-mutation modules).
  - Non-batch-first tensors (e.g., `[seq_len, batch, dim]` without a custom `output_selector` that transposes to batch-first).
  - Dynamic control flow where clean and perturbed passes execute different module sequences (explicitly rejected rather than silently aligned).
  - Variable spatial shapes across clean and perturbed passes of the same sample (explicitly rejected).
  - Study-level CSV/manifest files are stored separately from single-pair v1 `run.json` files until the versioned study importer is added in Milestone 2.
