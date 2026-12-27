# LayerScope

**Trace adversarial perturbations from input to output.** LayerScope is a PyTorch library and interactive viewer for comparing how a neural network processes an original input and a perturbed copy.

[**Open the live demo**](https://layerscope.github.io/) · [Compare 360 images](https://layerscope.github.io/compare/) · [Documentation](https://layerscope.github.io/docs/) · [PyPI](https://pypi.org/project/layerscope/) · [MIT license](LICENSE)

[![A trained CNN predicts 9 for a clean digit and 5 after PGD. The activation gap shrinks at max pooling, then grows to 12.85 at the logits.](https://raw.githubusercontent.com/LayerScope/layerscope/main/docs/assets/layerscope.png)](https://layerscope.github.io/)

The same CNN reads the original digit as **9** and the perturbed digit as **5**. The gap between the blue and red lines shows how far apart the two activation tensors are at each layer. It shrinks from **5.54** to **3.34** at max pooling, then grows to **12.85** at the output.

**What if the model still gets the answer right?** Open [Compare](https://layerscope.github.io/compare/) and choose **Clean-correct · stayed correct** with PGD as the first condition. On all 116 images in that subset, the largest absolute logit change was greater under PGD than under random-sign noise at the same per-pixel budget.

## Explore in your browser

The [live demo](https://layerscope.github.io/) runs a trained CNN in your browser. Try changing the perturbation strength, then switch between PGD and random noise on the same image.

| Question | Where to look |
| --- | --- |
| Where does the difference grow or shrink? | [Layers](https://layerscope.github.io/) shows layer distances, activations and difference maps. |
| Which units changed most? | [Neurons](https://layerscope.github.io/neurons/) lets you inspect individual units and their incoming and outgoing connections. |
| Which connections contributed to a score change? | [Output trace](https://layerscope.github.io/trace/) shows signed contributions to the same class’s logit across both passes. |
| Does the pattern hold across a dataset? | [Compare](https://layerscope.github.io/compare/) pairs observations by image and lets you filter by class and prediction outcome. |
| What does this look like in larger models? | [Examples](https://layerscope.github.io/examples/) includes recorded ResNet-50 and ViT-B/16 runs. |

The interactive neuron graph and output trace use the built-in Digits CNN. Imported recordings show the measurements and previews saved in the file. Files you open in the viewer are processed locally in your browser.

## Install

```bash
python -m pip install layerscope
```

Requires Python 3.10+, PyTorch 2.0+ and NumPy 1.24+. Install `"layerscope[examples]"` for the [torchvision](examples/torchvision_example.py) and [timm](examples/timm_example.py) examples, or `"layerscope[pdf]"` for PDF export.

## Analyze your own model

Start with a PyTorch model and two aligned tensors, `clean` and `perturbed`, each with a batch size of one. Choose outputs by name from `model.named_modules()`. This example uses the four residual stages and classifier of a torchvision ResNet.

```python
import layerscope as ls

model.eval()
sites = ["layer1", "layer2", "layer3", "layer4", "fc"]

run = ls.compare(model, clean, perturbed, layers=sites)
for layer in run.layers:
    print(f"{layer.site_id:12s}  L2 {layer.l2:.4f}  Linf {layer.linf:.4f}")

run.export_json("run.json")
```

Open `run.json` in [Import data](https://layerscope.github.io/import/). The viewer displays the recorded layers in execution order. LayerScope computes distances on the full tensors before reducing them to previews.

If your inputs are raw pixels and your model expects normalized values, pass the same `preprocess=normalize` callable to every analysis function. For inputs that are already normalized, omit it. To share only measurements and predictions, set `maps=False, thumbnails=False` and inspect the exported file before sharing.

## Reproduce the 9 → 5 example

The repository includes the trained weights, test images and reference measurements. This example uses Node.js to generate the same perturbed inputs as the browser. No training or model download is needed.

```bash
git clone https://github.com/LayerScope/layerscope.git
cd layerscope
python examples/reproduce_digits.py --dtype float64 --bootstrap 2000 --out-dir artifacts/digits
```

The script checks 720 clean–perturbed comparisons against the [reference measurements](layerscope_digits_baseline.csv). Open `artifacts/digits/sample_001_pgd_run.json` in [Import data](https://layerscope.github.io/import/) or `artifacts/digits/digits-study.json` in [Compare](https://layerscope.github.io/compare/).

### Trace one class score

Run the following snippets in order from the repository root after generating the files above.

```python
import torch
import layerscope as ls

model = ls.load_digits_model("dist/model.js", dtype=torch.float64).eval()
inputs = ls.DigitsReferenceInputs.load_npz("artifacts/digits/digits_reference_inputs.npz")
batches = inputs.to_batches(dtype=torch.float64)

clean = batches[0].clean[:1]
pgd = batches[0].conditions["pgd"][:1]
trace = ls.attribute_paths(model, clean, pgd, target_class=5)

print(f"Class 5 change: {trace.logit_delta:+.4f}")
print(f"All cuts conserved: {trace.all_cuts_conserved}")
if trace.strongest_path is not None:
    print(f"Strongest path: {trace.strongest_path.contribution:+.6f}")
```

The class-5 logit rises from **4.3152 to 12.4976**. The [yellow path](https://layerscope.github.io/trace/) contributes **−0.003791**. How can the strongest path lower a score that rose by **+8.1824**? It is the single path with the largest absolute contribution. Many smaller positive contributions outweigh it.

To try another model, call `ls.check_attribution_support(model)` first. LayerScope checks whether the signed contributions across each successive cut of the traced graph sum to the observed logit change within tolerance. Inspect `trace.all_cuts_conserved` and `trace.max_cut_abs_error`. Numerical integration can leave a residual, and conservation alone does not establish causality. [Read about attribution](https://layerscope.github.io/docs/).

### Compare conditions across images

```python
sites = ls.DIGITS_SITE_SPECS
study = ls.evaluate(model, batches, layers=sites, input_space="pixel")
print(study.paired_table("pgd", "random", metric="linf", include_diff=True))

study.save("results")
study.export_study_json("results/study.json")
study.to_html("results/report.html", default_metric="linf")
```

For each image, subtract the random-sign distance from the PGD distance at the same layer. The table reports the median of these paired differences across 360 images. Both conditions use an input ℓ∞ budget of 0.125.

| Layer | Median PGD ℓ∞ | Median random ℓ∞ | Median paired difference | PGD larger |
| --- | ---: | ---: | ---: | ---: |
| Conv 1 | 0.544 | 0.531 | +0.022 | 218 / 360 |
| Max pool | 0.901 | 0.730 | +0.168 | 299 / 360 |
| Dense | 3.729 | 1.811 | +1.875 | 359 / 360 |
| Logits | 8.130 | 3.058 | +5.081 | 360 / 360 |

For your own dataset, yield one `ls.PairedBatch` per batch from your data loader. Pass the same sample IDs for the clean images and all conditions, keeping their row order aligned. Supply labels to measure correctness. You can measure prediction flips without labels. See the [paired batch example](https://layerscope.github.io/docs/#evaluate).

### Inspect units and save figures

```python
neurons = ls.evaluate_neurons(model, batches, layers=sites, top_k=10)
neurons.plot_concentration("dense", conditions=["pgd", "random"]).save("results/dense.svg")

saved = ls.StudyResult.from_csv(
    "results/measurements.csv", manifest_path="results/manifest.json"
)
saved.plot_paired_diff("pgd", "random", metric="linf", n_bootstrap=2000, seed=76).save(
    "results/paired.svg"
)
```

The concentration curve shows how much of the total squared activation change is accounted for by the most affected units. You can regenerate the layer plots from the saved measurements without running the model again. Open `results/report.html` offline or load `results/study.json` in [Compare](https://layerscope.github.io/compare/).

## Run the viewer locally

From the repository root, serve `dist/` as the web root and open [localhost:8000](http://127.0.0.1:8000/).

```bash
python -m http.server 8000 --bind 127.0.0.1 --directory dist
```

## Research and support

LayerScope was developed by **Furkan Mumcu** and **Yasin Yilmaz**. The layer-wise comparison builds on [Detecting Adversarial Data via Provable Adversarial Noise Amplification](https://arxiv.org/abs/2605.02109).

[Read the measurement definitions](https://layerscope.github.io/method/) · [Browse the Python examples](examples/) · [Report an issue](https://github.com/LayerScope/layerscope/issues)
