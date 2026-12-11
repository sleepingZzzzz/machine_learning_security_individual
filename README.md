# MLSec Individual - Transfer Adversarial Evaluation

A course project investigating how L∞ adversarial perturbations transfer between pretrained image classifiers. The latest evaluation, **exp12**, applies a configuration selected during development to **1,000 new ImageNet validation images, one per class**. It retains the original experiments and their limitations.

## Method and project work

I designed the project's data preparation and evaluation protocol, attack-component comparisons, surrogate ensemble setup, experiment workflow, and result analysis. The repository implements balanced sampling, configurable PGD-based attacks, probability-averaged surrogates, shared multi-target evaluation, security curves, and experiment provenance. PGD, MI, DI, TI and CW-style objectives are established methods, not new algorithms introduced by this project. All evaluated classifier weights are pretrained third-party weights; this project does not train them.

```mermaid
flowchart LR
    D["Frozen image IDs and labels"] --> P["Resize / crop / pixel tensors"]
    P --> A["PGD + MI on surrogate ensemble"]
    P --> G["Gaussian baseline"]
    A --> T["Evaluate fixed target models"]
    G --> T
    T --> R["Accuracy curves, AUC and run snapshot"]
```

The ImageNet surrogate averages the probabilities of `Salman2020Do_R50` and `Debenedetti2022Light_XCiT-S12` with equal weights. Target gradients are not used to generate transfer perturbations. However, target performance was used during development: these are **targets excluded from attack gradients**, not models completely unseen during configuration selection.

- **Attack:** untargeted PGD-L∞, 20 steps, step size ε/4, random start; CE loss, MI=1, DI=0, TI=0 in the selected configuration.
- **Budget:** ε ∈ {0, 1/255, 2/255, 4/255, 6/255, 8/255}, applied in [0,1] pixel space.
- **Baseline:** Gaussian noise with mean ε and variance 0.001, clipped to the same L∞ budget and then [0,1].
- **ImageNet preprocessing:** Resize(256), CenterCrop(224), ToTensor; the loaded classifiers apply their input normalization.
- **Metric:** accuracy over all evaluated images after the specified perturbation. ε=0 gives clean accuracy. AUC is the unnormalized trapezoidal integral over [0,8/255]. Lower accuracy/AUC indicates a stronger attack for a fixed model, dataset and protocol. AUC across different models also reflects different clean accuracies. Accuracy loss is not a conditional attack-success rate.

## Dataset roles

| Dataset / split | Classes × images per class | Role |
|---|---:|---|
| ImageNet `dev` | 1000 × 4 = 4000 | Development and configuration comparison; exp9 |
| ImageNet `legacy-submission` | 1000 × 1 = 1000 | A subset of dev, used for the original course submission; exp10, **not independent evaluation** |
| ImageNet `holdout` | 1000 × 1 = 1000 | New samples for the fixed selected configuration; exp12 |
| CIFAR-10 balanced test subset | 10 × 100 = 1000 | Supplementary experiment with different models and resolution; exp11 |

The holdout has zero ID overlap with the 4,913 recorded exclusions, including the known dev/submission indices and a conservative reconstruction of exp1's random sample. The exact exp1 sample list, seed and source-file identity were not archived per run; reconstructed exclusions cannot certify all historical membership. The frozen selection and this limitation are retained in the [split manifest](outputs/ImageNet-holdout-1000/split_manifest.json) and [exclusion list](outputs/ImageNet-holdout-1000/excluded_ids.txt).

## Main result: exp12, ImageNet holdout

**1,000 images, batch size 32, run seed 42, selection seed 42**, using the ImageNet surrogate and attack settings above. No target-side white-box attacks were included. Target names below correspond to the complete RobustBench identifiers in the linked configuration.

| Target | Clean | Transfer at 8/255 | Gaussian at 8/255 | Transfer AUC | Gaussian AUC |
|---|---:|---:|---:|---:|---:|
| Standard R50 | 76.7% | 32.5% | 74.2% | 0.018263 | 0.023655 |
| Engstrom R50 | 61.6% | 39.8% | 61.7% | 0.016312 | 0.019343 |
| Singh ConvNeXt-T-ConvStem | 73.4% | 52.0% | 73.2% | 0.019878 | 0.022996 |
| Singh ViT-S-ConvStem | 72.5% | 49.6% | 73.1% | 0.019494 | 0.022839 |

Evidence: [CSV](outputs/ImageNet-holdout-1000/results.csv), [configuration](outputs/ImageNet-holdout-1000/config.json), [manifest](outputs/ImageNet-holdout-1000/run_manifest.json).

![Per-target security curves for exp12](outputs/ImageNet-holdout-1000/curves_panels.png)

Transfer accuracy falls with increasing budget for all four targets. At 8/255, the drop from clean accuracy is 44.2, 21.8, 21.4 and 22.9 percentage points respectively, substantially exceeding the effect of this Gaussian baseline. This supports transfer effectiveness under the evaluated conditions, not a field-wide state-of-the-art claim or a robustness guarantee.

Compared with exp10, final-budget accuracies change by +0.5, +1.6, -0.4 and -0.6 percentage points. This is descriptive consistency across different samples, not a paired causal estimate of selection bias. Historical attack RNG and environment information are incomplete, and neither significance nor absence of bias is established.

## Historical results - separate evaluation settings

### exp9: ImageNet development set

4,000 images, batch size 32; the same selected surrogate and attack configuration. This is development evidence, not holdout evidence. Exp9's comparison with exp3 changed the ensemble, MI and batch size together; improvement cannot be attributed solely to ensembling.

| Target | Clean | Transfer at 8/255 | Gaussian at 8/255 | Transfer AUC | Gaussian AUC |
|---|---:|---:|---:|---:|---:|
| Standard R50 | 76.8% | 31.9% | 74.5% | 0.018044 | 0.023687 |
| Engstrom R50 | 61.9% | 37.2% | 61.5% | 0.015757 | 0.019377 |
| Singh ConvNeXt-T-ConvStem | 72.9% | 51.1% | 73.2% | 0.019743 | 0.022889 |
| Singh ViT-S-ConvStem | 71.5% | 48.4% | 71.6% | 0.019076 | 0.022427 |

Evidence: [CSV](outputs/ImageNet-4000/results.csv), [configuration](outputs/ImageNet-4000/config.json), [manifest](outputs/ImageNet-4000/run_manifest.json).

### exp10: historical ImageNet submission subset

1,000 images, batch size 32; same ImageNet configuration. All these images are contained in dev.

| Target | Clean | Transfer at 8/255 | Gaussian at 8/255 | Transfer AUC | Gaussian AUC |
|---|---:|---:|---:|---:|---:|
| Standard R50 | 76.6% | 32.0% | 74.6% | 0.018061 | 0.023853 |
| Engstrom R50 | 63.1% | 38.2% | 62.6% | 0.015984 | 0.019759 |
| Singh ConvNeXt-T-ConvStem | 73.4% | 52.4% | 73.5% | 0.020008 | 0.023047 |
| Singh ViT-S-ConvStem | 71.3% | 50.2% | 71.8% | 0.019196 | 0.022437 |

Evidence: [CSV](outputs/ImageNet-1000/results.csv), [configuration](outputs/ImageNet-1000/config.json), [manifest](outputs/ImageNet-1000/run_manifest.json).

### exp11: supplementary CIFAR-10 experiment

1,000 test images, batch size **256**, 32×32 ToTensor inputs. Surrogates are `Carmon2019Unlabeled` (WRN-28-10) and `Andriushchenko2020Understanding` (PreActResNet-18), both CNNs, with equal probability weights. Targets are `Standard`, `Engstrom2019Robustness`, `Wong2020Fast` and `Rice2020Overfitting`. Attack settings and budgets match the ImageNet recipe, but data, label space, resolution, model family and batch size differ. Historical config's `resize_size=256` is a logging artifact; the CIFAR loader does not apply that resize.

| Target | Clean | Transfer at 8/255 | Gaussian at 8/255 | Transfer AUC | Gaussian AUC |
|---|---:|---:|---:|---:|---:|
| Standard | 94.9% | 67.3% | 91.6% | 0.026486 | 0.029373 |
| Engstrom R50 | 88.0% | 67.2% | 88.0% | 0.024796 | 0.027578 |
| Wong PreActResNet-18 | 84.7% | 60.0% | 84.8% | 0.023249 | 0.026610 |
| Rice WRN-34-20 | 86.4% | 67.4% | 86.7% | 0.024478 | 0.027131 |

Evidence: [CSV](outputs/CIFAR10-1000/results.csv), [configuration](outputs/CIFAR10-1000/config.json), [manifest](outputs/CIFAR10-1000/run_manifest.json).

The transfer attack outperformed the specified Gaussian baseline on these four CIFAR models. This does not establish universal cross-dataset generalization, and these scores are not ranked against ImageNet scores. The local CIFAR directory was inaccessible during acceptance checks; its current readiness was not verified. The archived exp11 results remain available.

## Environment and data prerequisites

Run commands from the repository root. [requirements.txt](requirements.txt) specifies dependencies; it is not a complete environment lock. Exp12 used Python 3.11.15, PyTorch 2.8.0+cu126, torchvision 0.23.0+cu126, RobustBench 1.1.1 and timm 1.0.9. See the complete [recorded environment](outputs/ImageNet-holdout-1000/environment.json). A fresh installation on another machine has not been validated.

For a new environment (skip installation if using the existing `mlsec` environment):

```powershell
conda create -n mlsec python=3.11
conda activate mlsec
python -m pip install -r requirements.txt
```

Obtain ImageNet validation JPEGs through the dataset's authorized distribution. The preparation tool supports `<val>/<wnid>/<image_id>.JPEG` and flat `<val>/<image_id>.JPEG` for holdout restoration. Data and model weights are not included in this repository.

### Restore the exact displayed holdout

This uses the published snapshot rather than selecting new images. It needs the original JPEG bytes matching the snapshot hashes, but does **not** require old local dev/smoke index files, Kaggle credentials or a network download. The path below assumes your extracted images are in `datasets/imagenet_full/val`:

```powershell
python datasets/download.py --split holdout --from-snapshot outputs/ImageNet-holdout-1000 --from-local-val datasets/imagenet_full/val
```

The command restores `datasets/imagenet_holdout/{indices.csv,excluded_ids.txt,split_manifest.json,data/}`. Missing or changed images fail without resampling. Existing different metadata/images are rejected; repeating restoration with identical files is supported. The archived manifest retains its original source path as provenance; restoration accepts a different local source path. If historical indices are present during evaluation, their hashes are checked; if absent, the frozen exclusion list is used and this is recorded in the new protocol.

### Optional legacy development preparation

This is not needed to evaluate the restored holdout. Place `LOC_val_solution.csv` and `LOC_synset_mapping.txt` in `datasets/imagenet_kaggle/` first, and provide the extracted validation JPEGs:

```powershell
python datasets/download.py --split dev --per-class 4 --seed 42 --from-local-val datasets/imagenet_full/val --skip-cifar10
```

The two metadata files come from the ImageNet localization data distribution; the mapping file defines the 1,000 class indices. Without `--from-local-val`, the legacy path uses the Kaggle CLI and requires credentials and competition access. Existing different indices are rejected before image changes; use a separate `--root` for a different selection. Existing images are kept by default. `--clean` explicitly opts into deleting dev images outside the selection; it is unnecessary for reproduction. Preparation records get new filenames instead of replacing previous manifests.

Omitting `--skip-cifar10` requests CIFAR preparation through torchvision. A CIFAR failure is recorded and returns a nonzero exit status. Evaluation itself uses `download=False` for CIFAR.

## Representative run

Preconditions: restored holdout, the environment above, and access to the pretrained weights. RobustBench or its dependencies may download missing weights; prepare their caches in advance for an offline run. Weight caches are not necessarily confined to `models/`.

```powershell
conda activate mlsec
python -m src.run --full `
  --dataset imagenet --split holdout --num-classes 1000 `
  --batch-size 32 --seed 42 --selection-seed 42 --device cuda `
  --surrogate-ensemble --transfer-loss ce --mi-momentum 1.0 `
  --di-prob 0 --ti-kernel 0 `
  --export-dir outputs/ImageNet-holdout-1000-reproduction
```

Use a **new export directory**; existing destinations are refused. New export directories, including the reproduction directory above, are ignored by Git until deliberately selected for display. Each run gets a fresh `runs/expN/` with configuration, exact selected indices, protocol, environment/source hashes and status before model loading. Results and plots are exported only after successful completion. A failed evaluation is marked `failed`; it is not a completed result. An export failure can leave an incomplete destination while the original run remains completed.

Exp12 ran on an RTX 4080 Laptop GPU with 12 GiB total VRAM. Recorded evaluation/AUC time was **567.67 seconds**, excluding data/model loading and plotting. This is an observation, not a minimum-memory or runtime guarantee. Images are preloaded into host memory; the 1,000-image float32 tensor alone is about 0.56 GiB, plus stacking overhead, models and other allocations. Changing batch size or environment may change numerical results.

`--num-classes` counts complete classes: 100 classes means 400 dev images, 100 legacy/holdout images, or is invalid for CIFAR (only 10 classes). Omit it to use all classes. `--split` is ImageNet-only and defaults to `dev`; CIFAR uses its balanced test subset. Old `--n` and `--submission` options are rejected. A diagnostic uses `--smoke --smoke-samples 10`; it runs plain ImageNet PGD, not the final transfer ensemble protocol. `--whitebox` adds target-side reference attacks, not a certified upper bound.

## Validation and limits

Exp12 is the completed formal evaluation of the frozen configuration. Subsequent acceptance fixes changed preparation, restoration and documentation, not attack arithmetic; exp12's original source fingerprints are preserved and are not replaced with the later files' hashes. No complete evaluation was rerun after those fixes.

Acceptance included snapshot/CSV/AUC consistency, CLI checks, and synthetic CPU checks for attack constraints, aggregation, plotting and archival. Run the offline data-safety regression checks with:

```powershell
python -B -m unittest discover -s tests -v
```

There are no repeated-run variance estimates, conditional attack-success records, or archived model-weight hashes. Seeds improve traceability but do not guarantee bitwise reproducibility across machines. The new holdout was evaluated after configuration selection; further tuning on it would make it development data. Historical observations and later corrections are kept separate in [log.md](log.md).

## Code and sources

- [datasets/download.py](datasets/download.py): legacy preparation, protected indices and frozen holdout restoration.
- [src/config.py](src/config.py), [src/run.py](src/run.py): profiles, class selection and evaluation orchestration.
- [src/attacks](src/attacks), [src/models/ensemble.py](src/models/ensemble.py): attack components and probability ensemble.
- [src/data](src/data), [src/eval](src/eval): loaders, transforms, metrics, plots and run provenance.
- [PyTorch / torchvision](https://github.com/pytorch/vision): tensor/gradient ecosystem, vision transforms and CIFAR loading; [RobustBench](https://github.com/RobustBench/robustbench): model zoo and pretrained model loading. Exact model identifiers are in each result's config; pretrained-model credit belongs to their original authors. timm provides model implementations used by the loading stack.
- [ImageNet localization distribution](https://www.kaggle.com/competitions/imagenet-object-localization-challenge): validation images, labels and synset mapping used for the ImageNet subsets; [CIFAR-10](https://cave.cs.toronto.edu/kriz/cifar.html): supplementary test data.
- [AutoAttack](https://github.com/fra31/auto-attack): a pinned RobustBench dependency in requirements; this project does not report AutoAttack evaluations.

The directory roles are:

```text
src/                          # implementation
tests/                        # lightweight regression checks
datasets/download.py          # preparation and frozen restoration entry point
datasets/imagenet_holdout/     # three frozen metadata files; other contents ignored
runs/                         # local raw experiments (ignored)
outputs/                      # four reviewed snapshots; other exports ignored
local_artifacts/coursework/    # original course specification, report and archives (ignored)
.log/                         # private project records (ignored)
```

For sharing, include code, requirements, README, log.md, tests, curated outputs and the Git rule files. Keep image datasets, pretrained weights, `local_artifacts/` and private `.log/` notes out of submission archives. Only `indices.csv`, `excluded_ids.txt` and `split_manifest.json` are retained from the holdout directory. `.gitattributes` disables newline conversion for these frozen metadata files and the exp12 display snapshot so their recorded byte hashes remain meaningful.

Original course materials now reside in `local_artifacts/coursework/`, with filenames and contents preserved. They include `Project-ind.pdf`, `report-ind.docx` and the original submission PDF/ZIP files. Those reports and archives have not been regenerated to describe exp12. Adding a future reviewed snapshot requires explicitly allowing its directory in `.gitignore`; verify its evidence and byte-preservation needs before doing so.
