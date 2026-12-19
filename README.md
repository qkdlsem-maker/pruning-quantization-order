# Pruning and quantization order in MobileNetV2

How much does the order of pruning and quantization matter when we hold the **final quantizer** fixed? This repository contains the training code and derived data for one exploratory experiment on CIFAR-100.

[Validation data](results/validation.csv) · [Experimental protocol](results/protocol.json) · [Reproduction guide](REPRODUCE.md) · [Derived contrasts](results/contrasts.csv)

![Top-1 validation accuracy for four weight trajectories under three final quantization settings. The values are in the table below.](results/accuracy.svg)

## Validation results

Each row represents one fitted model. We evaluate separate copies of that model with frozen BatchNorm statistics. Each column uses the same 5,000 validation images. The two INT4 columns simulate weight rounding and dequantization in floating point. Activations remain in floating point.

| Initial weights and training | No final quantization | Final per-tensor INT4 | Final per-channel INT4 |
|:---|---:|---:|---:|
| Dense baseline | 80.80% | 2.40% | 32.44% |
| FP32 → prune → fine-tune | 79.52% | 1.52% | 36.04% |
| Per-tensor INT4 → prune → fine-tune | 78.76% | 5.70% | **42.00%** |
| Per-channel INT4 → prune → fine-tune | 78.90% | 2.14% | 38.56% |

The highest observed INT4 result was 2,100 correct predictions out of 5,000. It remained 36.76 percentage points below the corresponding model before final quantization.

### Which comparison answers the question?

For a given final quantizer, subtract the FP32-start pruned row from a quantized-start row. A positive difference favors starting from quantized weights. All three pruned paths use 70% global L1 pruning and 10 epochs of floating-point fine-tuning under fixed masks.

| Initial quantizer | Final per-tensor | Final per-channel | Change in gap |
|:---|---:|---:|---:|
| Per-tensor | +4.18 pp | +5.96 pp | +1.78 pp |
| Per-channel | +0.62 pp | +2.52 pp | +1.90 pp |

Holding the initial route fixed, both gaps were larger with a per-channel final quantizer. Comparing only the matched settings (+2.52 versus +4.18 pp) changes both the initial route and the final quantizer. That comparison cannot isolate the effect of the final quantizer.

**Scope.** One baseline seed, one fine-tuning seed, one architecture and one sparsity level. The starting weights and pruning mask can both change across routes. The dense baseline received no additional fine-tuning. These exploratory results do not establish a general ranking, a causal mask mechanism, or on-device INT4 performance. The official CIFAR-100 test set was unused in this experiment.

## Check the results

In a checkout of this repository, run the following with Python 3.10 or later. The arithmetic check uses only the standard library.

```bash
python analyze.py
```

This reconstructs the split digest, checks the experiment source and aligned fine-tuning records, and recomputes all 12 accuracies and 17 contrasts from the published counts. For a fresh CUDA run, follow [REPRODUCE.md](REPRODUCE.md).

## Data and attribution

- [CIFAR-100](https://www.cs.toronto.edu/~kriz/cifar.html) by Alex Krizhevsky, Vinod Nair and Geoffrey Hinton. The split comes from the official training partition.
- [TorchVision MobileNetV2](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.mobilenet_v2.html) with ImageNet-1K V1 initialization. See Sandler et al., *MobileNetV2: Inverted Residuals and Linear Bottlenecks*, CVPR 2018.
- [Study data](results/) include the validation indices, accuracy counts, derived contrasts, loss histories, mask statistics, scale diagnostics and software configuration. Obtain images and model initialization from the original distributors. Trained checkpoints stay local.

For a version-specific citation, use the commit identifier together with the reference run ID `451c238fed3b53a0`. The run ID is derived from the protocol. It is separate from the Git commit identifier.
