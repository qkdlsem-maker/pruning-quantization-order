# Pruning and quantization order in MobileNetV2

Does quantizing weights before pruning change validation accuracy when the final quantizer and BatchNorm (BN) procedure are held fixed? This repository contains code and aggregate results for a CIFAR-100 pilot and three new training seed pairs.

[Reproduction guide](REPRODUCE.md) · [Repeat protocol](results/bn_plan.json) · [Repeat data](results/bn_repeats.csv) · [Pilot data](results/bn_pilot.csv) · [Contrasts](results/bn_contrasts.csv)

## Primary comparison

With final per-channel INT4 and recalibrated BN, the per-tensor start averaged **71.93%** top-1 accuracy and the FP32 start averaged **71.13%**. The mean paired difference was **+0.79 percentage points** (sample SD 0.73). All three differences were positive. The pilot motivated this comparison and is excluded from repeat summaries.

![Accuracy differences for three new training seed pairs and the pilot. The table gives the exact values.](results/bn_repeat.svg)

| Baseline / fine-tuning seeds | Dense | FP32 start | Per-tensor start | Per-channel start | Per-tensor minus FP32 |
|:---|---:|---:|---:|---:|---:|
| 3027 / 3028 | 71.70% | 71.90% | 72.14% | 70.16% | +0.24 pp |
| 4027 / 4028 | 71.94% | 71.32% | 71.84% | 70.40% | +0.52 pp |
| 5027 / 5028 | 72.24% | 70.18% | 71.80% | 70.48% | +1.62 pp |
| **Repeat mean** | **71.96%** | **71.13%** | **71.93%** | **70.35%** | **+0.79 pp** |
| Pilot only · 2027 / 2028 | 71.30% | 69.44% | 72.80% | 68.52% | +3.36 pp |

Each row uses the same validation panel of 5,000 images. Differences use unrounded counts. Each pruned route starts from a copy of the same fitted dense model within a seed pair. We optionally quantize and dequantize once, apply 70% global L1 pruning, then fine-tune in FP32 for 10 epochs under fixed masks. The dense model skips this step. All columns above use the same final quantization rule and BN procedure.

## Why the evaluation protocol matters

The entries below show mean validation accuracy (%) with **frozen → recalibrated** BN statistics across the three new seed pairs. Each final grid is applied to a fresh copy of the fitted model. We reset BN statistics and update them on 3,200 training examples disjoint from validation, with no weight updates.

| Training route | No final quantization | Final per-tensor INT4 | Final per-channel INT4 |
|:---|---:|---:|---:|
| Dense | 80.14 → 78.28 | 1.75 → 57.87 | 25.42 → 71.96 |
| FP32 start | 79.19 → 76.58 | 1.87 → 59.45 | 22.94 → 71.13 |
| Per-tensor start | 78.13 → 75.94 | 9.16 → 57.19 | 28.69 → 71.93 |
| Per-channel start | 79.01 → 76.51 | 2.72 → 63.10 | 31.89 → 70.35 |

- BN recalibration increased accuracy in all 24 final INT4 comparisons (+26.28 to +66.68 pp). It decreased accuracy in all 12 comparisons without final quantization (−2.88 to −1.56 pp).
- **Planned secondary comparisons.** With final per-channel INT4 and recalibrated BN, the per-tensor start averaged +1.58 pp versus the per-channel start and −0.03 pp versus the unpruned dense model. The dense comparison does not establish equivalence.
- **Exploratory observation.** With final per-tensor INT4 and recalibrated BN, the per-channel start led the per-tensor start in all three repeats, by 5.91 pp on average. The pilot tied at 62.04% in this comparison. The change in ranking across final grids warrants an independent check.

## Scope

The results describe training variation on a single split, architecture and pruning ratio. The starting weights and masks can both change across routes. Three pairs offer limited precision. The [original pilot with frozen BN](results/validation.csv) and [its contrasts](results/contrasts.csv) remain available separately.

All INT4 evaluations simulate weight quantization and dequantization with floating-point activations. We did not measure device latency or native INT4 execution. These experiments use only the official CIFAR-100 training partition. The official test set was unused here.

## Verify the tables

Run both checks in the repository root with Python 3.10 or later. They use only the standard library.

```bash
python analyze.py
python analyze_bn.py
```

The first command checks the original frozen pilot. The second checks source and split digests, matched training streams, 24 pilot scores, 72 repeat scores, 56 paired count tables and 26 repeat contrasts. The two checks share the 12 frozen pilot scores. They verify aggregate arithmetic. For fresh training and inference, see the [reproduction guide](REPRODUCE.md).

## Data and attribution

- [CIFAR-100](https://www.cs.toronto.edu/~kriz/cifar.html) by Alex Krizhevsky, Vinod Nair and Geoffrey Hinton. The split comes from the official training partition.
- [TorchVision MobileNetV2](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.mobilenet_v2.html) with ImageNet-1K V1 initialization. See Sandler et al., *MobileNetV2: Inverted Residuals and Linear Bottlenecks*, CVPR 2018.
- [Study data](results/) include the validation indices, accuracy counts, derived contrasts, loss histories, mask statistics, scale diagnostics and software configuration. Obtain images and model initialization from the original distributors. Trained checkpoints stay local.

The public tables omit per-image prediction records. Cite the Git commit alongside pilot ID `451c238fed3b53a0` and repeat protocol ID `e5e69494f3688b65`. The IDs describe the runs and are distinct from the Git revision.
