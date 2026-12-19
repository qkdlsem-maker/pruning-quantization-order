# Reproducing the INT4 cross-evaluation

## 1. Check the archived numbers

Run `python analyze.py` in the repository root. The script checks the archived counts, split, training stream digests and reference source. Recomputing the published numbers requires no GPU or third-party libraries. This check does not run inference.

## 2. Set up a fresh run

We used Linux, Python 3.10.21, a GeForce RTX 4090, PyTorch 2.6.0+cu124, TorchVision 0.21.0+cu124, NumPy 2.2.6 and Pillow 12.3.0. The [protocol](results/protocol.json) contains software versions, transforms, seeds and input digests. Use a fresh environment and a CUDA-capable machine. The following commands target the reference CUDA build.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124
python -m pip install numpy==2.2.6 Pillow==12.3.0
python prepare_inputs.py --download
python pq_int4_cross.py --check-only
python -u pq_int4_cross.py --run
```

Omit `--download` to check local inputs only. The upstream CIFAR archive includes official test files. Training and validation in this experiment both use the official training partition. The script expects the CIFAR folder under `data/` and V1 weights in the Torch Hub checkpoint cache. The input helper verifies the full SHA-256 digests. The training script itself never downloads data. The optional `python pq_int4_cross.py --self-test` exercises the control flow with synthetic CPU inputs.

## 3. Reconstruct the protocol

1. Stratify the 50,000 official training examples by fine class. With NumPy seed 20261220, shuffle indices within each class in ascending class order. Hold out the first 50 per class, then sort the two index lists. [Validation indices](results/validation_indices.txt) are zero-based. The complementary 45,000 examples form the training set.
2. Replace the classifier with a 100-class linear layer. Train for 20 epochs using seed 2027, batch size 128, Adam, learning rate 0.001, weight decay 0.0001 and cosine annealing. Use the last epoch. For consistency with the experiment, the 224-pixel input transform uses the exact normalization constants in the protocol.
3. Start the three pruned routes from that same dense state. Leave the weights unchanged or quantize and dequantize them once per tensor or per output channel. Select a global L1 mask from each starting state. Remove 1,622,432 of 2,317,760 eligible convolutional and linear weights. Keep the mask fixed for 10 epochs of FP32 fine-tuning with seed 2028, Adam, constant learning rate 0.0001 and weight decay 0.0001.
4. Evaluate each fitted model on a fresh copy for each column. Freeze the stored BatchNorm statistics. The weight scale is the maximum absolute weight divided by seven, computed per tensor or per output channel. Skip an all-zero tensor. For channel scales, floor the peak at 1e-8 before division. Round weights divided by the scale, clamp to [-8, 7], and rescale. Biases and activations remain in floating point.
5. The experiment stores model states locally under `pq_cross_runs/` and writes a metrics archive named `PQ_CROSS_<run_id>.zip`. Rerunning the same protocol can reuse complete fits. Use a clean output root for a genuinely fresh training run. The run ID depends on the protocol and environment. Hardware, software or tie-breaking changes can alter masks or scores.

## 4. Audit your own archive

Set the input to the file printed on the final SAVED line. Choose a new output directory. The following example assumes the reference run ID.

```bash
python analyze.py --archive PQ_CROSS_451c238fed3b53a0.zip --out audited
```

The audit checks the partition, training and evaluation records, source and mask digests and score arithmetic. It does not load model weights. Compare the generated files with the [reference tables](results/).

## Data dictionary

| File in results/ | Contents |
|:---|:---|
| validation.csv | Trajectory, final quantizer, correct and total predictions, top-1 accuracy and percentage of zero weights |
| contrasts.csv | Net differences in correct counts and percentage points, including differences of differences |
| epochs.csv | Mean loss per epoch and hashes of ordered indices plus the first transformed image in each batch |
| masks.csv | Counts and agreement of kept weights with the FP32 mask, pruning threshold ties and mask hashes |
| scale_diagnostics.csv | Per-layer counts of rows whose peak falls below half the tensor quantization step, inferred from stored scales |
| protocol.json | Reference run configuration, split and input hashes, seeds and software versions |
| summary.json | Reference accuracies and signed differences in the original experiment format |
| validation_indices.txt | One zero-based index per line from the CIFAR-100 training partition |
| accuracy.svg | Plot of the counts converted to percentages |

The stream hashes cover every index and one augmented image per batch. The scale diagnostic compares 14 times the channel scale divided by the tensor scale with 1, using a 0.00001 tolerance. The count includes rows that were already zero. An all-zero weight row does not imply that the output activation vanishes.

In the summary, `interaction_channel_minus_tensor_pp` is the difference between the two matched-setting gaps. In the contrast table, `start_by_final_interaction_C_vs_T` is the difference of the changes in the two gaps when switching final quantizers. The two quantities answer different questions. Neither is a significance test.
