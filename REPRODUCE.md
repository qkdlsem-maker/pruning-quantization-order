# Reproducing the MobileNetV2 experiments

## 1. Check the public data

In the repository root run `python analyze.py` and `python analyze_bn.py`. Both checks work offline with Python 3.10 or newer. They reconstruct contrasts from aggregate counts. Keep the original LF line endings because the checks also verify the exact training sources.

## 2. Set up the training environment

We used Linux, Python 3.10.21, a GeForce RTX 4090, PyTorch 2.6.0+cu124, TorchVision 0.21.0+cu124, NumPy 2.2.6 and Pillow 12.3.0. The [protocol](results/protocol.json) contains software versions, transforms, seeds and input digests. Use a fresh environment and a CUDA-capable machine. The following commands target the reference CUDA build.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124
python -m pip install numpy==2.2.6 Pillow==12.3.0
python prepare_inputs.py --download
```

Omit `--download` to check local inputs only. The upstream archive includes test files. The experiments use only the CIFAR-100 training partition. The input helper verifies the training data and MobileNetV2 V1 weights in the Torch Hub cache. Training scripts never download data.

## 3. Run the three new seed pairs

```bash
python pq_bn_repeat.py --self-test
python pq_bn_repeat.py --check-only
python -u pq_bn_repeat.py --run
```

The synthetic CPU check exercises the workflow. The CUDA preflight checks the inputs and performs a backward pass and a BN probe. The last command trains the full panel. It requires no pilot checkpoints. Leave `pq_int4_cross.py`, `pq_cross_bn.py` and `pq_bn_repeat.py` together. Complete fits under `pq_bn_repeat_runs/` can be reused on restart. Use a clean checkout for new fits.

Use [bn_plan.json](results/bn_plan.json) to compare configurations. The local file `PQ_BN_REPEAT_<id>.zip` contains the per-pair evaluation records and the summary contrasts. Keep raw output archives, correctness records and model checkpoints private. Software, device and tie-breaking differences can affect the run ID, masks or scores.

## 4. Replay the exploratory pilot separately

```bash
python replay_bn_pilot.py --check-only
python -u replay_bn_pilot.py --run
```

The wrapper fits the pilot pair from the V1 initialization and saves `pilot_results.csv` in `pq_bn_pilot_runs/<id>/`. The standalone command in `pq_cross_bn.py` checks the original local pilot checkpoints by digest. The wrapper calls its evaluation functions on newly fitted states. Exclude the pilot from the three-pair summary.

## 5. Design and comparisons

The following steps give the pilot seeds. For each repeat, replace 2027 / 2028 with 3027 / 3028, 4027 / 4028 or 5027 / 5028 throughout the fitting steps. Keep the data panels fixed.

1. Stratify the 50,000 official training examples by fine class. With NumPy seed 20261220, shuffle indices within each class in ascending class order. Hold out the first 50 per class, then sort the two index lists. [Validation indices](results/validation_indices.txt) are zero-based. The complementary 45,000 examples form the training set.
2. Replace the classifier with a 100-class linear layer. Train for 20 epochs using seed 2027, batch size 128, Adam, learning rate 0.001, weight decay 0.0001 and cosine annealing. Use the last epoch. For consistency with the experiment, the 224-pixel input transform uses the exact normalization constants in the protocol.
3. Start the three pruned routes from that same dense state. Leave the weights unchanged or quantize and dequantize them once per tensor or per output channel. Select a global L1 mask from each starting state. Remove 1,622,432 of 2,317,760 eligible convolutional and linear weights. Keep the mask fixed for 10 epochs of FP32 fine-tuning with seed 2028, Adam, constant learning rate 0.0001 and weight decay 0.0001.
4. Evaluate each fitted model on a fresh copy for each column. Freeze the stored BatchNorm statistics. The weight scale is the maximum absolute weight divided by seven, computed per tensor or per output channel. Skip an all-zero tensor. For channel scales, floor the peak at 1e-8 before division. Round weights divided by the scale, clamp to [-8, 7], and rescale. Biases and activations remain in floating point.
5. For the recalibrated arm, use `pick_calibration` in `pq_cross_bn.py` with seed 20261221 to select 32 images per class from the 45,000 training examples. Use the deterministic validation transform. Reset BatchNorm2d running statistics on each final model, disable dropout, and accumulate statistics over 25 batches of 128 in the fixed order. Keep weights unchanged. Return to evaluation mode and score the same 5,000 examples.
6. Subtract correct counts within a seed pair and divide by 50 for percentage points. Average the three paired differences and compute the sample SD with denominator 2. The plan names one primary and three secondary contrasts. Further comparisons, including the reversal in ranking across final quantizers, are exploratory.

## Aggregate BN files

| File in results/ | Contents |
|:---|:---|
| bn_plan.json | Repeat design, source hashes, optimizer, transforms, panel digests and planned comparisons |
| bn_pilot.csv | Twelve pilot route/grid combinations with both BN conditions |
| bn_repeats.csv | Thirty-six repeat combinations with counts, percentages and changes in correctness |
| bn_contrasts.csv | Twenty-six paired comparisons with per-seed effects, mean, sample SD and positive count |
| bn_pair_counts.csv | Correct only in A, correct only in B, both correct, both wrong and net difference for each named A-minus-B contrast |
| bn_epochs.csv | Loss and sample stream digest for all 150 repeat epochs |
| bn_masks.csv | Repeat masks, tied weights and overlap with the FP32-start mask |
| bn_zero_rows.csv | Counts of zero weight rows before and after the final quantizer |
| bn_repeat.svg | Primary differences from the recalibrated T-minus-P rows at final C |

D denotes dense. P, T and C denote the FP32, per-tensor and per-channel starts of the three pruned routes. The final grid is independently set to none, T or C. A change from wrong to right is measured from frozen to recalibrated BN. Net changes are in percentage points, and all top-1 percentages use 5,000 validation examples.

## Original frozen pilot only

For the original 12 frozen evaluations alone, run `python -u pq_int4_cross.py --run`. Set the input to the file printed on the final SAVED line. Choose a new output directory. The following example assumes the reference run ID.

```bash
python analyze.py --archive PQ_CROSS_451c238fed3b53a0.zip --out audited
```

The audit checks the partition, training and evaluation records, source and mask digests and score arithmetic. It does not load model weights. Compare the generated files with the [reference tables](results/).

## Original frozen pilot files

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
