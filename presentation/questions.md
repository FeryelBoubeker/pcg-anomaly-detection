# Likely questions and short answers

Methodological questions are part of the oral grade. Each answer points to where the evidence is.

**Why is your 0.916 higher than the challenge winner (0.860)?**
It is not comparable. Our test set is a random split of the public training data: the same databases, and
probably the same patients, appear in development and test. The winner was scored on a hidden test set. When a
whole database is held out, our model drops to about 0.47 (paper, Discussion, first paragraph).

**Why not split by patient?**
The public data have no patient identifiers. Leave-one-database-out is the strongest split the metadata allow;
it removes patient leakage, but also changes the stethoscope and the population (paper, Methods and Limitations).

**How did you choose the threshold?**
On the validation recordings of each fold only: the threshold that maximises validation MAcc (the midpoint between
two consecutive scores). The test set is never used for any choice (`src/benchmark.py`).

**Why MAcc and not accuracy?**
Only 20 % of the recordings are abnormal: predicting "normal" always gives 80 % accuracy but MAcc 0.5. MAcc weights
the two classes equally and is the official metric of the challenge.

**How do you know a difference is real?**
Paired bootstrap on the same test recordings (2,000 resamples, stratified by class): if the 95 % interval of the
difference excludes zero we call it reliable. We also report how many of the five fold models improve.

**Why depthwise-separable convolutions?**
A standard 3×3 convolution mixes space and channels at once; the separable version does space per channel, then a
1×1 mix. Cost ratio about 1/C_out + 1/9, i.e. about 8× fewer operations. Here it gives the same MAcc as the
standard CNN with 7× fewer parameters (paper, Results, first table).

**Why is the DS-CNN slower than the standard CNN on your laptop?**
Desktop kernels are optimised for dense convolutions; depthwise layers do few operations per byte moved. On a
microcontroller, arithmetic dominates, so MACs are expected to matter more; we did not measure this on a device.

**Why did QAT not help?**
Post-training INT8 was already lossless (Δ = 0.000), so QAT had nothing to recover. Its apparent +0.007 vs FP32
comes with extra training: the control (15 extra epochs, no compression) already gains +0.003, and QAT (6 epochs)
is not significantly better than the control (+0.004, CI [−0.001, +0.010]).

**Why does unstructured pruning not save memory?**
The zeros are still stored and multiplied by dense kernels. A sparse format stores an index per weight; at 50 %
sparsity with INT8 weights, values + indices take as much memory as the dense layer.

**Why did distillation not help?**
The teacher (×2 width, 0.923) is not reliably better than the reference (0.916): accuracy saturates around 8 k
parameters, so the teacher has little extra knowledge to transfer to the ×0.5 student.

**Why not Mixture-of-Experts?**
MoE saves computation for models with millions of parameters. Ours has 7,657; all experts must be stored in flash,
the router adds memory, and the small training set would be split between experts.

**Could this run on a real device?**
Estimated, not measured: 7.5 kB of INT8 weights, about 68 kB of activations for the largest layer, 1.9 M MACs per
3 s window. That fits a Cortex-M4/M7 with 128–512 kB of SRAM. Real latency and energy need a deployment with
TensorFlow Lite Micro or CMSIS-NN, which is future work.

**What is the biggest weakness of the project?**
Generalisation to new recording sites: every model, including ours, is near chance on an unseen database, and
per-frequency normalisation did not fix it. This needs more diverse data or domain-invariant training.

**Why keep poor-quality recordings?**
The challenge keeps them, and a deployed device would meet them. The model still reaches 0.887 on them
(90 test recordings), against 0.918 on good-quality ones.
