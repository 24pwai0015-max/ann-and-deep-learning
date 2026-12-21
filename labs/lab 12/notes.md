# Lab 12 Study Notes — Inception V1 (GoogLeNet)

**Course:** CS-316L Artificial Neural Networks & Deep Learning Lab (Fall 2026)  
**Student:** Muhammad Arsalan (`24PWAI0015`, Section AI)  
**Instructor:** Lecturer Hasib Shamshad  

---

## 1. Core Concept: Why the Inception Module Exists

In a conventional CNN, you must choose a single spatial kernel size (`3×3`, `5×5`, or pooling) at every layer. Visual features in natural images appear at multiple spatial scales simultaneously (fine edges alongside broader object parts). **Inception V1 (GoogLeNet)** solves this by placing **four parallel branches** side by side inside a single **Inception module** and concatenating their outputs along the channel dimension:

1. **`1×1` convolution branch:** captures cross-channel combinations at a single pixel.
2. **`3×3` convolution branch:** captures medium-scale local spatial patterns.
3. **`5×5` convolution branch:** captures wider spatial context.
4. **`3×3` max-pooling branch (stride 1, `same` padding):** preserves strong local activations across space.

Because all four branches use `padding="same"` and `strides=1`, their spatial dimensions `(H, W)` match exactly, allowing `layers.Concatenate()` to stack their feature maps along the channel axis.

---

## 2. The Bottleneck Problem & 1×1 Dimension Reduction

Running `3×3` and `5×5` convolutions directly on deep feature maps is prohibitively expensive, and passing a raw `MaxPooling2D` output straight into concatenation appends *all* input channels unchanged.

Consider **Module 3a** from Table 1 of Szegedy et al. (2015), whose input tensor has shape `28 × 28 × 192` and filter counts `(f1=64, f3_reduce=96, f3=128, f5_reduce=16, f5=32, pool_proj=32)`:

| Design | Output Channels | Parameters | Multiply-Adds (MACs) |
| :--- | :---: | :---: | :---: |
| Naive (no `1×1` reduction) | `64 + 128 + 32 + 192 = 416` | `387,296` | `303,464,448` |
| With `1×1` reduction | `64 + 128 + 32 + 32 = 256` | `163,696` | `128,049,152` |
| **Savings** | **−160 channels** | **2.4× fewer** | **2.4× fewer** |

### Why 1×1 Convolutions Save So Much Compute
For the `5×5` branch on `192` input channels producing `32` output channels:
- **Naive `5×5`:** `5 × 5 × 192 × 32 = 153,600` weights (`120.4 M` MACs at `28×28`).
- **Reduced `1×1 → 5×5` (bottleneck = 16):**
  - `1×1` projection: `1 × 1 × 192 × 16 = 3,072` weights
  - `5×5` convolution: `5 × 5 × 16 × 32 = 12,800` weights
  - **Total:** `15,872` weights — a **9.7× reduction** in that branch alone, plus an extra ReLU non-linearity.

For the pooling branch, adding a `1×1` projection (`pool_proj = 32`) shrinks `192` pooled channels down to `32`, keeping the concatenated output narrow (`256` instead of `416`) so the next module stays cheap as well.

---

## 3. Step-by-Step Lab Tasks (Reproducible Guide)

Follow these steps in `Lab_12_InceptionV1.ipynb` (either in Google Colab or local Python with `tensorflow`, `numpy`, and `matplotlib`):

### Task 1 — Prepare the Controlled CIFAR-10 Subset
- Fix `SEED = 42` for NumPy, Python, and TensorFlow.
- Load `cifar10` (`32×32×3`, 10 classes) and select fixed random subsets: `2,000` training, `500` validation, `1,000` held-out test images, normalized to `[0, 1]`.

### Task 2 — Implement `conv()` and `inception_module()`
- Build a helper `conv(x, filters, kernel, strides=1, use_bn=True)` applying `Conv2D(..., padding="same", use_bias=not use_bn)` → optional `BatchNormalization` → `ReLU`.
- Implement `inception_module(..., reduce=True, use_bn=True, width=1.0)` supporting both **Naive** (`reduce=False`) and **Inception V1** (`reduce=True`) modes, scaling filter counts by `width` while keeping a floor of 4 filters (`max(4, round(c * width))`).

### Task 3 — Inspect Full-Size GoogLeNet Topology (No Training)
- Encode all 9 modules (`3a`–`5b`) from Table 1 of Szegedy et al. (2015).
- Build `build_googlenet_full(input_shape=(224, 224, 3), classes=1000)` with `use_bn=False`, `GlobalAveragePooling2D`, `Dropout(0.4)`, and a 1,000-way softmax head (omitting the two auxiliary classifiers).
- Verify its size: **`6,998,552` parameters** (`1,581.6 M` Conv2D MACs across 9 Inception modules).

### Task 4 — Run the Instant Module 3a 1×1 Reduction Demo
- Instantiate `single_module(reduce=False)` and `single_module(reduce=True)` on a `(28, 28, 192)` input at `width=1.0`.
- Implement `count_macs(model)` summing `k_h × k_w × C_in × C_out × H_out × W_out` over all `Conv2D` layers.
- Confirm that `1×1` reductions cut parameters (`387,296 → 163,696`) and MACs (`303.5 M → 128.0 M`) by **2.4×** while narrowing the output from `416` to `256` channels.

### Task 5 — Train and Compare Three Compact Models on CIFAR-10
Using a shared lightweight stem (`Conv 3×3/1 (32)` → `Conv 3×3/2 (64)`), `WIDTH = 0.25`, `Adam(1e-3)`, `BATCH_SIZE = 64`, `EPOCHS = 5`, and `SEED = 42`, train and evaluate:
1. **`PlainCNN` (Control):** two stages of stacked `3×3` convolutions matching stage widths (`64` and `120` filters).
2. **`NaiveInception`:** four Inception modules (`3a, 3b | MaxPool | 4a, 4b`) with `reduce=False`.
3. **`InceptionV1`:** the exact same four modules with `reduce=True`.

### Task 6 — Export Results & Interpret Honestly
Save `inception_results.csv`, `validation_accuracy_curves.png`, and `accuracy_vs_parameters.png` into `lab12_inception_v1_results/`, then analyze:
- **Parameter & compute scaling:** Over four modules, `InceptionV1` uses `110,050` parameters (`6.2×` fewer than `NaiveInception`'s `685,610`, `2.7×` fewer than `PlainCNN`'s `294,810`) and `17.9 M` MACs (`4.4×` fewer than `NaiveInception`'s `78.5 M`, `2.1×` fewer than `PlainCNN`'s `37.2 M`).
- **MACs vs. CPU wall-clock time:** `InceptionV1` (`108.1 s`) is slightly slower than `PlainCNN` (`96.6 s`) on CPU despite doing `2.1×` fewer MACs because multi-branch concatenation and many small `1×1` layers increase memory traffic and kernel-launch overhead.
- **Accuracy & BatchNorm caution:** Training accuracy rises steadily (`53.5%` PlainCNN, `39.8%` NaiveInception, `51.7%` InceptionV1), whereas held-out test accuracy sits below 10-class chance (`8.5%–8.8%`) with elevated test losses (`3.5368–5.2984`). With only `160` mini-batch updates (`5` epochs × `32` batches/epoch) and default `BatchNormalization(momentum=0.99)`, moving mean/variance statistics lag behind rapidly shifting batch statistics (`0.99^160 ≈ 0.20` initial bias remaining), causing near-constant inference predictions. Always compare compute/parameter efficiency here and increase training budget (or lower BN momentum / train longer) before judging accuracy rankings.

---

## 4. Rebuilding the Report PDF

From inside `labs/lab 12/`:
```powershell
& "D:\5th sem\ann & deep learning\venv\Scripts\python.exe" build_report.py
```
This verifies all metrics against `lab12_inception_v1_results/inception_results.csv` and `run_metadata.json`, regenerates the 300-dpi figures, and builds `Muhammad_Arsalan_24PWAI0015_ANN_Lab_12.pdf`.
