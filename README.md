# CUDA image-processing pipeline: staged vs fused kernels

A small CUDA benchmark that compares two implementations of the same image-processing pipeline and reports GPU-resident time and complete-call time separately.

- **Staged:** three pointwise kernels (preprocess; affine transform with a cached Gaussian row weight; postprocess with a known scale of 2 and clamp) followed by a tile-maximum reduction. 4 kernel launches.
- **Fused:** one pointwise kernel followed by the same tile-maximum reduction. 2 kernel launches.
- Both implementations reuse the same preallocated workspace, so allocation is excluded from timing and the comparison isolates fusion. Both return the same image and per-tile maxima.

## Correctness
Inputs are synthetic, finite FP32 images. Both GPU paths are checked against an independent CPU reference. On the recorded run, 84 pipeline cases and 21 raw tile-max cases passed (`results/colab_t4_2026-12-11/run.log`).

## Measurements
Colab Tesla T4, nvcc 13.0.88, compiled with `-O3 -lineinfo --fmad=false -arch=sm_75`. One run on December 11, 2026 (PST), 30 samples per group, 24 groups, 720 raw timing samples (`samples.csv`; `summary.json` is recomputed from it).

At 4096 x 4096 with `suppress=true`, median over 30 samples:

| Scope | Staged | Fused | Ratio |
|---|---|---|---|
| GPU-resident (CUDA events around all kernels) | 2.2837 ms | 1.1909 ms | 1.92x |
| Complete call (H2D + kernels + full-image D2H + tile D2H, host-timed) | 30.969 ms | 30.005 ms | 1.03x |

The 1.92x is fusion under matched preallocation. The complete-call ranges of the two variants overlap (staged 30.451-33.243 ms, fused 29.341-32.252 ms), so the 1.03x is a small difference from one run.

The recorded run used the same code with Chinese comments; comments were later translated to English with no code changes, so the SHA-256 hashes in results/colab_t4_2026-12-11/metadata.json refer to the pre-translation files.

## Limits
- Synthetic data; no defect-detection model and no detection-accuracy measurement.
- One run; no Nsight Compute and no Compute Sanitizer results.
- Pointwise operations with a known normalization scale. A scale computed from the current image would add a reduction dependency, and a blur would need boundary handling and neighborhood reads.

## Reproduce
Open `CUDA_Image_Processing_Lab.ipynb` in a Colab GPU runtime, or run `python run_colab.py` from this directory on a machine with `nvcc` and `nvidia-smi`. It compiles `image_lab.cu`, runs the tests and benchmark, and writes logs, raw samples and `summary.json` under `results/`.

