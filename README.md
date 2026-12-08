# Softmax: CUDA row-wise softmax kernels on RTX 5060 Ti

Row-wise FP32 softmax over a 128 x 16,384 matrix (2.1M elements, 8 MB), validated against a multithreaded CPU reference.

**Status:** two kernels measured on one GPU. No Nsight Compute counters yet, so differences between kernels are measured but not explained.

## Kernels

| File | Threads / block | Description |
|---|---|---|
| `softmax.cu` | 256 | Switched from single threaded CPU to Multi-threaded CPU validation |
| `softmax.cu` | 256 | Shited the initialization part of matrices which was compute heavy to GPU, resulting in higher utilization and faster response |
| `softmaxTemplate.cu` | 512 | Higher Threads/Block used |

## Setup

| Item | Value |
|---|---|
| GPU | NVIDIA GeForce RTX 5060 Ti (Blackwell, sm_120, 36 SMs), Vast.ai |
| Driver | 595.99.02 (CUDA 13.2 reported). `nvcc` version: [TODO] |
| Shape | 128 rows x 16,384 columns, FP32 |
| Input | Random values, seed 12345 |
| Build | `nvcc -O3 -lineinfo -arch=sm_120 -Xcompiler -fopenmp softmax.cu -o softmax` |

## Results

| Kernel | Input init | Kernel time | Traffic rate* | Max abs error | Validation |
|---|---|---|---|---|---|
| `softmax.cu` | CPU | 39.6 us | 423 GB/s | 1.2e-10 | PASS |
| `softmax.cu` | GPU (Philox) | 39.7 us | 423 GB/s | 1.2e-10 | PASS |
| `softmaxTemplate.cu` | CPU | 13.4 us | 1,252 GB/s | 9.3e-10 | PASS |

\*Minimum traffic divided by time, counting one read and one write of the tensor (16.8 MB). The programs print different byte counts in different versions (4x, 3x and 2x the tensor size), so this table normalizes them to one definition.

`softmaxTemplate.cu` also reports a maximum row-sum error of 1.4e-7 and non-negative outputs.

## Read this before quoting the bandwidth

The tensor is 8 MB, which fits in the GPU's L2 cache. The 5060 Ti's DRAM bandwidth is about 448 GB/s (check NVIDIA's spec sheet), and 1,252 GB/s is well above that. So the faster kernel is running out of cache, and these figures are **not** DRAM bandwidth and should not be compared to the DRAM peak. A DRAM-bound measurement needs inputs far larger than L2, or an L2 flush between iterations. That is on the roadmap.

## What the results show

- `softmaxTemplate.cu` is about 3x faster than `softmax.cu` on this shape. Without profiler counters I do not attribute this to a specific change.
- Moving input initialization to the GPU changes setup time (about 37 us to generate the data), not kernel time (39.66 us vs 39.62 us).
- The CPU reference takes 4 to 7 ms with 32 threads. CPU-to-GPU speedups are not reported as a headline, since they depend on the CPU baseline.

## Harness versions

| Tag | Input init | CPU reference | Notes |
|---|---|---|---|
| v1 | CPU | multithreaded | CPU reference time:- 6.889463e+00 ms CPU Init Time:- |
| v2 | GPU (Philox) | multithreaded | CPU reference time:- 6.291280e+00 ms 3.767680e-02ms Init time reported  |

## Author

Abhiraj Budnur, [@abhiraj-budnur](https://github.com/abhiraj-budnur)
