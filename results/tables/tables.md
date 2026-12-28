**ScanNet, average of 6 sequences (capacity 30k)**

| Method | ATE (cm) ↓ | PSNR (dB) ↑ | SSIM ↑ | LPIPS ↓ | #G (k) ↓ |
| --- | ---: | ---: | ---: | ---: | ---: |
| MonoGS | 12.62 | 24.87 | 0.839 | 0.333 | 61.7 |
| + LightGaussian | 15.87 | 24.63 | 0.837 | 0.337 | 28.8 |
| + PUP 3D-GS | 15.77 | 24.36 | 0.831 | 0.350 | 28.4 |
| **+ CapaSplat** | 11.76 | 25.33 | 0.847 | 0.313 | 28.4 |

**TUM RGB-D, average of 3 sequences (capacity 16k)**

| Method | ATE (cm) ↓ | PSNR (dB) ↑ | SSIM ↑ | LPIPS ↓ | #G (k) ↓ |
| --- | ---: | ---: | ---: | ---: | ---: |
| MonoGS | 1.62 | 24.39 | 0.804 | 0.233 | 30.5 |
| + LightGaussian | 1.47 | 23.78 | 0.795 | 0.251 | 14.0 |
| + PUP 3D-GS | 1.55 | 23.65 | 0.791 | 0.262 | 14.3 |
| **+ CapaSplat** | 1.55 | 24.17 | 0.803 | 0.239 | 13.6 |

**SplaTAM, average of fr1/desk, fr3/office, 0059, 0207 (capacity 500k / 1200k)**

| Method | #G (k) ↓ | ATE (cm) ↓ | PSNR (dB) ↑ | MS-SSIM ↑ | LPIPS ↓ |
| --- | ---: | ---: | ---: | ---: | ---: |
| SplaTAM | 1845 | 5.03 | 20.88 | 0.814 | 0.251 |
| **+ CapaSplat** | 848 | 4.86 | 20.85 | 0.814 | 0.257 |

**Memory and speed, TUM RGB-D fr2/xyz and fr3/office (NVIDIA L4)**

| Method | #G (k) ↓ | Map (MB) ↓ | Mapping VRAM (GB) ↓ | Tracking FPS ↑ | Time (min) ↓ |
| --- | ---: | ---: | ---: | ---: | ---: |
| MonoGS | 30.1 | 2.05 | 0.63 | 2.06 | 57.7 |
| + LightGaussian | 13.7 | 0.93 | 0.40 | 2.10 | 53.9 |
| **+ CapaSplat** | 13.0 | 0.88 | 0.39 | 2.13 | 52.1 |

**Memory and speed, ScanNet 0000, 5578 frames (RTX 2000 Ada)**

| Method | #G (k) ↓ | Map (MB) ↓ | Mapping VRAM (GB) ↓ | Tracking FPS ↑ | Time (min) ↓ |
| --- | ---: | ---: | ---: | ---: | ---: |
| MonoGS | 66.4 | 4.52 | 1.74 | 2.72 | 101.9 |
| + LightGaussian | 29.1 | 1.98 | 0.70 | 3.01 | 94.6 |
| **+ CapaSplat** | 28.9 | 1.96 | 0.73 | 3.01 | 92.0 |

**Ablation on fr1/desk (capacity 16k, before refinement)**

| Configuration | #G (k) ↓ | ATE (cm) ↓ | PSNR (dB) ↑ | SSIM ↑ | LPIPS ↓ |
| --- | ---: | ---: | ---: | ---: | ---: |
| MonoGS | 31.1 | 1.50 | 18.94 | 0.713 | 0.323 |
| capacity, lowest opacity first | 16.0 | 1.44 | 18.94 | 0.714 | 0.329 |
| + density control for a sliding window | 14.4 | 1.41 | 18.83 | 0.710 | 0.330 |
| + removal by value | 9.3 | 1.43 | 18.40 | 0.692 | 0.371 |
| + archive of past views | 14.8 | 1.45 | 19.04 | 0.710 | 0.328 |
| + in-place recycling (full method) | 14.7 | 1.46 | 19.19 | 0.714 | 0.320 |
