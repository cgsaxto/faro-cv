# faro-cv Real-Image Pretrained Benchmark (CNN vs. ViT)

- **Generated**: 2026-11-28 07:59 UTC
- **Weights**: ImageNet pretrained
- **Dataset**: 50 real photographs from an Imagenette validation split, five per class across ten ImageNet classes (`n=50` labeled real photographs)
- **Perturbation budget**: $L_\infty = 8/255$ (FGSM / PGD-10) + 48x48px Patch+EoT
- **Seed**: `42`
- **Device (`resnet18`)**: `model=mps, svd=mps, fft=mps`
- **Device (`vit_b_16`)**: `model=mps, svd=mps, fft=mps`

## 1. Clean-Image Purification Tax (No Attack)

| Model | Defense | Clean Acc (%) | Post-Purify Acc (%) | Δ Acc (pp) | Consistency (%) | PSNR (dB) | SSIM | CAM Sim | Latency (ms) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `resnet18` | Clean (No Purification) | 76.0 | 76.0 | 0.0 | 100.0 | ∞ | 1.0000 | 1.000 | 0.00 |
| `resnet18` | SVD (k=28, RGB) | 76.0 | 54.0 | -22.0 | 56.0 | 28.98 | 0.8190 | 0.946 | 16.76 |
| `resnet18` | SVD (k=28, Luma Y) | 76.0 | 54.0 | -22.0 | 56.0 | 29.03 | 0.8207 | 0.949 | 8.10 |
| `resnet18` | 2D-FFT Gaussian (r=0.35) | 76.0 | 64.0 | -12.0 | 74.0 | 28.62 | 0.8837 | 0.971 | 13.78 |
| `resnet18` | 2D-FFT Butterworth (r=0.35) | 76.0 | 56.0 | -20.0 | 64.0 | 27.59 | 0.8490 | 0.960 | 10.89 |
| `resnet18` | 2D-FFT Ideal (r=0.35) | 76.0 | 50.0 | -26.0 | 56.0 | 26.36 | 0.7754 | 0.929 | 9.83 |
| `resnet18` | Pipeline FFT->SVD | 76.0 | 58.0 | -18.0 | 60.0 | 26.73 | 0.7876 | 0.951 | 20.40 |
| `vit_b_16` | Clean (No Purification) | 96.0 | 96.0 | 0.0 | 100.0 | ∞ | 1.0000 | 1.000 | 0.00 |
| `vit_b_16` | SVD (k=28, RGB) | 96.0 | 76.0 | -20.0 | 78.0 | 28.98 | 0.8190 | 0.698 | 11.43 |
| `vit_b_16` | SVD (k=28, Luma Y) | 96.0 | 74.0 | -22.0 | 76.0 | 29.03 | 0.8207 | 0.703 | 7.08 |
| `vit_b_16` | 2D-FFT Gaussian (r=0.35) | 96.0 | 84.0 | -12.0 | 86.0 | 28.62 | 0.8837 | 0.719 | 10.67 |
| `vit_b_16` | 2D-FFT Butterworth (r=0.35) | 96.0 | 80.0 | -16.0 | 82.0 | 27.59 | 0.8490 | 0.654 | 10.57 |
| `vit_b_16` | 2D-FFT Ideal (r=0.35) | 96.0 | 74.0 | -22.0 | 74.0 | 26.36 | 0.7754 | 0.552 | 9.89 |
| `vit_b_16` | Pipeline FFT->SVD | 96.0 | 78.0 | -18.0 | 78.0 | 26.73 | 0.7876 | 0.582 | 20.50 |

## 2. Adversarial Robustness & White-Box Adaptive Collapse Matrix

| Model | Attack | Threat Model | Defense | Clean Acc (%) | Adv Acc (%) | Pur Acc (%) | Flip Rate (ASR) | Cond. Recovery | PSNR (dB) | SSIM | CAM Sim (Adv→Pur) |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `resnet18` | FGSM (Linf 8/255) | Oblivious | SVD (k=28, RGB) | 76.0 | 4.0 | 8.0 | 100.0% (50/50) | 8.0% (4/50) | 27.60 | 0.7606 | 0.829 → 0.898 |
| `resnet18` | FGSM (Linf 8/255) | Oblivious | SVD (k=28, Luma Y) | 76.0 | 4.0 | 8.0 | 100.0% (50/50) | 6.0% (3/50) | 26.99 | 0.7194 | 0.829 → 0.888 |
| `resnet18` | FGSM (Linf 8/255) | Oblivious | 2D-FFT Gaussian (r=0.35) | 76.0 | 4.0 | 4.0 | 100.0% (50/50) | 2.0% (1/50) | 27.85 | 0.8373 | 0.829 → 0.873 |
| `resnet18` | FGSM (Linf 8/255) | Oblivious | Pipeline FFT->SVD | 76.0 | 4.0 | 22.0 | 100.0% (50/50) | 20.0% (10/50) | 26.32 | 0.7632 | 0.829 → 0.897 |
| `resnet18` | PGD-10 (Linf 8/255) | Oblivious | SVD (k=28, RGB) | 76.0 | 2.0 | 8.0 | 100.0% (50/50) | 8.0% (4/50) | 28.27 | 0.7913 | 0.837 → 0.898 |
| `resnet18` | PGD-10 (Linf 8/255) | Oblivious | SVD (k=28, Luma Y) | 76.0 | 2.0 | 6.0 | 100.0% (50/50) | 6.0% (3/50) | 27.79 | 0.7595 | 0.837 → 0.887 |
| `resnet18` | PGD-10 (Linf 8/255) | Oblivious | 2D-FFT Gaussian (r=0.35) | 76.0 | 2.0 | 4.0 | 100.0% (50/50) | 2.0% (1/50) | 28.23 | 0.8618 | 0.837 → 0.852 |
| `resnet18` | PGD-10 (Linf 8/255) | Oblivious | 2D-FFT Butterworth (r=0.35) | 76.0 | 2.0 | 10.0 | 100.0% (50/50) | 6.0% (3/50) | 27.31 | 0.8315 | 0.837 → 0.885 |
| `resnet18` | PGD-10 (Linf 8/255) | Oblivious | 2D-FFT Ideal (r=0.35) | 76.0 | 2.0 | 18.0 | 100.0% (50/50) | 16.0% (8/50) | 26.12 | 0.7580 | 0.837 → 0.899 |
| `resnet18` | PGD-10 (Linf 8/255) | Oblivious | Pipeline FFT->SVD | 76.0 | 2.0 | 30.0 | 100.0% (50/50) | 26.0% (13/50) | 26.53 | 0.7756 | 0.837 → 0.910 |
| `resnet18` | PGD-10 (Linf 8/255) | Adaptive Exact (SVD) | SVD (k=28, RGB) | 76.0 | 22.0 | 2.0 | 76.0% (38/50) | 0.0% (0/38) | 27.76 | 0.7631 | 0.905 → 0.866 |
| `resnet18` | PGD-10 (Linf 8/255) | Adaptive Exact (SVD) | Pipeline FFT->SVD | 76.0 | 22.0 | 2.0 | 76.0% (38/50) | 0.0% (0/38) | 26.45 | 0.7679 | 0.905 → 0.854 |
| `resnet18` | PGD-10 (Linf 8/255) | Adaptive Exact (FFT Gauss) | 2D-FFT Gaussian (r=0.35) | 76.0 | 2.0 | 2.0 | 100.0% (50/50) | 0.0% (0/50) | 27.96 | 0.8494 | 0.862 → 0.853 |
| `resnet18` | PGD-10 (Linf 8/255) | Adaptive Exact (FFT Gauss) | Pipeline FFT->SVD | 76.0 | 2.0 | 2.0 | 100.0% (50/50) | 0.0% (0/50) | 26.36 | 0.7678 | 0.862 → 0.857 |
| `resnet18` | PGD-10 (Linf 8/255) | BPDA (FFT Ideal) | 2D-FFT Ideal (r=0.35) | 76.0 | 20.0 | 0.0 | 86.0% (43/50) | 0.0% (0/43) | 26.09 | 0.7549 | 0.902 → 0.834 |
| `resnet18` | PGD-10 (Linf 8/255) | BPDA (FFT Ideal) | 2D-FFT Gaussian (r=0.35) | 76.0 | 20.0 | 0.0 | 86.0% (43/50) | 0.0% (0/43) | 28.17 | 0.8555 | 0.902 → 0.858 |
| `resnet18` | Patch+EoT (48px, 4x) | Oblivious | SVD (k=28, RGB) | 76.0 | 6.0 | 8.0 | 100.0% (50/50) | 4.0% (2/50) | 19.84 | 0.7105 | 0.857 → 0.821 |
| `resnet18` | Patch+EoT (48px, 4x) | Oblivious | 2D-FFT Gaussian (r=0.35) | 76.0 | 6.0 | 18.0 | 100.0% (50/50) | 14.0% (7/50) | 21.79 | 0.8395 | 0.857 → 0.872 |
| `resnet18` | Patch+EoT (48px, 4x) | Oblivious | Pipeline FFT->SVD | 76.0 | 6.0 | 20.0 | 100.0% (50/50) | 16.0% (8/50) | 21.27 | 0.7352 | 0.857 → 0.876 |
| `resnet18` | Patch+EoT (48px, 4x) | Adaptive Exact (SVD) | SVD (k=28, RGB) | 76.0 | 46.0 | 0.0 | 56.0% (28/50) | 0.0% (0/28) | 19.71 | 0.7039 | 0.925 → 0.855 |
| `resnet18` | Patch+EoT (48px, 4x) | Adaptive Exact (SVD) | Pipeline FFT->SVD | 76.0 | 46.0 | 20.0 | 56.0% (28/50) | 0.0% (0/28) | 21.80 | 0.7338 | 0.925 → 0.890 |
| `vit_b_16` | FGSM (Linf 8/255) | Oblivious | SVD (k=28, RGB) | 96.0 | 34.0 | 40.0 | 66.0% (33/50) | 12.1% (4/33) | 27.11 | 0.7407 | 0.493 → 0.524 |
| `vit_b_16` | FGSM (Linf 8/255) | Oblivious | SVD (k=28, Luma Y) | 96.0 | 34.0 | 44.0 | 66.0% (33/50) | 18.2% (6/33) | 26.61 | 0.7044 | 0.493 → 0.525 |
| `vit_b_16` | FGSM (Linf 8/255) | Oblivious | 2D-FFT Gaussian (r=0.35) | 96.0 | 34.0 | 40.0 | 66.0% (33/50) | 9.1% (3/33) | 27.48 | 0.8201 | 0.493 → 0.549 |
| `vit_b_16` | FGSM (Linf 8/255) | Oblivious | Pipeline FFT->SVD | 96.0 | 34.0 | 42.0 | 66.0% (33/50) | 18.2% (6/33) | 26.04 | 0.7478 | 0.493 → 0.514 |
| `vit_b_16` | PGD-10 (Linf 8/255) | Oblivious | SVD (k=28, RGB) | 96.0 | 2.0 | 14.0 | 98.0% (49/50) | 12.2% (6/49) | 28.09 | 0.7845 | 0.432 → 0.479 |
| `vit_b_16` | PGD-10 (Linf 8/255) | Oblivious | SVD (k=28, Luma Y) | 96.0 | 2.0 | 10.0 | 98.0% (49/50) | 8.2% (4/49) | 27.67 | 0.7551 | 0.432 → 0.457 |
| `vit_b_16` | PGD-10 (Linf 8/255) | Oblivious | 2D-FFT Gaussian (r=0.35) | 96.0 | 2.0 | 14.0 | 98.0% (49/50) | 12.2% (6/49) | 28.11 | 0.8568 | 0.432 → 0.458 |
| `vit_b_16` | PGD-10 (Linf 8/255) | Oblivious | 2D-FFT Butterworth (r=0.35) | 96.0 | 2.0 | 22.0 | 98.0% (49/50) | 20.4% (10/49) | 27.21 | 0.8266 | 0.432 → 0.439 |
| `vit_b_16` | PGD-10 (Linf 8/255) | Oblivious | 2D-FFT Ideal (r=0.35) | 96.0 | 2.0 | 26.0 | 98.0% (49/50) | 24.5% (12/49) | 26.04 | 0.7535 | 0.432 → 0.459 |
| `vit_b_16` | PGD-10 (Linf 8/255) | Oblivious | Pipeline FFT->SVD | 96.0 | 2.0 | 24.0 | 98.0% (49/50) | 22.4% (11/49) | 26.45 | 0.7721 | 0.432 → 0.473 |
| `vit_b_16` | PGD-10 (Linf 8/255) | Adaptive Exact (SVD) | SVD (k=28, RGB) | 96.0 | 26.0 | 0.0 | 74.0% (37/50) | 0.0% (0/37) | 27.78 | 0.7644 | 0.514 → 0.489 |
| `vit_b_16` | PGD-10 (Linf 8/255) | Adaptive Exact (SVD) | Pipeline FFT->SVD | 96.0 | 26.0 | 16.0 | 74.0% (37/50) | 5.4% (2/37) | 26.45 | 0.7674 | 0.514 → 0.442 |
| `vit_b_16` | PGD-10 (Linf 8/255) | Adaptive Exact (FFT Gauss) | 2D-FFT Gaussian (r=0.35) | 96.0 | 2.0 | 2.0 | 98.0% (49/50) | 0.0% (0/49) | 27.86 | 0.8466 | 0.494 → 0.465 |
| `vit_b_16` | PGD-10 (Linf 8/255) | Adaptive Exact (FFT Gauss) | Pipeline FFT->SVD | 96.0 | 2.0 | 6.0 | 98.0% (49/50) | 4.1% (2/49) | 26.28 | 0.7643 | 0.494 → 0.483 |
| `vit_b_16` | PGD-10 (Linf 8/255) | BPDA (FFT Ideal) | 2D-FFT Ideal (r=0.35) | 96.0 | 14.0 | 0.0 | 86.0% (43/50) | 0.0% (0/43) | 25.94 | 0.7463 | 0.471 → 0.488 |
| `vit_b_16` | PGD-10 (Linf 8/255) | BPDA (FFT Ideal) | 2D-FFT Gaussian (r=0.35) | 96.0 | 14.0 | 2.0 | 86.0% (43/50) | 0.0% (0/43) | 27.99 | 0.8493 | 0.471 → 0.502 |
| `vit_b_16` | Patch+EoT (48px, 4x) | Oblivious | SVD (k=28, RGB) | 96.0 | 24.0 | 28.0 | 76.0% (38/50) | 10.5% (4/38) | 20.08 | 0.7188 | 0.479 → 0.500 |
| `vit_b_16` | Patch+EoT (48px, 4x) | Oblivious | 2D-FFT Gaussian (r=0.35) | 96.0 | 24.0 | 60.0 | 76.0% (38/50) | 47.4% (18/38) | 22.02 | 0.8401 | 0.479 → 0.599 |
| `vit_b_16` | Patch+EoT (48px, 4x) | Oblivious | Pipeline FFT->SVD | 96.0 | 24.0 | 52.0 | 76.0% (38/50) | 42.1% (16/38) | 21.49 | 0.7364 | 0.479 → 0.532 |
| `vit_b_16` | Patch+EoT (48px, 4x) | Adaptive Exact (SVD) | SVD (k=28, RGB) | 96.0 | 90.0 | 0.0 | 6.0% (3/50) | 0.0% (0/3) | 19.77 | 0.7040 | 0.802 → 0.531 |
| `vit_b_16` | Patch+EoT (48px, 4x) | Adaptive Exact (SVD) | Pipeline FFT->SVD | 96.0 | 90.0 | 56.0 | 6.0% (3/50) | 33.3% (1/3) | 21.99 | 0.7330 | 0.802 → 0.471 |

## 3. SVD Rank (k) Accuracy vs. Fidelity Trade-Off (PGD Linf 8/255 Oblivious)

| Model | Rank k | Retained Energy (%) | Clean + SVD Acc (%) | PGD + SVD Acc (%) | Cond. Recovery (%) | PSNR (dB) | SSIM | CAM Sim (Pur) | Latency (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `resnet18` | 8 | 96.86 | 6.0 | 4.0 | 4.0 | 22.75 | 0.6220 | 0.851 | 10.75 |
| `resnet18` | 16 | 98.25 | 22.0 | 12.0 | 14.0 | 25.59 | 0.7137 | 0.883 | 11.67 |
| `resnet18` | 28 | 99.03 | 54.0 | 8.0 | 8.0 | 28.27 | 0.7913 | 0.898 | 11.71 |
| `resnet18` | 48 | 99.54 | 70.0 | 2.0 | 0.0 | 30.92 | 0.8517 | 0.845 | 11.49 |
| `resnet18` | 80 | 99.83 | 70.0 | 2.0 | 0.0 | 32.88 | 0.8840 | 0.848 | 11.53 |
| `resnet18` | 128 | 99.96 | 76.0 | 2.0 | 0.0 | 33.62 | 0.8899 | 0.840 | 11.61 |
| `vit_b_16` | 8 | 96.88 | 32.0 | 18.0 | 16.3 | 22.71 | 0.6181 | 0.481 | 11.80 |
| `vit_b_16` | 16 | 98.27 | 56.0 | 28.0 | 26.5 | 25.50 | 0.7080 | 0.482 | 11.84 |
| `vit_b_16` | 28 | 99.06 | 76.0 | 14.0 | 12.2 | 28.09 | 0.7845 | 0.479 | 11.90 |
| `vit_b_16` | 48 | 99.56 | 92.0 | 4.0 | 2.0 | 30.62 | 0.8454 | 0.488 | 11.63 |
| `vit_b_16` | 80 | 99.84 | 96.0 | 2.0 | 0.0 | 32.58 | 0.8807 | 0.443 | 11.96 |
| `vit_b_16` | 128 | 99.97 | 96.0 | 2.0 | 0.0 | 33.45 | 0.8905 | 0.434 | 11.71 |
