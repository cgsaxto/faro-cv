# faro-cv

**Interactive Computer Vision Signal Purification & Adversarial Robustness Laboratory**

**Live Study (Zero Backend):** [https://faro-cv.vercel.app](https://faro-cv.vercel.app) — synthetic denoising & detail-loss workbench (Clean, Noisy, SVD, 2D-FFT, seeds `42 / 123 / 999`, synchronized ROIs).
**Real-Image Pretrained Failure Gallery:** [Jump to Gallery & Matched Benchmark](#failure-case-and-recovery-gallery) — `ResNet-18` vs. `ViT-B/16` on 50 Imagenette validation-split photographs ($L_\infty = 8/255$ & 48×48px EoT patches).

> **Key Findings:**
> - **Controlled Denoising vs. Detail Trade-Off (`Harmonic Grid`, `seed=42`, Gaussian `σ=0.08`):** 2D-FFT Gaussian (`r=0.35`) achieves higher overall PSNR (**29.37 vs. 26.51 dB**), while Truncated SVD (`k=28`) keeps thin-line local contrast closer to the clean reference (**100.9% vs. 84.6%**). Verify directly in the [live study](https://faro-cv.vercel.app) via the **Amber Detail ROI** vs. **Green Reference ROI**.
> - **Real-Image Pretrained Evaluation (`ImageNette val50`, `ResNet-18` vs. `ViT-B/16`, $L_\infty=8/255$):** On 50 real photographs from an Imagenette validation split (five per class across ten ImageNet classes), matched same-model, same-defense PGD-10 evaluations drop sharply under white-box adaptive attacks — e.g., `ViT-B/16` + `2D-FFT Ideal (r=0.35)` post-purification top-1 accuracy drops from **13/50 (26.0%)** (Oblivious) to **0/50 (0.0%)** (`BPDA`), and `ResNet-18` + `SVD (k=28, RGB)` drops from **4/50 (8.0%)** (Oblivious) to **1/50 (2.0%)** (`Adaptive Exact SVD`). Against oblivious 48×48px EoT patches on `ViT-B/16`, `2D-FFT Gaussian (r=0.35)` reaches **30/50 (60.0%)** post-purification top-1 accuracy with **18/38 (47.4%)** conditional recovery on flipped samples (vs. **14/50 (28.0%)** accuracy and **4/38 (10.5%)** conditional recovery for global `SVD (k=28, RGB)`).

`faro-cv` (*Faro*: Spanish for lighthouse/beacon) investigates how **Linear Algebra (Differentiable Truncated SVD)** and **2D Signal Processing (2D-FFT Radial Filtering)** attenuate image noise and adversarial perturbations—and **what exact fine details each method sacrifices in return**—inside a transactional **Finite State Machine (FSM)** and a zero-scroll desktop scientific workbench.

---

## Controlled Study: What Details Do SVD and 2D-FFT Lose While Denoising?

To make the denoising vs. detail-preservation trade-off directly inspectable, both `SVD-only (k=28)` and `2D-FFT Gaussian (r=0.35)` receive the **exact same noisy input** (fixed-seed Gaussian noise `σ=0.08`, `seed=42`) on two **Synthetic calibration images** (`224×224`). For each image, we magnify a pre-selected **Reference ROI** (green box, measuring luminance residual standard deviation `output − clean`) and a **Target Detail ROI** (amber box, measuring thin-line or sharp-edge luminance contrast `ΔL` and its ratio relative to the clean reference) at `5×` nearest-neighbor scale. The 2D-FFT kernel uses an exact centered DFT grid (`fftshift(fftfreq(n)) / 0.5`) with unit DC gain (`H(0,0) = 1.0`) and symmetric `(+f, -f)` weights.

![Controlled SVD vs. 2D-FFT denoising and detail-preservation comparison on Synthetic calibration images](docs/assets/detail-tradeoff-comparison.png)
*Synthetic calibration images (`harmonic_grid`, `beacon_target`, 224×224) under identical Gaussian noise (`σ=0.08`, `seed=42`). Reproducible via `make detail-study`.*

| Synthetic Calibration Image | Target Thin Feature | Method | PSNR (dB) | SSIM | Ref ROI Residual σ | Feature ΔL (Y) | Contrast Retained | Approx. Pipeline Latency (CPU, incl. diagnostics) |
|---|---|---|---:|---:|---:|---:|---:|---:|
| `harmonic_grid` | Horizontal reticle line (`y=110..113`) | Noisy (Unprocessed) | 21.92 | 0.3630 | 0.0528 | 0.2540 | 100.0% | — |
| `harmonic_grid` | Horizontal reticle line (`y=110..113`) | SVD-only (`k=28`) | 26.51 | 0.5940 | 0.0303 | 0.2560 | **100.9%** | ~8.4 ms |
| `harmonic_grid` | Horizontal reticle line (`y=110..113`) | 2D-FFT Gaussian (`r=0.35`) | **29.37** | **0.8329** | **0.0156** | 0.2148 | 84.6% | **~5.3 ms** |
| `beacon_target` | Lighthouse slit (`x=109..115, y=94..105`) | Noisy (Unprocessed) | 22.08 | 0.2512 | 0.0521 | 0.6309 | 96.5% | — |
| `beacon_target` | Lighthouse slit (`x=109..115, y=94..105`) | SVD-only (`k=28`) | 26.25 | 0.4647 | 0.0325 | 0.6309 | **96.5%** | ~8.4 ms |
| `beacon_target` | Lighthouse slit (`x=109..115, y=94..105`) | 2D-FFT Gaussian (`r=0.35`) | **28.16** | **0.7266** | **0.0156** | 0.5610 | 85.8% | **~5.3 ms** |

*CPU timings are reported as means after 5 warm-up runs: 20 timed runs for the primary seed (`42`) and 5 timed runs for each additional seed (`123`, `999`). See [detail_tradeoff.csv](experiments/results/detail_tradeoff.csv) and [detail_tradeoff_summary.md](experiments/results/detail_tradeoff_summary.md) for the exact mean latency of each configuration.*

### Factual Observations
- **Whole-image fidelity, Reference ROI residual & pipeline latency favor 2D-FFT Gaussian (`r=0.35`)**: Across both synthetic calibration images, 2D-FFT Gaussian achieves higher PSNR (`+1.91` to `+2.86 dB`), higher SSIM (`+0.24` to `+0.26`), roughly half the Reference ROI luminance residual (`σ=0.0156` vs. `0.0303–0.0325`), and lower full-pipeline CPU latency (`~5.3 ms` vs. `~8.4 ms`, including workbench spectral/SVD diagnostics).
- **Local contrast on these two pre-selected thin features favors SVD-only (`k=28`)**: Under these two specified features and fixed filter parameters (`k=28`, `r=0.35`), SVD keeps local luminance contrast closer to the clean reference (`96.5%–100.9%` at `seed=42`; confirmed across `seed=123` and `seed=999` in [detail_tradeoff_summary.md](experiments/results/detail_tradeoff_summary.md)), whereas isotropic 2D-FFT low-pass filtering reduces feature contrast to `83.8%–87.9%` across all three seeds.
- **No single operator dominates**: Choosing between SVD and 2D-FFT trades overall residual smoothness and pipeline runtime against local edge contrast on axis-aligned thin features.

**Reproduce & Inspect**: [Experiment Script](experiments/detail_tradeoff_study.py) · [Raw CSV (3 Seeds)](experiments/results/detail_tradeoff.csv) · [Markdown Summary (incl. Seeds 123 & 999)](experiments/results/detail_tradeoff_summary.md)

---

## Interactive Instrument Workbench

`faro-cv` pairs a **FastAPI + WebSocket** backend with a zero-scroll **Next.js 15 / React 19** desktop instrument (`Schibsted Grotesk` + `Fragment Mono`) featuring a synchronized 3-column **11×11 lossless pixel loupe** (click to lock + arrow keys to step `1px`), a **60fps draggable SVD singular value cutoff line**, a **2D-FFT log-magnitude spectrum analyzer**, and synchronized **Grad-CAM** overlays.

### Synchronized 3-Column 11×11 Pixel Loupe & Interactive SVD Cutoff Line
![faro-cv PGD + Synchronized 11x11 Pixel Loupe + SVD Cutoff Scree Plot](docs/assets/workbench-pgd-loupe.png)

### Adversarial Patch + EoT, White-Box Adaptive Penetration & Synchronized Grad-CAM Overlay
![faro-cv Adversarial Patch + EoT + Adaptive Attack + Grad-CAM](docs/assets/workbench-patch-gradcam.png)

---

## Core Engineering & Adversarial Capabilities

- **Formal Transactional FSM (`src/faro_cv/core/fsm.py`)**: Models every session as a guarded 5-tuple $M = (Q, \Sigma, \delta, q_0, F)$ with atomic rollback on guard failure, deterministic error recovery anchors, immutable audit history, WebSocket observer hooks, time-travel snapshots, and canonical Mermaid export (`make fsm-diagram`).
- **Perturbation, Physical Patch & White-Box Adaptive Attacks (`src/faro_cv/attacks/`)**:
  - `FGSM` & `PGD` ($L_\infty / L_2$, targeted/untargeted, live step-by-step WebSocket streaming).
  - `Adversarial Patch + EoT` (localized patches optimized under stochastic rotation, scale, translation, and photometric jitter).
  - **White-Box Adaptive Evaluation (`Exact` & `BPDA`)**: Differentiates end-to-end through `f(g(x))`—including $10^{-5}$ jitter stabilization against zero singular-value Jacobian degeneracies—or applies Straight-Through BPDA to expose obfuscated gradients.
- **Differentiable Matrix & Spectral Purification (`src/faro_cv/defenses/`)**: Truncated SVD (rank $k$ or cumulative energy $\tau$; RGB or BT.601 Luminance $Y$), 2D-FFT radial/band-stop filtering (Gaussian, Butterworth, Ideal, Band-stop; phase preservation), and composite `FFT → SVD` / `SVD → FFT` chains.
- **Cross-Architecture Grad-CAM & Split Evaluation Metrics (`src/faro_cv/analysis/`)**: Supports `ResNet-18`, `MobileNetV3-Small`, and `ViT-B/16` spatial Grad-CAM overlays, strictly separating **Flip Rate (ASR)**, **Prediction Consistency Rate** (all samples), **Conditional Recovery Rate** (flipped samples only; `N/A` if 0 flipped), and optional **Ground-Truth Accuracy** (`--labels-csv`).

---

## Real-Image Pretrained Benchmark: CNN (`ResNet-18`) vs. ViT (`ViT-B/16`) on `ImageNette val50`

To evaluate downstream classification accuracy and white-box adaptive robustness beyond synthetic calibration targets, we benchmark ImageNet-pretrained **`ResNet-18`** and **`ViT-B/16`** on **50 real photographs from an Imagenette validation split, five per class across ten ImageNet classes** (sourced from `leandrodevai/imagenette-320px-resplit`, `320px / validation`, with per-file SHA-256 provenance recorded in [imagenette_val50_manifest.csv](experiments/results/imagenette_val50_manifest.csv)) under $L_\infty = 8/255$ perturbations and 48×48px localized EoT patches.

### Failure-Case and Recovery Gallery

![Real-image adversarial recovery and failure-case gallery on ImageNette val50](docs/assets/failure-case-gallery.png)

*Note on Grad-CAM target class: for each view (clean, adversarial, and purified), Grad-CAM is computed with respect to that view's own top-1 predicted class. Cases 2 and 4 use the same source photograph to compare ResNet-18 and ViT-B/16. Reproducible via `make benchmark-real` (`seed=42`, verified against the published SHA-256 manifest).*

- **Case 1 (`n03445777_hf0006_01`)** · `ResNet-18` · GT `golf ball` (`100.0%`) → Oblivious PGD-10 (`marmot`, `100.0%`, `CAM cos 0.543`) → `2D-FFT Gaussian (r=0.35)`: **`golf ball` (`25.6%`, recovered)** · `PSNR 32.43 dB`, `SSIM 0.904`, `CAM cos 0.997` — saliency shifts off the ball onto the background under attack and returns to the ball after Gaussian filtering.
- **Case 2 (`n01440764_hf0016_01`)** · `ResNet-18` · GT `tench` (`99.5%`) → Adaptive Exact SVD PGD-10 (`coho`, `93.1%`, `CAM cos 0.986`) → `SVD (k=28, RGB)`: **`coho` (`100.0%`, misclassified)** · `PSNR 24.62 dB`, `SSIM 0.653`, **`CAM cos 0.954`** — purified Grad-CAM remains closely aligned with the clean heatmap (`0.954`), yet the top-1 classification is still wrong at `100.0%` confidence.
- **Case 3 (`n01440764_hf0007_00`)** · `ResNet-18` · GT `tench` (`92.2%`) → Oblivious Patch+EoT (`groom`, `99.8%`, `CAM cos 0.932`) → `SVD (k=28, RGB)`: **`groom` (`75.3%`, misclassified)** · `PSNR 19.06 dB`, `SSIM 0.569`, `CAM cos 0.934` — global rank-28 SVD leaves visible horizontal and vertical streaks radiating from the 48×48px patch while misclassification persists.
- **Case 4 (`n01440764_hf0016_01`)** · `ViT-B/16` · GT `tench` (`85.4%`) → Adaptive Exact SVD PGD-10 (`reel`, `36.5%`, `CAM cos 0.151`) → `SVD (k=28, RGB)`: **`gar` (`52.9%`, misclassified)** · `PSNR 24.63 dB`, `SSIM 0.651`, `CAM cos 0.820` — even after patch-token saliency partially re-aligns with the clean map (`0.151 → 0.820`), the adaptive attack still forces a wrong top-1 class.

### Selected Matched Comparisons (`n=50` Validation-Split Photos, $L_\infty = 8/255$, `seed=42`)

| Model | Evaluation Setting | Threat Model | Defense | Clean Acc | Adv Acc | Purified Top-1 Acc | Cond. Recovery (on Flipped) | PSNR (dB) | SSIM |
|---|---|---|---|---:|---:|---:|---:|---:|---:|
| `ResNet-18` | Clean Purification Tax | None | `2D-FFT Gaussian (r=0.35)` | 76.0% | — | **64.0% (32/50)** (`-12.0 pp`) | — | 28.62 | **0.8837** |
| `ResNet-18` | Clean Purification Tax | None | `SVD (k=28, RGB)` | 76.0% | — | 54.0% (27/50) (`-22.0 pp`) | — | **28.98** | 0.8190 |
| `ResNet-18` | PGD-10 (`8/255`) | Oblivious | `SVD (k=28, RGB)` | 76.0% | 2.0% | 8.0% (4/50) | 8.0% (4/50) | 28.27 | 0.7913 |
| `ResNet-18` | PGD-10 (`8/255`) | **Adaptive Exact (SVD)** | `SVD (k=28, RGB)` | 76.0% | 22.0% | **2.0% (1/50)** | 0.0% (0/38) | 27.76 | 0.7631 |
| `ResNet-18` | PGD-10 (`8/255`) | Oblivious | `2D-FFT Ideal (r=0.35)` | 76.0% | 2.0% | 18.0% (9/50) | 16.0% (8/50) | 26.12 | 0.7580 |
| `ResNet-18` | PGD-10 (`8/255`) | **BPDA (FFT Ideal)** | `2D-FFT Ideal (r=0.35)` | 76.0% | 20.0% | **0.0% (0/50)** | 0.0% (0/43) | 26.09 | 0.7549 |
| `ResNet-18` | PGD-10 (`8/255`) | Oblivious | `Pipeline FFT → SVD` | 76.0% | 2.0% | **30.0% (15/50)** | 26.0% (13/50) | 26.53 | 0.7756 |
| `ViT-B/16` | Clean Purification Tax | None | `2D-FFT Gaussian (r=0.35)` | 96.0% | — | **84.0% (42/50)** (`-12.0 pp`) | — | 28.62 | **0.8837** |
| `ViT-B/16` | Clean Purification Tax | None | `SVD (k=28, RGB)` | 96.0% | — | 76.0% (38/50) (`-20.0 pp`) | — | **28.98** | 0.8190 |
| `ViT-B/16` | PGD-10 (`8/255`) | Oblivious | `SVD (k=28, RGB)` | 96.0% | 2.0% | 14.0% (7/50) | 12.2% (6/49) | 28.09 | 0.7845 |
| `ViT-B/16` | PGD-10 (`8/255`) | **Adaptive Exact (SVD)** | `SVD (k=28, RGB)` | 96.0% | 26.0% | **0.0% (0/50)** | 0.0% (0/37) | 27.78 | 0.7644 |
| `ViT-B/16` | PGD-10 (`8/255`) | Oblivious | `2D-FFT Ideal (r=0.35)` | 96.0% | 2.0% | 26.0% (13/50) | 24.5% (12/49) | 26.04 | 0.7535 |
| `ViT-B/16` | PGD-10 (`8/255`) | **BPDA (FFT Ideal)** | `2D-FFT Ideal (r=0.35)` | 96.0% | 14.0% | **0.0% (0/50)** | 0.0% (0/43) | 25.94 | 0.7463 |
| `ViT-B/16` | Patch+EoT (`48px, 4×`) | Oblivious | `2D-FFT Gaussian (r=0.35)` | 96.0% | 24.0% | **60.0% (30/50)** | **47.4% (18/38)** | **22.02** | **0.8401** |
| `ViT-B/16` | Patch+EoT (`48px, 4×`) | Oblivious | `SVD (k=28, RGB)` | 96.0% | 24.0% | 28.0% (14/50) | 10.5% (4/38) | 20.08 | 0.7188 |

### Empirical Takeaways (Real Photos)
1. **Oblivious vs. White-Box Adaptive Evaluation (Matched Same-Model, Same-Defense Pairs)**: Comparing identical `(model, defense)` pairs under PGD-10 (`8/255`), post-purification top-1 accuracy drops from **`13/50 (26.0%)` to `0/50 (0.0%)`** on `ViT-B/16` + `2D-FFT Ideal (r=0.35)` (`BPDA`), from **`7/50 (14.0%)` to `0/50 (0.0%)`** on `ViT-B/16` + `SVD (k=28, RGB)` (`Adaptive Exact SVD`), from **`9/50 (18.0%)` to `0/50 (0.0%)`** on `ResNet-18` + `2D-FFT Ideal (r=0.35)` (`BPDA`), and from **`4/50 (8.0%)` to `1/50 (2.0%)`** on `ResNet-18` + `SVD (k=28, RGB)` (`Adaptive Exact SVD`), with `0%` conditional recovery across all matched adaptive pairs. Under this evaluation setup, oblivious-only testing consistently overestimates defense performance.
2. **Clean-Accuracy Purification Tax**: With zero attack present, `2D-FFT Gaussian (r=0.35)` imposes the smallest accuracy tax (`-12.0 pp` on both backbones), while `SVD (k=28, RGB)` costs `-20.0` to `-22.0 pp` and hard `2D-FFT Ideal (r=0.35)` costs `-22.0` to `-26.0 pp`.
3. **Whole-Image PSNR vs. Downstream Classification Accuracy Across SVD Rank $k$**: Across the six tested ranks (`k ∈ {8, 16, 28, 48, 80, 128}`), both models achieve their highest oblivious PGD-10 (`8/255`) post-purification accuracy at **`k=16`** (`ResNet-18`: `6/50 (12.0%)`, dropping to `1/50 (2.0%)` at `k=48, 80, 128`; `ViT-B/16`: `14/50 (28.0%)`, dropping to `2/50 (4.0%)` at `k=48` and `1/50 (2.0%)` at `k=80, 128`). On `ViT-B/16`, increasing rank from `k=16` to `k=128` raises mean PSNR from **`25.50 dB` to `33.45 dB`** (and clean SVD accuracy from `56.0%` to `96.0%`), while post-purification top-1 correct count under this PGD-10 setup drops from **`14/50` to `1/50`** — illustrating how whole-image PSNR and downstream classification robustness can diverge across operating points.
4. **Localized Patches (`Patch+EoT 48px, 4×`)**: Against oblivious 48×48px EoT patches on `ViT-B/16` (`12/50, 24.0%` unpurified adversarial accuracy), `2D-FFT Gaussian (r=0.35)` reaches **`30/50 (60.0%)` post-purification top-1 accuracy** with **`18/38 (47.4%)` conditional recovery** on flipped samples (`CAM cos 0.479 → 0.599`), compared with **`14/50 (28.0%)` accuracy** and **`4/38 (10.5%)` conditional recovery** for global `SVD (k=28, RGB)`, which introduces visible row/column ghosting streaks.

**Reproduce & Inspect**: [Dataset Preparation CLI](experiments/prepare_imagenette_subset.py) · [Real-Image Benchmark CLI](experiments/real_benchmark.py) · [Full Cross-Architecture Summary](experiments/results/imagenette_real_summary.md) · Raw CSVs: [real_results](experiments/results/imagenette_real_results.csv) · [clean_tax](experiments/results/imagenette_clean_tax.csv) · [rank_sweep](experiments/results/imagenette_rank_sweep.csv)

---

## Adversarial Calibration Findings (`n=3` Synthetic Targets, Offline `ResNet-18`, `seed=42`)

> **Scope note**: The deterministic adversarial ablation (`make benchmark`) runs on `n=3` unlabeled synthetic 224×224 calibration targets with offline deterministically seeded (`seed=42`) `ResNet-18` weights to verify pipeline reproducibility, signal-domain purification trade-offs, and white-box adaptive gradient flow. Classification accuracy on real photos should be evaluated with `--pretrained --image-dir <dir> --labels-csv <labels.csv>`. Full split tables are in [docs/TECHNICAL_REPORT.md](docs/TECHNICAL_REPORT.md) and [experiments/results/benchmark_results.csv](experiments/results/benchmark_results.csv).

1. **Matched Adaptive Evaluation (Synthetic Calibration)**: Against oblivious PGD-10 (`L∞ = 12/255`, `n=3`), RGB SVD (`k=28`) achieves `33.10 dB` PSNR / `0.8281` SSIM and halves HF energy (`1.50% → 0.76%`). Under **Exact Adaptive** PGD-10 differentiating directly through `f(g(x))`, SVD fidelity drops to `29.75 dB` PSNR / `0.6724` SSIM with `76%` of HF perturbation surviving (`1.44% → 1.10%`).
2. **Chrominance Bypass**: Luminance-only SVD (`k=28`, BT.601 $Y$) is ~1.9× faster (`~4.8 ms` vs. `~9.2 ms`), but incurs a `-3.46 dB` PSNR / `-0.170` SSIM drop (`29.64 dB` / `0.6581`) on RGB PGD-10 because perturbations in $C_b / C_r$ bypass luminance projection.
3. **Global SVD vs. Localized Patches**: Against 48×48px EoT patches (`n=3`), `2D-FFT Gaussian` (`23.88 dB` PSNR / `0.9227` SSIM, HF `4.56% → 0.23%`, conditional recovery `1/3`) outperforms global `SVD` (`21.05 dB` / `0.8863`, HF `4.56% → 3.60%`, conditional recovery `0/3`), which exhibits row/column rank-truncation ghosting streaks.

---

## Repository Structure

```text
faro-cv/
├── src/faro_cv/
│   ├── core/          # Transactional FSM, ExperimentContext, Pydantic schemas, MPS probe, LabSession
│   ├── models/        # NormalizedVisionModel wrapper & ResNet-18 / MobileNetV3 / ViT-B/16 registry
│   ├── attacks/       # FGSM, PGD, Adversarial Patch + EoT, AdaptiveDefendedModel (Exact & BPDA)
│   ├── defenses/      # Differentiable Truncated SVD, 2D-FFT radial/band-stop, composite pipelines
│   ├── analysis/      # PSNR, SSIM, Lp norms, CNN/ViT Grad-CAM & split consistency/recovery metrics
│   └── api/           # FastAPI REST & WebSocket workbench server + lossless PNG/colormap encoders
├── web/               # Next.js 15 + React 19 + Tailwind zero-scroll scientific instrument UI
├── experiments/       # Detail trade-off, offline calibration & pretrained ImageNette benchmarks + CSVs
├── tests/             # Strict pytest suite (FSM, attacks, defenses, adaptive, Grad-CAM, API, benchmarks)
├── docs/              # Architecture specification, Technical Report, comparison & failure-case figures
├── .github/workflows/ # CI pipeline (ruff, mypy --strict, pytest, Next.js typecheck & build)
├── Makefile           # Single-command setup, verification, studies, and dev server targets
└── pyproject.toml     # Build metadata, dependencies, ruff, mypy, pytest configuration
```

---

## Quickstart

Requires **Python 3.11+** (Apple Silicon ARM64 recommended on macOS) and **Node.js 20+**.

```bash
# 1. Create .venv and install full ML (PyTorch MPS), FastAPI, and dev tools
make setup-all

# 2. Install Next.js workbench dependencies
npm --prefix web install

# 3. Run full backend quality gate (ruff, mypy --strict, pytest + coverage)
make check

# 4. Reproduce the controlled SVD vs. 2D-FFT detail trade-off figure & CSV
make detail-study

# 5. Reproduce the pretrained ResNet-18 & ViT-B/16 ImageNette val50 benchmark + gallery
make benchmark-real

# 6. Launch backend (127.0.0.1:8000) and frontend (localhost:3000) in separate terminals
make dev-api
make dev-web
```

---

## Documentation

- **Real-Image Pretrained Benchmark (`ResNet-18` vs. `ViT-B/16`, `ImageNette val50`)**: [experiments/results/imagenette_real_summary.md](experiments/results/imagenette_real_summary.md) · [Provenance Manifest](experiments/results/imagenette_val50_manifest.csv)
- **SVD vs. 2D-FFT Detail Trade-Off Summary**: [experiments/results/detail_tradeoff_summary.md](experiments/results/detail_tradeoff_summary.md)
- **Technical Report & Adversarial Ablations**: [docs/TECHNICAL_REPORT.md](docs/TECHNICAL_REPORT.md)
- **System Architecture & FSM Specification**: [docs/architecture.md](docs/architecture.md)
- **Raw Benchmark CSVs**: [imagenette_real_results.csv](experiments/results/imagenette_real_results.csv) · [imagenette_clean_tax.csv](experiments/results/imagenette_clean_tax.csv) · [imagenette_rank_sweep.csv](experiments/results/imagenette_rank_sweep.csv) · [detail_tradeoff.csv](experiments/results/detail_tradeoff.csv) · [benchmark_results.csv](experiments/results/benchmark_results.csv)

---

## License

Released under the [MIT License](LICENSE).
