# faro-cv Technical Report

**Adversarial Perturbation & Patch Robustness via Differentiable Low-Rank Matrix Projection (SVD), 2D Spectral Attenuation (2D-FFT), and Transactional Finite State Governance**

---

## Abstract

`faro-cv` is an open-source computer vision robustness laboratory designed to inspect, quantify, and stress-test adversarial attacks and signal/matrix purification defenses inside a deterministic, reproducible software architecture. Rather than treating preprocessing defenses as black-box heuristics, `faro-cv` implements **100% differentiable PyTorch Truncated SVD** and **2D-FFT radial/band-stop filtering**, couples them with **architecture-aware Grad-CAM attention analysis**, and exposes them to **white-box adaptive attacks (Exact End-to-End Autograd and BPDA)** under a formally specified **transactional Finite State Machine (FSM)**. We enforce strict evaluation hygiene by separating **Prediction Consistency Rate** (across all samples), **Conditional Recovery Rate** (strictly conditioned on samples flipped by the attack, reported as `N/A` when zero samples flip), and **Ground-Truth Classification Accuracy** (for human-labeled datasets). We present both (a) bit-deterministic offline calibration ablations (`n=3` synthetic targets, offline `ResNet-18`, `seed=42`) and (b) a **pretrained cross-architecture evaluation (`ResNet-18` vs. `ViT-B/16`) on 50 real photographs from an Imagenette validation split, five per class across ten ImageNet classes**, quantifying the clean-image purification tax (`-12` to `-26 pp`), matched same-model/same-defense drops under white-box adaptive attacks (e.g., `ViT-B/16` + `2D-FFT Ideal` dropping from `13/50` to `0/50` under `BPDA`, and `ResNet-18` + `SVD (k=28, RGB)` from `4/50` to `1/50` under `Adaptive Exact SVD`), SVD rank trade-offs (`ViT-B/16` PSNR rising from `25.50` to `33.45 dB` as $k$ moves `16 → 128` while PGD-10 top-1 accuracy drops from `14/50` to `1/50`), and localized patch ghosting via a synchronized Grad-CAM failure-case gallery.

---

## 1. Formal Finite State Machine Architecture

Interactive machine-learning laboratories frequently suffer from stale tensor state, illegal out-of-order UI triggers, and non-reproducible partial mutations. `faro-cv` resolves this by governing every experiment session through a guarded deterministic transition system (`src/faro_cv/core/fsm.py`):

$$M = (Q, \Sigma, \delta, q_0, F)$$

- **State Set ($Q$)**: `IDLE`, `MODEL_READY`, `INPUT_LOADED`, `ATTACKING`, `PAUSED`, `ATTACKED`, `PURIFYING`, `PURIFIED`, `EVALUATED`, `ERROR`.
- **Event Alphabet ($\Sigma$)**: `LOAD_MODEL`, `LOAD_INPUT`, `START_ATTACK`, `PAUSE_ATTACK`, `RESUME_ATTACK`, `CANCEL_ATTACK`, `COMPLETE_ATTACK`, `START_PURIFY`, `COMPLETE_PURIFY`, `EVALUATE`, `FAIL`, `RECOVER`, `RESET`.
- **Initial State ($q_0$)**: `IDLE`.
- **Accepting State ($F$)**: `{EVALUATED}`, which intentionally retains outgoing `START_PURIFY` and `START_ATTACK` transitions to support live interactive SVD cutoff scrubbing without redundant attack re-synthesis.

### Transactional Transition Semantics
Every `dispatch(event, mutate=...)` executes atomically:
1. Validate `(current_state, event)` against the single-source-of-truth `TRANSITION_TABLE`.
2. Deep-clone `ExperimentContext` into a staged buffer and apply deterministic downstream invalidation rules.
3. Apply `mutate(staged)` and evaluate every `TransitionGuard` predicate. If any guard fails, `GuardRejectedError` is raised with **zero mutation** to live state.
4. Commit `(state, context)`, update the stable recovery anchor (excluding transient `ATTACKING` / `PURIFYING` / `PAUSED` states so `RECOVER` deterministically restores the last valid checkpoint), append an immutable `TransitionRecord`, and broadcast to WebSocket observers.

---

## 2. Mathematical Formulation of Signal & Matrix Purification

All vision backbones (`ResNet-18`, `MobileNetV3-Small`, `ViT-B/16`) are wrapped in `NormalizedVisionModel`, folding ImageNet channel normalization into `forward()` so that every attack and purification operator operates strictly on pixel-space tensors $X \in [0, 1]^{3 \times H \times W}$.

### 2.1 Truncated SVD & Eckart–Young–Mirsky Projection
For each spatial matrix $X_c \in \mathbb{R}^{H \times W}$ (either RGB per-channel or BT.601 luminance $Y$), the thin Singular Value Decomposition yields $X_c = U \Sigma V^\top$ with singular values $\sigma_1 \ge \sigma_2 \ge \dots \ge \sigma_r \ge 0$, where $r = \min(H, W)$. By the **Eckart–Young–Mirsky theorem**, the optimal rank-$k$ approximation in both Frobenius and spectral norm is:

$$\hat{X}_{c, k} = \sum_{i=1}^{k} \sigma_i u_i v_i^\top = \arg\min_{\operatorname{rank}(Z) \le k} \|X_c - Z\|_F$$

`faro-cv` supports both direct cutoff rank $k$ (controlled interactively via the draggable Scree Plot cutoff line) and adaptive energy thresholding selecting the minimal $k$ satisfying:

$$\frac{\sum_{i=1}^{k} \sigma_i^2}{\sum_{i=1}^{r} \sigma_i^2} \ge \tau$$

#### Numerical Stabilization of Differentiable SVD Jacobians
When evaluating **exact white-box adaptive attacks** through `torch.linalg.svd`, the analytical SVD backward pass (Townsend, 2016) depends on pairwise inverse gaps:

$$F_{ij} = \frac{1}{\sigma_j^2 - \sigma_i^2}, \quad i \neq j$$

On rank-deficient regions (such as smooth skies, synthetic test targets, or constant borders), repeated zero singular values ($\sigma_i = \sigma_j = 0$) trigger exact division by zero and yield `NaN` gradients. `SVDPurification` eliminates this instability by injecting a deterministic $10^{-5}$ Gaussian micro-jitter strictly when `torch.is_grad_enabled() and x.requires_grad` holds. Because $10^{-5} < 0.003\,\text{LSB}$ (for 8-bit imagery), forward pixel fidelity is unaffected while exact white-box autograd remains 100% finite across all inputs.

### 2.2 2D-FFT Radial Spectral Attenuation & Phase Preservation
Let $F(u, v) = \mathcal{F}_{2\text{D}}\{X_c\}(u, v)$ denote the centered 2D Discrete Fourier Transform. To avoid off-grid DC errors on even-length dimensions (e.g., $224 \times 224$), frequency axes are constructed directly from exact DFT bin frequencies `fftshift(fftfreq(n)) / 0.5` normalized by the Nyquist frequency ($0.5$ cycles/pixel), ensuring unit DC gain $H(0, 0) = 1.0$ at bin `(H // 2, W // 2)` and exact Hermitian symmetry $H(+u, +v) = H(-u, -v)$. Defining $\rho(u, v) = \sqrt{f_x^2 + f_y^2} \in [0, \sqrt{2}]$, `FFTPurification` applies a real non-negative transfer function $H(\rho)$:

| Kernel | Transfer Function $H(\rho)$ | Spatial-Domain Property |
|---|---|---|
| **Gaussian** | $\exp\!\left(-\frac{\rho^2}{2 r_c^2}\right)$ | Monotonic decay; zero ringing artifacts |
| **Butterworth** | $\frac{1}{1 + (\rho / r_c)^{2n}}$ | Tunable roll-off steepness via order $n$ |
| **Ideal** | $\mathbf{1}[\rho \le r_c]$ | Hard cutoff; induces visible Gibbs ringing |
| **Band-stop** | $1 - \exp\!\left(-\frac{(\rho - r_c)^2}{2 w^2}\right)$ | Targets narrowband periodic texture artifacts |

Because $H(\rho) \ge 0$ is strictly real, multiplying $F(u,v) \cdot H(\rho)$ attenuates high-frequency spectral power while **exactly preserving Fourier phase $\angle F(u,v)$**, which carries primary geometric edge localization (Oppenheim & Lim, 1981).

---

## 3. Threat Models, Explainability & Metric Separation

1. **Norm-Bounded Perturbations (`FGSM`, `PGD`)**: Single-step and iterative projected gradient ascent/descent bounded in $L_\infty$ or $L_2$ balls with CPU-seeded deterministic initialization for cross-device reproducibility across Apple Silicon MPS and CPU.
2. **Adversarial Patch + Expectation over Transformation (`Patch+EoT`)**: Optimizes a localized $s \times s$ patch in $[0, 1]$ under stochastic affine rotation ($\pm 15^\circ$), scale ($0.92\text{–}1.08\times$), translation jitter ($\pm 4\text{ px}$), and photometric brightness/contrast shifts ($\pm 10\%$).
3. **White-Box Adaptive Evaluation (`AdaptiveDefendedModel`)**: Following Athalye et al. (ICML 2018), any attack can target either the oblivious classifier $f(x)$, the **Exact Adaptive** end-to-end composite $f(g(x))$, or **BPDA** using the Straight-Through Estimator $x + (g(x) - x).\text{detach}()$.
4. **Grad-CAM Attention Shift**: Computes normalized spatial saliency maps for CNN (`ResNet-18`, `MobileNetV3`) and ViT (`ViT-B/16`) backbones and quantifies attention hijacking/recovery via cosine similarity $\cos(L_{\text{clean}}, L_{\text{cand}}) \in [0, 1]$.
5. **Strict Separation of Consistency, Conditional Recovery, and Ground-Truth Accuracy**:
   Conflating samples whose prediction never flipped with genuinely recovered samples inflates apparent defense effectiveness. `faro-cv` therefore reports three separate quantities:
   - **Prediction Consistency Rate**: $\frac{|\{i : \hat{y}_{\text{pur}}^{(i)} = \hat{y}_{\text{clean}}^{(i)}\}|}{N}$ (all samples as denominator).
   - **Conditional Recovery Rate**: $\frac{|\{i : \text{flipped}^{(i)} \land \hat{y}_{\text{pur}}^{(i)} = \hat{y}_{\text{clean}}^{(i)}\}|}{|\{i : \text{flipped}^{(i)}\}|}$ (strictly flipped samples as denominator; reported as `N/A` when 0 samples flipped).
   - **Ground-Truth Accuracy (Clean / Adv / Purified)**: Enabled via `--labels-csv` (`image,class_index`) for real labeled photos so readers can verify whether prediction consistency preserves a *correct* prediction rather than retaining an originally wrong label.

---

## 4. Calibration Suite Results (`n=3`, Offline `ResNet-18`, `seed=42`)

> **Scope & Reproducibility Notice**: The tables below are produced deterministically by `make benchmark` on the **3 built-in synthetic 224×224 calibration targets** (`beacon_target`, `harmonic_grid`, `chromatic_spheres`) using **untrained, deterministically seeded (`seed=42`) `ResNet-18` weights** (full CSV in [benchmark_results.csv](../experiments/results/benchmark_results.csv)). This calibration benchmark validates pipeline determinism, signal/matrix fidelity (PSNR, SSIM, HF spectral attenuation, and adaptive SVD fidelity drop), and white-box gradient flow; it is **not** a substitute for pretrained accuracy evaluation on real labeled photographs. To run on real human-labeled photos with ImageNet pretrained weights, execute:
> ```bash
> .venv/bin/python experiments/benchmark.py --model resnet18 --pretrained --image-dir <dir> --labels-csv <labels.csv>
> ```

### 4.1 Attack × Threat Model × Purification Defense Matrix (`n=3`, Offline `ResNet-18`, `seed=42`)

| Attack | Threat Model | Defense | Flip Rate (ASR) | Consistency (vs. Clean) | Cond. Recovery (on Flipped) | PSNR (dB) | SSIM | $L_\infty / L_2$ | HF Power Before → After (%) | CAM Sim (Adv → Pur) | Pipeline Latency (ms) |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| FGSM ($L_\infty$ 12/255) | Oblivious | SVD ($k=28$, RGB) | 100.0% (3/3) | 0.0% (0/3) | 0.0% (0/3) | 30.55 | 0.7146 | 0.0471 / 18.23 | 2.27 → 0.99 | 0.963 → 0.967 | 8.62 |
| FGSM ($L_\infty$ 12/255) | Oblivious | SVD ($k=28$, Luma Y) | 100.0% (3/3) | 0.0% (0/3) | 0.0% (0/3) | 27.00 | 0.5199 | 0.0471 / 18.23 | 2.27 → 1.92 | 0.963 → 0.965 | 4.68 |
| FGSM ($L_\infty$ 12/255) | Oblivious | 2D-FFT Gaussian ($r=0.35$) | 100.0% (3/3) | 0.0% (0/3) | 0.0% (0/3) | 31.28 | 0.8741 | 0.0471 / 18.23 | 2.27 → 0.13 | 0.963 → 0.966 | 5.41 |
| FGSM ($L_\infty$ 12/255) | Oblivious | Pipeline FFT → SVD | 100.0% (3/3) | 0.0% (0/3) | 0.0% (0/3) | **31.49** | **0.9076** | 0.0471 / 18.23 | 2.27 → 0.08 | 0.963 → 0.968 | 13.52 |
| PGD-10 ($L_\infty$ 12/255) | Oblivious | SVD ($k=28$, RGB) | 100.0% (3/3) | 0.0% (0/3) | 0.0% (0/3) | **33.10** | 0.8281 | 0.0471 / 13.21 | 1.49 → 0.75 | 0.951 → 0.968 | 8.49 |
| PGD-10 ($L_\infty$ 12/255) | Oblivious | SVD ($k=28$, Luma Y) | 100.0% (3/3) | 0.0% (0/3) | 0.0% (0/3) | 29.64 | 0.6581 | 0.0471 / 13.21 | 1.49 → 1.27 | 0.951 → 0.954 | 4.46 |
| PGD-10 ($L_\infty$ 12/255) | Oblivious | 2D-FFT Gaussian ($r=0.35$) | 100.0% (3/3) | 0.0% (0/3) | 0.0% (0/3) | 32.00 | 0.9176 | 0.0471 / 13.21 | 1.49 → 0.10 | 0.951 → 0.968 | 5.35 |
| PGD-10 ($L_\infty$ 12/255) | Oblivious | 2D-FFT Butterworth ($r=0.35$) | 100.0% (3/3) | 0.0% (0/3) | 0.0% (0/3) | 31.63 | 0.9248 | 0.0471 / 13.21 | 1.49 → 0.04 | 0.951 → 0.969 | 5.45 |
| PGD-10 ($L_\infty$ 12/255) | Oblivious | 2D-FFT Ideal ($r=0.35$) | 100.0% (3/3) | 0.0% (0/3) | 0.0% (0/3) | 30.83 | 0.8837 | 0.0471 / 13.21 | 1.49 → 0.00 | 0.951 → 0.968 | 5.17 |
| PGD-10 ($L_\infty$ 12/255) | Oblivious | Pipeline FFT → SVD | 100.0% (3/3) | 0.0% (0/3) | 0.0% (0/3) | 32.05 | **0.9361** | 0.0471 / 13.21 | 1.49 → 0.07 | 0.951 → 0.968 | 13.53 |
| PGD-10 ($L_\infty$ 12/255) | **Adaptive Exact (SVD)** | SVD ($k=28$, RGB) | 100.0% (3/3) | 0.0% (0/3) | 0.0% (0/3) | 29.75 | 0.6724 | 0.0471 / 13.46 | 1.43 → 1.09 | 0.956 → 0.956 | 8.55 |
| PGD-10 ($L_\infty$ 12/255) | **Adaptive Exact (SVD)** | Pipeline FFT → SVD | 100.0% (3/3) | 0.0% (0/3) | 0.0% (0/3) | 31.31 | 0.9058 | 0.0471 / 13.46 | 1.43 → 0.08 | 0.956 → 0.968 | 13.38 |
| PGD-10 ($L_\infty$ 12/255) | **BPDA (FFT Ideal)** | 2D-FFT Ideal ($r=0.35$) | 100.0% (3/3) | 0.0% (0/3) | 0.0% (0/3) | 30.79 | 0.8863 | 0.0471 / 15.59 | 1.87 → 0.00 | 0.952 → 0.968 | 5.25 |
| Patch+EoT (48px, 4×) | Oblivious | SVD ($k=28$, RGB) | 100.0% (3/3) | 0.0% (0/3) | 0.0% (0/3) | 21.05 | 0.8863 | 0.9745 / 36.44 | 4.55 → 3.60 | 0.970 → 0.969 | 7.20 |
| Patch+EoT (48px, 4×) | Oblivious | 2D-FFT Gaussian ($r=0.35$) | 100.0% (3/3) | 33.3% (1/3) | 33.3% (1/3) | **23.88** | **0.9228** | 0.9745 / 36.44 | 4.55 → 0.23 | 0.970 → 0.974 | 5.32 |
| Patch+EoT (48px, 4×) | **Adaptive Exact (SVD)** | SVD ($k=28$, RGB) | 100.0% (3/3) | 0.0% (0/3) | 0.0% (0/3) | 20.89 | 0.8883 | 0.9745 / 36.85 | 4.70 → 3.80 | 0.968 → 0.971 | 7.06 |

### 4.2 SVD Truncation Rank ($k$) Trade-Off Sweep (PGD-10 $L_\infty = 12/255$, `n=3`, Offline `ResNet-18`)

| Rank $k$ | Retained Energy (%) | Mean PSNR (dB) | Mean SSIM | Post-Purify HF Power (%) | CAM Sim (Pur) | Latency (ms) |
|---:|---:|---:|---:|---:|---:|---:|
| 8 | 98.36 | 30.03 | **0.9019** | 0.39 | 0.970 | 8.83 |
| **16** | **98.91** | **33.13** | 0.8851 | 0.53 | 0.969 | 8.97 |
| **28** | **99.18** | **33.10** | 0.8281 | 0.76 | 0.968 | 8.73 |
| 48 | 99.46 | 31.88 | 0.7518 | 1.01 | 0.955 | 9.02 |
| 80 | 99.72 | 30.53 | 0.6782 | 1.25 | 0.954 | 8.97 |
| 128 | 99.92 | 29.67 | 0.6316 | 1.43 | 0.952 | 8.91 |

---

## 5. Pretrained Real-Image Evaluation (`ImageNette val50`, `n=50`, `ResNet-18` vs. `ViT-B/16`)

To evaluate downstream classification accuracy, clean-image degradation, and white-box adaptive behavior on natural photographs, we run `make benchmark-real` (`experiments/prepare_imagenette_subset.py` + `experiments/real_benchmark.py`, `seed=42`) across **50 real photographs from an Imagenette validation split, five per class across ten ImageNet classes** (sourced from `leandrodevai/imagenette-320px-resplit`, `320px / validation`; per-file SHA-256 provenance recorded in [imagenette_val50_manifest.csv](../experiments/results/imagenette_val50_manifest.csv)). Full tables are archived in [imagenette_real_summary.md](../experiments/results/imagenette_real_summary.md) and the accompanying CSVs.

### 5.1 Clean-Image Purification Tax (No Attack, `n=50`)

| Defense | `ResNet-18` Acc (Clean `76.0%`) | `ViT-B/16` Acc (Clean `96.0%`) | Mean PSNR (dB) | Mean SSIM | `ResNet-18` / `ViT-B/16` CAM Sim |
|---|---:|---:|---:|---:|---:|
| `2D-FFT Gaussian (r=0.35)` | **64.0%** (`-12.0 pp`) | **84.0%** (`-12.0 pp`) | 28.62 | **0.8837** | **0.971** / **0.719** |
| `2D-FFT Butterworth (r=0.35)` | 56.0% (`-20.0 pp`) | 80.0% (`-16.0 pp`) | 27.59 | 0.8490 | 0.960 / 0.654 |
| `Pipeline FFT → SVD` | 58.0% (`-18.0 pp`) | 78.0% (`-18.0 pp`) | 26.73 | 0.7876 | 0.951 / 0.582 |
| `SVD (k=28, RGB)` | 54.0% (`-22.0 pp`) | 76.0% (`-20.0 pp`) | **28.98** | 0.8190 | 0.946 / 0.698 |
| `SVD (k=28, Luma Y)` | 54.0% (`-22.0 pp`) | 74.0% (`-22.0 pp`) | **29.03** | 0.8207 | 0.949 / 0.703 |
| `2D-FFT Ideal (r=0.35)` | 50.0% (`-26.0 pp`) | 74.0% (`-22.0 pp`) | 26.36 | 0.7754 | 0.929 / 0.552 |

### 5.2 Oblivious vs. White-Box Adaptive Collapse ($L_\infty = 8/255$ & 48×48px EoT Patch, `n=50`)

| Attack | Threat Model | Defense | `ResNet-18` Adv → Pur Acc (Cond. Rec) | `ViT-B/16` Adv → Pur Acc (Cond. Rec) |
|---|---|---|---|---|
| FGSM (`8/255`) | Oblivious | `Pipeline FFT → SVD` | `4.0% → 22.0%` (`20.0%`, 10/50) | `34.0% → 42.0%` (`18.2%`, 6/33) |
| PGD-10 (`8/255`) | Oblivious | `SVD (k=28, RGB)` | `2.0% → 8.0%` (`8.0%`, 4/50) | `2.0% → 14.0%` (`12.2%`, 6/49) |
| PGD-10 (`8/255`) | Oblivious | `2D-FFT Ideal (r=0.35)` | `2.0% → 18.0%` (`16.0%`, 8/50) | `2.0% → 26.0%` (`24.5%`, 12/49) |
| PGD-10 (`8/255`) | Oblivious | `Pipeline FFT → SVD` | `2.0% → 30.0%` (`26.0%`, 13/50) | `2.0% → 24.0%` (`22.4%`, 11/49) |
| PGD-10 (`8/255`) | **Adaptive Exact (SVD)** | `SVD (k=28, RGB)` | `22.0% → 2.0%` (**`0.0%`**, 0/38) | `26.0% → 0.0%` (**`0.0%`**, 0/37) |
| PGD-10 (`8/255`) | **Adaptive Exact (FFT Gauss)** | `2D-FFT Gaussian (r=0.35)` | `2.0% → 2.0%` (**`0.0%`**, 0/50) | `2.0% → 2.0%` (**`0.0%`**, 0/49) |
| PGD-10 (`8/255`) | **BPDA (FFT Ideal)** | `2D-FFT Ideal (r=0.35)` | `20.0% → 0.0%` (**`0.0%`**, 0/43) | `14.0% → 0.0%` (**`0.0%`**, 0/43) |
| Patch+EoT (`48px, 4×`) | Oblivious | `SVD (k=28, RGB)` | `6.0% → 8.0%` (`4.0%`, 2/50) | `24.0% → 28.0%` (`10.5%`, 4/38) |
| Patch+EoT (`48px, 4×`) | Oblivious | `2D-FFT Gaussian (r=0.35)` | `6.0% → 18.0%` (`14.0%`, 7/50) | **`24.0% → 60.0%`** (**`47.4%`**, 18/38) |
| Patch+EoT (`48px, 4×`) | **Adaptive Exact (SVD)** | `SVD (k=28, RGB)` | `46.0% → 0.0%` (**`0.0%`**, 0/28) | `90.0% → 0.0%` (**`0.0%`**, 0/3) |

### 5.3 SVD Rank ($k$) Accuracy–Fidelity Trade-Off on Real Photos (Oblivious PGD-10 `8/255`, `n=50`)

| Rank $k$ | `ResNet-18` Clean+SVD / PGD+SVD Acc | `ResNet-18` PSNR / SSIM | `ViT-B/16` Clean+SVD / PGD+SVD Acc | `ViT-B/16` PSNR / SSIM |
|---:|---|---|---|---|
| 8 | `6.0% (3/50)` / `4.0% (2/50)` | `22.75 dB` / `0.6220` | `32.0% (16/50)` / `18.0% (9/50)` | `22.71 dB` / `0.6181` |
| **16** | `22.0% (11/50)` / **`12.0% (6/50)`** | `25.59 dB` / `0.7137` | `56.0% (28/50)` / **`28.0% (14/50)`** | `25.50 dB` / `0.7080` |
| 28 | `54.0% (27/50)` / `8.0% (4/50)` | `28.27 dB` / `0.7913` | `76.0% (38/50)` / `14.0% (7/50)` | `28.09 dB` / `0.7845` |
| 48 | `70.0% (35/50)` / `2.0% (1/50)` | `30.92 dB` / `0.8517` | `92.0% (46/50)` / `4.0% (2/50)` | `30.62 dB` / `0.8454` |
| 80 | `70.0% (35/50)` / `2.0% (1/50)` | `32.88 dB` / `0.8840` | `96.0% (48/50)` / `2.0% (1/50)` | `32.58 dB` / `0.8807` |
| 128 | **`76.0% (38/50)`** / `2.0% (1/50)` | **`33.62 dB` / `0.8899`** | **`96.0% (48/50)`** / `2.0% (1/50)` | **`33.45 dB` / `0.8905`** |

### 5.4 Visual Failure-Case Gallery (`docs/assets/failure-case-gallery.png`)

![Real-image adversarial recovery and failure-case gallery](assets/failure-case-gallery.png)

*Grad-CAM target class: each view (clean, adversarial, and purified) computes Grad-CAM with respect to its own top-1 predicted class. Cases 2 and 4 use the same source photograph to compare ResNet-18 and ViT-B/16 (`seed=42`).*

- **Case 1 (`n03445777_hf0006_01`)** · `ResNet-18` · GT `golf ball` (`100.0%`) → Oblivious PGD-10 (`marmot`, `100.0%`, `CAM cos 0.543`) → `2D-FFT Gaussian (r=0.35)`: **`golf ball` (`25.6%`, recovered)** · `PSNR 32.43 dB`, `SSIM 0.904`, `CAM cos 0.997`.
- **Case 2 (`n01440764_hf0016_01`)** · `ResNet-18` · GT `tench` (`99.5%`) → Adaptive Exact SVD PGD-10 (`coho`, `93.1%`, `CAM cos 0.986`) → `SVD (k=28, RGB)`: **`coho` (`100.0%`, misclassified)** · `PSNR 24.62 dB`, `SSIM 0.653`, **`CAM cos 0.954`** (spatial heatmap closely matches the clean map while classification remains wrong).
- **Case 3 (`n01440764_hf0007_00`)** · `ResNet-18` · GT `tench` (`92.2%`) → Oblivious Patch+EoT (`groom`, `99.8%`, `CAM cos 0.932`) → `SVD (k=28, RGB)`: **`groom` (`75.3%`, misclassified)** · `PSNR 19.06 dB`, `SSIM 0.569`, `CAM cos 0.934` (visible horizontal/vertical rank-truncation streaks radiate from the 48×48px patch while misclassification persists).
- **Case 4 (`n01440764_hf0016_01`)** · `ViT-B/16` · GT `tench` (`85.4%`) → Adaptive Exact SVD PGD-10 (`reel`, `36.5%`, `CAM cos 0.151`) → `SVD (k=28, RGB)`: **`gar` (`52.9%`, misclassified)** · `PSNR 24.63 dB`, `SSIM 0.651`, `CAM cos 0.820` (top-1 classification remains wrong even as saliency overlap increases from `0.151` to `0.820`).

---

## 6. Key Scientific Findings, Failure Modes & Limitations

1. **Matched Adaptive Evaluation (Same-Model, Same-Defense Comparisons)**:
   Evaluating identical `(model, defense)` pairs under PGD-10 ($L_\infty = 8/255$) on these 50 validation-split photographs shows a consistent drop from oblivious to white-box adaptive attacks: `ViT-B/16` + `2D-FFT Ideal (r=0.35)` post-purification top-1 accuracy drops from **`13/50 (26.0%)` to `0/50 (0.0%)`** under `BPDA`, `ViT-B/16` + `SVD (k=28, RGB)` drops from **`7/50 (14.0%)` to `0/50 (0.0%)`** under `Adaptive Exact (SVD)`, `ResNet-18` + `2D-FFT Ideal (r=0.35)` drops from **`9/50 (18.0%)` to `0/50 (0.0%)`** under `BPDA`, and `ResNet-18` + `SVD (k=28, RGB)` drops from **`4/50 (8.0%)` to `1/50 (2.0%)`** under `Adaptive Exact (SVD)` (`0%` conditional recovery across all matched adaptive pairs). On `Adaptive Exact (SVD)` inputs, applying `SVD (k=28, RGB)` lowers top-1 accuracy relative to the unpurified adaptive input (`22.0% → 2.0%` on `ResNet-18`, `26.0% → 0.0%` on `ViT-B/16`, and `90.0% → 0.0%` on `ViT-B/16` Patch+EoT), consistent with optimizing the attack directly through the composite operator $f(g(x))$. Under this evaluation setup, oblivious-only testing overestimates defense performance, consistent with Athalye et al. (ICML 2018).
2. **Whole-Image Fidelity (PSNR/SSIM) vs. Downstream Classification Accuracy Across SVD Rank $k$**:
   Across the six tested ranks (`k ∈ {8, 16, 28, 48, 80, 128}`), both backbones achieve their highest oblivious PGD-10 (`8/255`) post-purification top-1 accuracy at **`k=16`** (`ResNet-18`: `6/50 (12.0%)`, dropping to `1/50 (2.0%)` at `k=48, 80, 128`; `ViT-B/16`: `14/50 (28.0%)`, dropping to `2/50 (4.0%)` at `k=48` and `1/50 (2.0%)` at `k=80, 128`). On `ViT-B/16`, increasing rank from `k=16` to `k=128` raises mean PSNR from **`25.50 dB` to `33.45 dB`** (SSIM `0.7080 → 0.8905`; clean SVD accuracy `56.0% → 96.0%`), while post-purification correct count under this oblivious PGD-10 setup drops from **`14/50` to `1/50`**. Selecting a rank purely by whole-image PSNR therefore obscures downstream robustness degradation in this benchmark.
3. **Clean-Image Purification Tax**:
   With zero attack present, `2D-FFT Gaussian (r=0.35)` costs `-12.0 pp` clean accuracy on both backbones (`ResNet-18`: `76.0% → 64.0%`; `ViT-B/16`: `96.0% → 84.0%`), while `SVD (k=28, RGB)` costs `-20.0` to `-22.0 pp` and hard `2D-FFT Ideal (r=0.35)` costs `-22.0` to `-26.0 pp` alongside the lowest clean-image fidelity (`26.36 dB` PSNR, `0.7754` SSIM) — a plausible, though not isolated, consequence of hard-cutoff spectral attenuation and Gibbs ringing.
4. **Global SVD Ghosting vs. 2D-FFT Against Localized Adversarial Patches**:
   Both synthetic calibration (`+2.83 dB` PSNR for `2D-FFT Gaussian`) and real-photo evaluation (`ViT-B/16` oblivious `Patch+EoT`: **`30/50 (60.0%)` post-purification top-1 accuracy** and **`18/38 (47.4%)` conditional recovery** for `2D-FFT Gaussian (r=0.35)`, vs. **`14/50 (28.0%)` accuracy** and **`4/38 (10.5%)` conditional recovery** for global `SVD (k=28, RGB)`) show that global low-rank SVD smears localized high-energy patches across full row/column singular vectors (visible directly in Gallery Case 3)—motivating **block-wise local SVD** or **Robust PCA ($X = L + S$)** as future work.
5. **Chrominance Bypass & Calibration Bounds**:
   In synthetic calibration ablations, luminance-only SVD cuts latency nearly in half yet incurs `-3.46 dB` PSNR (`29.64` vs. `33.10 dB`) as RGB perturbations bypass $C_b / C_r$; on the 50 validation-split photographs across 10 classes, binomial proportions carry standard error up to $\approx \pm 7\%$, and photo membership is verified via SHA-256 manifest rather than exhaustive deduplication against upstream pretraining corpora—so results should be read as a controlled cross-architecture diagnostic rather than a full 50,000-image ImageNet-val certification.

---

## 7. Systems Engineering & Apple Silicon (MPS) Telemetry

To support modern macOS workstations without fragile backend crashes, `faro_cv.core.device.probe_device_capabilities()` executes 16×16 micro-probes at startup for `model_op`, `svd_op`, and `fft_op`. Vision backbones and gradient loops run natively on Apple Silicon `mps` when available, while any complex-valued `fft2` or `svd` operator unsupported by the installed PyTorch MPS backend transparently routes to CPU while preserving the PyTorch Autograd graph and reporting per-operator device placement and millisecond latency in the top instrument bar.

---

## References

- Athalye, A., Carlini, N., & Wagner, D. (2018). *Obfuscated Gradients Give a False Sense of Security: Circumventing Defenses to Adversarial Examples*. ICML.
- Athalye, A., Engstrom, L., Ilyas, A., & Kwok, K. (2018). *Synthesizing Robust Adversarial Examples (EoT)*. ICML.
- Brown, T. B., Mané, D., Roy, A., Abadi, M., & Gilmer, J. (2017). *Adversarial Patch*. NeurIPS Workshop.
- Goodfellow, I. J., Shlens, J., & Szegedy, C. (2015). *Explaining and Harnessing Adversarial Examples*. ICLR.
- Madry, A., Makelov, A., Schmidt, L., Tsipras, D., & Vladu, A. (2018). *Towards Deep Learning Models Resistant to Adversarial Attacks*. ICLR.
- Oppenheim, A. V., & Lim, J. S. (1981). *The Importance of Phase in Signals*. Proceedings of the IEEE.
- Selvaraju, R. R., et al. (2017). *Grad-CAM: Visual Explanations from Deep Networks via Gradient-based Localization*. ICCV.
- Townsend, J. (2016). *Differentiating the Singular Value Decomposition*. Technical Note.
- Wang, Z., Bovik, A. C., Sheikh, H. R., & Simoncelli, E. P. (2004). *Image Quality Assessment: From Error Visibility to Structural Similarity*. IEEE TIP.
