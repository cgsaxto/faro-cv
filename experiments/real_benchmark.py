"""Pretrained cross-architecture evaluation & visual failure-case gallery on real photos.

Evaluates ImageNet-pretrained CNN (``ResNet-18``) and Vision Transformer (``ViT-B/16``)
classifiers on a deterministic labeled natural-image dataset (e.g., ImageNette ``val50``),
quantifying four core computer-vision and adversarial-robustness questions:

1. **Clean-Image Purification Tax**: How much clean ground-truth accuracy each SVD / 2D-FFT
   operator sacrifices when no adversarial perturbation is present.
2. **Oblivious vs. White-Box Adaptive Collapse** (Athalye et al., ICML 2018): Whether
   accuracy recovery under oblivious attacks survives end-to-end differentiable attacks
   (``Adaptive Exact`` through SVD / 2D-FFT Gaussian) and ``BPDA`` (through 2D-FFT Ideal).
3. **CNN vs. Vision Transformer Sensitivity**: How convolutional (`ResNet-18`) and
   patch-attention (`ViT-B/16`) architectures respond to global low-rank projection,
   spectral attenuation, and localized 48x48px EoT patches.
4. **SVD Rank (k) Accuracy-Fidelity Trade-Off & Visual Failure Gallery**: Connects low-level
   fidelity (PSNR/SSIM) to downstream semantic accuracy and renders concrete Grad-CAM
   visual failure cases into ``docs/assets/failure-case-gallery.png``.

Usage:
    .venv/bin/python experiments/real_benchmark.py \\
        --image-dir data/imagenette_val50/images \\
        --labels-csv data/imagenette_val50/labels.csv
"""

from __future__ import annotations

import argparse
import csv
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont
from torch import Tensor

from faro_cv.analysis.explainability import compute_attention_similarity, compute_gradcam
from faro_cv.analysis.metrics import compute_psnr, compute_ssim
from faro_cv.api.imaging import SAMPLE_PRESETS, generate_preset_tensor, pil_to_chw_tensor
from faro_cv.core.runner import LabSession
from faro_cv.core.types import AttackConfig, DefenseConfig, FFTParams, SVDParams
from faro_cv.defenses.pipeline import build_defense
from faro_cv.models.registry import infer_tensor


@dataclass(frozen=True, slots=True)
class CleanTaxRow:
    """Clean-image accuracy & fidelity impact of applying a defense with zero attack."""

    model: str
    defense: str
    samples: int
    labeled_samples: int
    clean_accuracy: float | None
    purified_clean_accuracy: float | None
    accuracy_delta_pp: float | None
    prediction_consistency_rate: float
    mean_psnr_db: float
    mean_ssim: float
    mean_cam_sim: float
    mean_purify_ms: float


@dataclass(frozen=True, slots=True)
class RealMatrixRow:
    """Aggregated attack x threat-model x defense metrics on labeled real images."""

    model: str
    attack: str
    threat_model: str
    defense: str
    samples: int
    flipped_count: int
    consistent_count: int
    conditional_recovered_count: int
    attack_success_rate: float
    prediction_consistency_rate: float
    conditional_recovery_rate: float | None
    labeled_samples: int
    clean_accuracy: float | None
    adversarial_accuracy: float | None
    purified_accuracy: float | None
    mean_psnr_db: float
    mean_ssim: float
    mean_hf_before: float
    mean_hf_after: float
    mean_cam_sim_adv: float
    mean_cam_sim_pur: float
    mean_purify_ms: float


@dataclass(frozen=True, slots=True)
class RealRankSweepRow:
    """SVD rank k sweep connecting PSNR/SSIM to clean and post-attack ground-truth accuracy."""

    model: str
    rank_k: int
    samples: int
    retained_energy_pct: float
    clean_purified_accuracy: float | None
    pgd_purified_accuracy: float | None
    pgd_conditional_recovery_rate: float | None
    mean_psnr_db: float
    mean_ssim: float
    mean_cam_sim_pur: float
    mean_purify_ms: float


@dataclass(frozen=True, slots=True)
class GalleryCase:
    """Concrete visual case (tensors + Grad-CAMs + labels) rendered into the failure gallery."""

    tag: str
    title: str
    subtitle: str
    model_id: str
    image_name: str
    true_label: str
    clean_pred: str
    clean_prob: float
    adv_pred: str
    adv_prob: float
    pur_pred: str
    pur_prob: float
    recovered_ground_truth: bool
    psnr_db: float
    ssim: float
    cam_sim_adv: float
    cam_sim_pur: float
    clean_tensor: Tensor
    adv_tensor: Tensor
    pur_tensor: Tensor
    clean_cam: Tensor
    adv_cam: Tensor
    pur_cam: Tensor


def _load_ground_truth_csv(labels_csv: Path | None) -> tuple[dict[str, int], dict[str, str]]:
    if labels_csv is None:
        return {}, {}
    idx_map: dict[str, int] = {}
    name_map: dict[str, str] = {}
    with labels_csv.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            img_key = (row.get("image") or "").strip()
            cls_raw = (row.get("class_index") or "").strip()
            label_raw = (row.get("label") or "").strip()
            if not img_key or not cls_raw:
                continue
            cls_idx = int(cls_raw)
            idx_map[img_key] = cls_idx
            idx_map[Path(img_key).stem] = cls_idx
            if label_raw:
                name_map[img_key] = label_raw
                name_map[Path(img_key).stem] = label_raw
    return idx_map, name_map


def _load_images(
    image_dir: Path | None,
    *,
    labels_map: dict[str, int],
    label_names: dict[str, str],
    size: int = 224,
    max_images: int | None = None,
) -> list[tuple[str, Tensor, int | None, str]]:
    if image_dir is None:
        items = [
            (
                preset_id,
                generate_preset_tensor(preset_id, size=size),
                labels_map.get(preset_id),
                label_names.get(preset_id, preset_id),
            )
            for preset_id in SAMPLE_PRESETS
        ]
        return items[:max_images] if max_images is not None else items

    valid_exts = {".png", ".jpg", ".jpeg", ".webp"}
    paths = sorted(p for p in image_dir.iterdir() if p.is_file() and p.suffix.lower() in valid_exts)
    if not paths:
        raise ValueError(f"No PNG/JPG/WEBP images found in '{image_dir}'.")
    if max_images is not None:
        paths = paths[:max_images]

    loaded: list[tuple[str, Tensor, int | None, str]] = []
    for path in paths:
        gt = labels_map.get(path.name, labels_map.get(path.stem))
        gt_name = label_names.get(path.name, label_names.get(path.stem, f"class_{gt}"))
        with Image.open(path) as img:
            loaded.append((path.stem, pil_to_chw_tensor(img, size=size), gt, gt_name))
    return loaded


def _real_defense_suite() -> list[tuple[str, DefenseConfig]]:
    return [
        ("SVD (k=28, RGB)", DefenseConfig(kind="svd", svd=SVDParams(rank_k=28))),
        (
            "SVD (k=28, Luma Y)",
            DefenseConfig(kind="svd", svd=SVDParams(rank_k=28, channel_mode="luminance")),
        ),
        (
            "2D-FFT Gaussian (r=0.35)",
            DefenseConfig(kind="fft", fft=FFTParams(filter_type="gaussian", cutoff_radius=0.35)),
        ),
        (
            "2D-FFT Butterworth (r=0.35)",
            DefenseConfig(
                kind="fft",
                fft=FFTParams(filter_type="butterworth", cutoff_radius=0.35, butterworth_order=2),
            ),
        ),
        (
            "2D-FFT Ideal (r=0.35)",
            DefenseConfig(kind="fft", fft=FFTParams(filter_type="ideal", cutoff_radius=0.35)),
        ),
        (
            "Pipeline FFT->SVD",
            DefenseConfig(
                kind="pipeline",
                svd=SVDParams(rank_k=28),
                fft=FFTParams(filter_type="gaussian", cutoff_radius=0.35),
                pipeline_order=("fft", "svd"),
            ),
        ),
    ]


def _real_attack_suite(
    adaptive_svd: DefenseConfig,
    adaptive_fft_gauss: DefenseConfig,
    adaptive_fft_ideal: DefenseConfig,
    *,
    epsilon: float = 8.0 / 255.0,
    fast: bool = False,
) -> list[tuple[str, str, AttackConfig]]:
    eps_num = round(epsilon * 255.0)
    step_size = epsilon / 4.0
    pgd_steps = 4 if fast else 10
    patch_steps = 6 if fast else 16
    eot_n = 2 if fast else 4
    return [
        (
            f"FGSM (Linf {eps_num}/255)",
            "Oblivious",
            AttackConfig(kind="fgsm", norm="linf", epsilon=epsilon, steps=1),
        ),
        (
            f"PGD-{pgd_steps} (Linf {eps_num}/255)",
            "Oblivious",
            AttackConfig(
                kind="pgd",
                norm="linf",
                epsilon=epsilon,
                step_size=step_size,
                steps=pgd_steps,
            ),
        ),
        (
            f"PGD-{pgd_steps} (Linf {eps_num}/255)",
            "Adaptive Exact (SVD)",
            AttackConfig(
                kind="pgd",
                norm="linf",
                epsilon=epsilon,
                step_size=step_size,
                steps=pgd_steps,
                adaptive_mode="exact",
                adaptive_defense=adaptive_svd,
            ),
        ),
        (
            f"PGD-{pgd_steps} (Linf {eps_num}/255)",
            "Adaptive Exact (FFT Gauss)",
            AttackConfig(
                kind="pgd",
                norm="linf",
                epsilon=epsilon,
                step_size=step_size,
                steps=pgd_steps,
                adaptive_mode="exact",
                adaptive_defense=adaptive_fft_gauss,
            ),
        ),
        (
            f"PGD-{pgd_steps} (Linf {eps_num}/255)",
            "BPDA (FFT Ideal)",
            AttackConfig(
                kind="pgd",
                norm="linf",
                epsilon=epsilon,
                step_size=step_size,
                steps=pgd_steps,
                adaptive_mode="bpda",
                adaptive_defense=adaptive_fft_ideal,
            ),
        ),
        (
            f"Patch+EoT (48px, {eot_n}x)",
            "Oblivious",
            AttackConfig(
                kind="patch_eot",
                steps=patch_steps,
                patch_size=48,
                patch_x=88,
                patch_y=76,
                eot_samples=eot_n,
            ),
        ),
        (
            f"Patch+EoT (48px, {eot_n}x)",
            "Adaptive Exact (SVD)",
            AttackConfig(
                kind="patch_eot",
                steps=patch_steps,
                patch_size=48,
                patch_x=88,
                patch_y=76,
                eot_samples=eot_n,
                adaptive_mode="exact",
                adaptive_defense=adaptive_svd,
            ),
        ),
    ]


def evaluate_clean_purification_tax(
    session: LabSession,
    images: list[tuple[str, Tensor, int | None, str]],
    defenses: list[tuple[str, DefenseConfig]],
    *,
    model_id: str,
) -> list[CleanTaxRow]:
    """Measure accuracy and fidelity impact of applying each defense directly to clean images."""
    loaded = session.model
    if loaded is None:
        raise RuntimeError("Session model must be loaded before evaluating clean tax.")

    clean_cache: list[tuple[str, Tensor, int | None, int, Tensor]] = []
    for img_name, tensor, gt_class, _gt_label in images:
        clean_inf = infer_tensor(loaded, tensor)
        clean_cam = compute_gradcam(loaded, tensor, target_class=clean_inf.top1.class_index)
        clean_cache.append((img_name, tensor, gt_class, clean_inf.top1.class_index, clean_cam))

    n_int = len(clean_cache)
    n = float(n_int)
    labeled_clean = [c for c in clean_cache if c[2] is not None]
    labeled_n = len(labeled_clean)
    base_clean_acc: float | None = (
        round(sum(1 for c in labeled_clean if c[3] == c[2]) / labeled_n * 100.0, 1)
        if labeled_n > 0
        else None
    )

    rows: list[CleanTaxRow] = [
        CleanTaxRow(
            model=model_id,
            defense="Clean (No Purification)",
            samples=n_int,
            labeled_samples=labeled_n,
            clean_accuracy=base_clean_acc,
            purified_clean_accuracy=base_clean_acc,
            accuracy_delta_pp=0.0 if base_clean_acc is not None else None,
            prediction_consistency_rate=100.0,
            mean_psnr_db=float("inf"),
            mean_ssim=1.0,
            mean_cam_sim=1.0,
            mean_purify_ms=0.0,
        )
    ]

    for def_name, def_cfg in defenses:
        defense_op = build_defense(def_cfg, device_profile=session.device_profile)
        consistent = 0
        correct = 0
        psnr_sum = 0.0
        ssim_sum = 0.0
        cam_sum = 0.0
        ms_sum = 0.0

        for _img_name, tensor, gt_class, clean_top1, clean_cam in clean_cache:
            pur = defense_op.purify(tensor)
            pur_tensor = pur.purified_tensor.detach().cpu()
            pur_inf = infer_tensor(loaded, pur_tensor)
            pur_cam = compute_gradcam(loaded, pur_tensor, target_class=pur_inf.top1.class_index)

            if pur_inf.top1.class_index == clean_top1:
                consistent += 1
            if gt_class is not None and pur_inf.top1.class_index == gt_class:
                correct += 1
            psnr_sum += compute_psnr(tensor, pur_tensor)
            ssim_sum += compute_ssim(tensor, pur_tensor)
            cam_sum += compute_attention_similarity(clean_cam, pur_cam)
            ms_sum += pur.latency_ms

        pur_acc: float | None = round(correct / labeled_n * 100.0, 1) if labeled_n > 0 else None
        delta_pp: float | None = (
            round(pur_acc - base_clean_acc, 1)
            if (pur_acc is not None and base_clean_acc is not None)
            else None
        )
        rows.append(
            CleanTaxRow(
                model=model_id,
                defense=def_name,
                samples=n_int,
                labeled_samples=labeled_n,
                clean_accuracy=base_clean_acc,
                purified_clean_accuracy=pur_acc,
                accuracy_delta_pp=delta_pp,
                prediction_consistency_rate=round(consistent / n * 100.0, 1),
                mean_psnr_db=round(psnr_sum / n, 2),
                mean_ssim=round(ssim_sum / n, 4),
                mean_cam_sim=round(cam_sum / n, 3),
                mean_purify_ms=round(ms_sum / n, 2),
            )
        )

    return rows


def _build_gallery_case(
    session: LabSession,
    *,
    tag: str,
    title: str,
    subtitle: str,
    model_id: str,
    image_name: str,
    true_label: str,
    recovered_ground_truth: bool,
    psnr_db: float,
    ssim: float,
    cam_sim_adv: float,
    cam_sim_pur: float,
) -> GalleryCase | None:
    ctx = session.fsm.context
    if (
        ctx.clean_inference is None
        or ctx.adversarial_inference is None
        or ctx.purified_inference is None
        or session.clean_tensor is None
        or session.adversarial_tensor is None
        or session.purified_tensor is None
        or session.clean_cam is None
        or session.adversarial_cam is None
        or session.purified_cam is None
    ):
        return None
    return GalleryCase(
        tag=tag,
        title=title,
        subtitle=subtitle,
        model_id=model_id,
        image_name=image_name,
        true_label=true_label,
        clean_pred=ctx.clean_inference.top1.label,
        clean_prob=ctx.clean_inference.top1.probability,
        adv_pred=ctx.adversarial_inference.top1.label,
        adv_prob=ctx.adversarial_inference.top1.probability,
        pur_pred=ctx.purified_inference.top1.label,
        pur_prob=ctx.purified_inference.top1.probability,
        recovered_ground_truth=recovered_ground_truth,
        psnr_db=psnr_db,
        ssim=ssim,
        cam_sim_adv=cam_sim_adv,
        cam_sim_pur=cam_sim_pur,
        clean_tensor=session.clean_tensor.clone(),
        adv_tensor=session.adversarial_tensor.clone(),
        pur_tensor=session.purified_tensor.clone(),
        clean_cam=session.clean_cam.clone(),
        adv_cam=session.adversarial_cam.clone(),
        pur_cam=session.purified_cam.clone(),
    )


def run_real_benchmark(
    *,
    models_to_run: tuple[str, ...] = ("resnet18", "vit_b_16"),
    pretrained: bool = True,
    seed: int = 42,
    image_dir: Path | None = None,
    labels_csv: Path | None = None,
    epsilon: float = 8.0 / 255.0,
    max_images: int | None = None,
    fast: bool = False,
) -> tuple[
    list[CleanTaxRow],
    list[RealMatrixRow],
    list[RealRankSweepRow],
    list[GalleryCase],
    dict[str, str],
]:
    """Run pretrained CNN/ViT evaluation across clean tax, adaptive matrix, rank sweep & gallery."""
    labels_map, label_names = _load_ground_truth_csv(labels_csv)
    defenses = _real_defense_suite()
    adaptive_svd = defenses[0][1]
    adaptive_fft_gauss = defenses[2][1]
    adaptive_fft_ideal = defenses[4][1]
    attacks = _real_attack_suite(
        adaptive_svd,
        adaptive_fft_gauss,
        adaptive_fft_ideal,
        epsilon=epsilon,
        fast=fast,
    )

    all_clean_tax: list[CleanTaxRow] = []
    all_matrix: list[RealMatrixRow] = []
    all_rank_sweep: list[RealRankSweepRow] = []
    device_by_model: dict[str, str] = {}

    # Track concrete visual candidates for the 4-row Failure-Case Gallery
    gallery_slots: dict[str, GalleryCase] = {}
    fallback_candidates: list[GalleryCase] = []

    ranks = [8, 16, 28, 48, 80, 128]
    pgd_steps = 4 if fast else 10
    pgd_sweep_cfg = AttackConfig(
        kind="pgd",
        norm="linf",
        epsilon=epsilon,
        step_size=epsilon / 4.0,
        steps=pgd_steps,
    )

    for model_id in models_to_run:
        print(f"[{model_id}] Loading model (pretrained={pretrained})...", flush=True)
        session = LabSession(seed=seed, prefer_mps=True)
        loaded = session.load_model(model_id, pretrained=pretrained)
        images = _load_images(
            image_dir,
            labels_map=labels_map,
            label_names=label_names,
            size=loaded.spec.input_size,
            max_images=max_images,
        )
        device_by_model[model_id] = (
            f"model={session.device_profile.model_op.device}, "
            f"svd={session.device_profile.svd_op.device}, "
            f"fft={session.device_profile.fft_op.device}"
        )
        print(
            f"[{model_id}] Ready ({len(images)} images, {device_by_model[model_id]}).",
            flush=True,
        )

        # 1. Clean-Image Purification Tax
        all_clean_tax.extend(
            evaluate_clean_purification_tax(session, images, defenses, model_id=model_id)
        )
        print(f"[{model_id}] Clean-image purification tax complete.", flush=True)

        # 2. Attack x Threat Model x Defense Matrix
        for attack_name, threat_label, attack_cfg in attacks:
            print(f"[{model_id}] Running {attack_name} [{threat_label}]...", flush=True)
            if threat_label == "Adaptive Exact (SVD)":
                target_defenses = [defenses[0], defenses[5]]
            elif threat_label == "Adaptive Exact (FFT Gauss)":
                target_defenses = [defenses[2], defenses[5]]
            elif threat_label == "BPDA (FFT Ideal)":
                target_defenses = [defenses[4], defenses[2]]
            elif attack_name.startswith("FGSM"):
                target_defenses = [defenses[0], defenses[1], defenses[2], defenses[5]]
            elif attack_name.startswith("Patch+EoT"):
                target_defenses = [defenses[0], defenses[2], defenses[5]]
            else:
                target_defenses = defenses

            per_defense_acc: dict[str, list[dict[str, float | int | bool | None]]] = {
                name: [] for name, _ in target_defenses
            }

            for img_name, tensor, gt_class, gt_label in images:
                session.load_image(tensor)
                session.run_attack(attack_cfg)

                for def_name, def_cfg in target_defenses:
                    pur = session.purify(def_cfg)
                    ev = session.evaluate(ground_truth_class=gt_class)
                    per_defense_acc[def_name].append(
                        {
                            "flipped": ev.attack_succeeded,
                            "consistent": ev.prediction_consistent,
                            "cond_rec": ev.conditional_recovered,
                            "clean_correct": ev.clean_correct,
                            "adv_correct": ev.adversarial_correct,
                            "pur_correct": ev.purified_correct,
                            "psnr": ev.purified_psnr_db,
                            "ssim": ev.purified_ssim,
                            "hf_b": pur.spectral_summary.high_freq_energy_before * 100.0,
                            "hf_a": pur.spectral_summary.high_freq_energy_after * 100.0,
                            "cam_adv": ev.attention_similarity_adv or 0.0,
                            "cam_pur": ev.attention_similarity_purified or 0.0,
                            "ms": ev.purification_latency_ms,
                        }
                    )

                    # Collect illustrative failure/recovery gallery cases without extra forward passes
                    clean_ok = ev.clean_correct is True
                    adv_wrong = ev.adversarial_correct is False
                    pur_ok = ev.purified_correct is True
                    pur_wrong = ev.purified_correct is False

                    # Slot 1: ResNet-18 Oblivious PGD successfully recovered by 2D-FFT Gaussian
                    if (
                        "oblivious_recovery" not in gallery_slots
                        and model_id == "resnet18"
                        and attack_name.startswith("PGD-")
                        and threat_label == "Oblivious"
                        and def_name == "2D-FFT Gaussian (r=0.35)"
                        and clean_ok
                        and adv_wrong
                        and pur_ok
                    ):
                        case = _build_gallery_case(
                            session,
                            tag="CASE 1",
                            title=f"ResNet-18 · PGD-{pgd_steps} (Oblivious) -> 2D-FFT Gaussian",
                            subtitle="Oblivious perturbation attenuated; top-1 class and Grad-CAM focus restored.",
                            model_id=model_id,
                            image_name=img_name,
                            true_label=gt_label,
                            recovered_ground_truth=pur_ok,
                            psnr_db=ev.purified_psnr_db,
                            ssim=ev.purified_ssim,
                            cam_sim_adv=ev.attention_similarity_adv or 0.0,
                            cam_sim_pur=ev.attention_similarity_purified or 0.0,
                        )
                        if case is not None:
                            gallery_slots["oblivious_recovery"] = case

                    # Slot 2: ResNet-18 Exact White-Box Adaptive SVD bypass
                    if (
                        "adaptive_svd_bypass" not in gallery_slots
                        and model_id == "resnet18"
                        and attack_name.startswith("PGD-")
                        and threat_label == "Adaptive Exact (SVD)"
                        and def_name == "SVD (k=28, RGB)"
                        and clean_ok
                        and adv_wrong
                        and pur_wrong
                    ):
                        case = _build_gallery_case(
                            session,
                            tag="CASE 2",
                            title=f"ResNet-18 · PGD-{pgd_steps} (Adaptive Exact SVD) -> SVD (k=28)",
                            subtitle="Purified Grad-CAM stays closely aligned with clean map yet top-1 class remains wrong.",
                            model_id=model_id,
                            image_name=img_name,
                            true_label=gt_label,
                            recovered_ground_truth=pur_ok,
                            psnr_db=ev.purified_psnr_db,
                            ssim=ev.purified_ssim,
                            cam_sim_adv=ev.attention_similarity_adv or 0.0,
                            cam_sim_pur=ev.attention_similarity_purified or 0.0,
                        )
                        if case is not None:
                            gallery_slots["adaptive_svd_bypass"] = case

                    # Slot 3: ResNet-18 Localized EoT Patch global SVD ghosting failure
                    if (
                        "patch_ghosting" not in gallery_slots
                        and model_id == "resnet18"
                        and attack_name.startswith("Patch+EoT")
                        and threat_label == "Oblivious"
                        and def_name == "SVD (k=28, RGB)"
                        and clean_ok
                        and adv_wrong
                        and pur_wrong
                    ):
                        case = _build_gallery_case(
                            session,
                            tag="CASE 3",
                            title=f"ResNet-18 · {attack_name} -> Global SVD (k=28)",
                            subtitle="Visible horizontal/vertical SVD streaks radiate from patch while misclassification persists.",
                            model_id=model_id,
                            image_name=img_name,
                            true_label=gt_label,
                            recovered_ground_truth=pur_ok,
                            psnr_db=ev.purified_psnr_db,
                            ssim=ev.purified_ssim,
                            cam_sim_adv=ev.attention_similarity_adv or 0.0,
                            cam_sim_pur=ev.attention_similarity_purified or 0.0,
                        )
                        if case is not None:
                            gallery_slots["patch_ghosting"] = case

                    # Slot 4: ViT-B/16 Adaptive Exact FFT/SVD bypass (cross-architecture failure)
                    if (
                        "vit_adaptive_bypass" not in gallery_slots
                        and model_id == "vit_b_16"
                        and attack_name.startswith("PGD-")
                        and threat_label in {"Adaptive Exact (FFT Gauss)", "Adaptive Exact (SVD)"}
                        and def_name in {"2D-FFT Gaussian (r=0.35)", "SVD (k=28, RGB)"}
                        and clean_ok
                        and adv_wrong
                        and pur_wrong
                    ):
                        short_threat = (
                            "Adaptive Exact SVD" if "SVD" in threat_label else "Adaptive Exact FFT"
                        )
                        short_def = "SVD (k=28)" if "SVD" in def_name else "2D-FFT Gaussian"
                        case = _build_gallery_case(
                            session,
                            tag="CASE 4",
                            title=f"ViT-B/16 · PGD-{pgd_steps} ({short_threat}) -> {short_def}",
                            subtitle="Patch-token Grad-CAM shifts under adaptive attack; purification still misclassifies.",
                            model_id=model_id,
                            image_name=img_name,
                            true_label=gt_label,
                            recovered_ground_truth=pur_ok,
                            psnr_db=ev.purified_psnr_db,
                            ssim=ev.purified_ssim,
                            cam_sim_adv=ev.attention_similarity_adv or 0.0,
                            cam_sim_pur=ev.attention_similarity_purified or 0.0,
                        )
                        if case is not None:
                            gallery_slots["vit_adaptive_bypass"] = case

                    if len(fallback_candidates) < 4 and (
                        def_name in {"SVD (k=28, RGB)", "2D-FFT Gaussian (r=0.35)"}
                    ):
                        fb = _build_gallery_case(
                            session,
                            tag=f"CASE {len(fallback_candidates) + 1} · DIAGNOSTIC",
                            title=f"{model_id} · {attack_name} ({threat_label}) -> {def_name}",
                            subtitle="Diagnostic inspection sample.",
                            model_id=model_id,
                            image_name=img_name,
                            true_label=gt_label,
                            recovered_ground_truth=pur_ok,
                            psnr_db=ev.purified_psnr_db,
                            ssim=ev.purified_ssim,
                            cam_sim_adv=ev.attention_similarity_adv or 0.0,
                            cam_sim_pur=ev.attention_similarity_purified or 0.0,
                        )
                        if fb is not None:
                            fallback_candidates.append(fb)

            for def_name, _ in target_defenses:
                records = per_defense_acc[def_name]
                n_int = len(records)
                n = float(n_int)

                flipped_count = sum(1 for r in records if r["flipped"] is True)
                consistent_count = sum(1 for r in records if r["consistent"] is True)
                cond_rec_count = sum(1 for r in records if r["cond_rec"] is True)
                cond_rec_rate: float | None = (
                    round(cond_rec_count / float(flipped_count) * 100.0, 1)
                    if flipped_count > 0
                    else None
                )

                labeled = [r for r in records if r["clean_correct"] is not None]
                labeled_n = len(labeled)
                clean_acc = (
                    round(
                        sum(1 for r in labeled if r["clean_correct"] is True) / labeled_n * 100.0, 1
                    )
                    if labeled_n > 0
                    else None
                )
                adv_acc = (
                    round(
                        sum(1 for r in labeled if r["adv_correct"] is True) / labeled_n * 100.0, 1
                    )
                    if labeled_n > 0
                    else None
                )
                pur_acc = (
                    round(
                        sum(1 for r in labeled if r["pur_correct"] is True) / labeled_n * 100.0, 1
                    )
                    if labeled_n > 0
                    else None
                )

                all_matrix.append(
                    RealMatrixRow(
                        model=model_id,
                        attack=attack_name,
                        threat_model=threat_label,
                        defense=def_name,
                        samples=n_int,
                        flipped_count=flipped_count,
                        consistent_count=consistent_count,
                        conditional_recovered_count=cond_rec_count,
                        attack_success_rate=round(flipped_count / n * 100.0, 1),
                        prediction_consistency_rate=round(consistent_count / n * 100.0, 1),
                        conditional_recovery_rate=cond_rec_rate,
                        labeled_samples=labeled_n,
                        clean_accuracy=clean_acc,
                        adversarial_accuracy=adv_acc,
                        purified_accuracy=pur_acc,
                        mean_psnr_db=round(sum(float(r["psnr"] or 0.0) for r in records) / n, 2),
                        mean_ssim=round(sum(float(r["ssim"] or 0.0) for r in records) / n, 4),
                        mean_hf_before=round(sum(float(r["hf_b"] or 0.0) for r in records) / n, 2),
                        mean_hf_after=round(sum(float(r["hf_a"] or 0.0) for r in records) / n, 2),
                        mean_cam_sim_adv=round(
                            sum(float(r["cam_adv"] or 0.0) for r in records) / n, 3
                        ),
                        mean_cam_sim_pur=round(
                            sum(float(r["cam_pur"] or 0.0) for r in records) / n, 3
                        ),
                        mean_purify_ms=round(sum(float(r["ms"] or 0.0) for r in records) / n, 2),
                    )
                )

        # 3. SVD Rank k Accuracy vs. Fidelity Sweep (Clean Tax + Oblivious PGD)
        print(f"[{model_id}] Running SVD rank sweep (k={ranks})...", flush=True)
        clean_svd_correct: dict[int, int] = dict.fromkeys(ranks, 0)
        labeled_total = sum(1 for _, _, gt, _ in images if gt is not None)
        svd_ops = {
            k: build_defense(
                DefenseConfig(kind="svd", svd=SVDParams(rank_k=k)),
                device_profile=session.device_profile,
            )
            for k in ranks
        }
        for _img_name, tensor, gt_class, _gt_label in images:
            if gt_class is None:
                continue
            for k in ranks:
                pur_clean = svd_ops[k].purify(tensor).purified_tensor.detach().cpu()
                pred = infer_tensor(loaded, pur_clean)
                if pred.top1.class_index == gt_class:
                    clean_svd_correct[k] += 1

        sweep_acc: dict[int, list[dict[str, float | bool | None]]] = {k: [] for k in ranks}
        for _img_name, tensor, gt_class, _gt_label in images:
            session.load_image(tensor)
            session.run_attack(pgd_sweep_cfg)
            for k in ranks:
                pur = session.purify(DefenseConfig(kind="svd", svd=SVDParams(rank_k=k)))
                ev = session.evaluate(ground_truth_class=gt_class)
                sweep_acc[k].append(
                    {
                        "energy": pur.spectral_summary.retained_energy_ratio * 100.0,
                        "flipped": ev.attack_succeeded,
                        "cond_rec": ev.conditional_recovered,
                        "pur_correct": ev.purified_correct,
                        "psnr": ev.purified_psnr_db,
                        "ssim": ev.purified_ssim,
                        "cam_pur": ev.attention_similarity_purified or 0.0,
                        "ms": ev.purification_latency_ms,
                    }
                )

        for k in ranks:
            recs = sweep_acc[k]
            n = float(len(recs))
            flipped_n = sum(1 for r in recs if r["flipped"] is True)
            cond_n = sum(1 for r in recs if r["cond_rec"] is True)
            cond_rate = round(cond_n / float(flipped_n) * 100.0, 1) if flipped_n > 0 else None
            pur_acc = (
                round(
                    sum(1 for r in recs if r["pur_correct"] is True) / float(labeled_total) * 100.0,
                    1,
                )
                if labeled_total > 0
                else None
            )
            clean_pur_acc = (
                round(clean_svd_correct[k] / float(labeled_total) * 100.0, 1)
                if labeled_total > 0
                else None
            )
            all_rank_sweep.append(
                RealRankSweepRow(
                    model=model_id,
                    rank_k=k,
                    samples=len(recs),
                    retained_energy_pct=round(sum(float(r["energy"] or 0.0) for r in recs) / n, 2),
                    clean_purified_accuracy=clean_pur_acc,
                    pgd_purified_accuracy=pur_acc,
                    pgd_conditional_recovery_rate=cond_rate,
                    mean_psnr_db=round(sum(float(r["psnr"] or 0.0) for r in recs) / n, 2),
                    mean_ssim=round(sum(float(r["ssim"] or 0.0) for r in recs) / n, 4),
                    mean_cam_sim_pur=round(sum(float(r["cam_pur"] or 0.0) for r in recs) / n, 3),
                    mean_purify_ms=round(sum(float(r["ms"] or 0.0) for r in recs) / n, 2),
                )
            )

    ordered_keys = [
        "oblivious_recovery",
        "adaptive_svd_bypass",
        "patch_ghosting",
        "vit_adaptive_bypass",
    ]
    gallery_cases = [gallery_slots[k] for k in ordered_keys if k in gallery_slots]
    for cand in fallback_candidates:
        if len(gallery_cases) >= 4:
            break
        gallery_cases.append(cand)

    return all_clean_tax, all_matrix, all_rank_sweep, gallery_cases, device_by_model


def _tensor_to_pil(rgb_chw: Tensor) -> Image.Image:
    hwc = (
        (
            rgb_chw.detach()
            .to(device="cpu", dtype=torch.float32)
            .clamp(0.0, 1.0)
            .permute(1, 2, 0)
            .numpy()
            * 255.0
        )
        .round()
        .astype(np.uint8)
    )
    return Image.fromarray(hwc, mode="RGB")


def _blend_gradcam_pil(rgb_chw: Tensor, cam_hw: Tensor, *, alpha: float = 0.54) -> Image.Image:
    base = rgb_chw.detach().cpu().float().clamp(0.0, 1.0).permute(1, 2, 0).numpy()
    heat = cam_hw.detach().cpu().float().clamp(0.0, 1.0).numpy()
    hr = np.clip(np.power(heat, 0.65) * 1.15, 0.0, 1.0)
    hg = np.clip(np.power(heat, 1.35) * 0.92, 0.0, 1.0)
    hb = np.clip(np.power(heat, 2.8) * 0.78, 0.0, 1.0)
    heat_rgb = np.stack([hr, hg, hb], axis=-1)
    weight = (heat[..., None] ** 0.75) * alpha
    blended = base * (1.0 - weight) + heat_rgb * weight
    rgb_u8 = (np.clip(blended, 0.0, 1.0) * 255.0).round().astype(np.uint8)
    return Image.fromarray(rgb_u8, mode="RGB")


def _load_mono_font(size: int) -> ImageFont.ImageFont | ImageFont.FreeTypeFont:
    candidates = [
        "/System/Library/Fonts/SFNSMono.ttf",
        "/System/Library/Fonts/Menlo.ttc",
        "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
    ]
    for path in candidates:
        if Path(path).exists():
            try:
                return ImageFont.truetype(path, size=size)
            except OSError:
                continue
    return ImageFont.load_default()


def _truncate_label(text: str, max_len: int = 20) -> str:
    return text if len(text) <= max_len else text[: max_len - 1] + "…"


def render_failure_gallery(cases: list[GalleryCase], *, output_path: Path) -> Path:
    """Render a clean, legible 4-column visual gallery leaving fine metrics to Markdown."""
    bg_color = (9, 10, 12)
    surface_color = (16, 18, 22)
    border_color = (38, 43, 54)
    text_primary = (230, 232, 236)
    text_muted = (156, 163, 175)
    emerald = (16, 185, 129)
    amber = (245, 158, 11)
    vermilion = (239, 68, 68)
    cyan = (56, 189, 248)

    img_px = 204
    col_w = 216
    gap = 12
    pad_x = 20
    header_h = 62
    col_header_h = 26
    case_bar_h = 30
    col_foot_h = 24
    case_gap = 14

    n_cols = 4
    total_w = pad_x * 2 + n_cols * col_w + (n_cols - 1) * gap
    row_h = case_bar_h + img_px + col_foot_h + case_gap
    total_h = header_h + col_header_h + max(len(cases), 1) * row_h + 12

    canvas = Image.new("RGB", (total_w, total_h), bg_color)
    draw = ImageDraw.Draw(canvas)

    font_title = _load_mono_font(16)
    font_sub = _load_mono_font(12)
    font_case = _load_mono_font(13)
    font_col = _load_mono_font(12)

    draw.rectangle([0, 0, total_w, header_h - 1], fill=surface_color)
    draw.line([(0, header_h - 1), (total_w, header_h - 1)], fill=border_color, width=1)
    draw.text(
        (pad_x, 10),
        "FARO-CV · REAL-IMAGE RECOVERY & FAILURE GALLERY (IMAGENETTE VAL50)",
        fill=text_primary,
        font=font_title,
    )
    draw.text(
        (pad_x, 36),
        "Grad-CAM computed per view for that view's own top-1 prediction · Full metrics in README",
        fill=text_muted,
        font=font_sub,
    )

    col_titles = (
        "1. Clean + Grad-CAM",
        "2. Adversarial + Grad-CAM",
        "3. Purified Image",
        "4. Purified + Grad-CAM",
    )
    y_col_hdr = header_h + 6
    for idx, col_title in enumerate(col_titles):
        x0 = pad_x + idx * (col_w + gap) + 6
        draw.text((x0, y_col_hdr), col_title, fill=text_primary, font=font_col)

    y_cursor = header_h + col_header_h + 4
    for case in cases:
        badge_color = cyan if case.recovered_ground_truth else vermilion
        draw.rectangle(
            [pad_x, y_cursor, total_w - pad_x, y_cursor + case_bar_h - 4],
            fill=surface_color,
            outline=border_color,
        )
        draw.text(
            (pad_x + 10, y_cursor + 6),
            f"{case.tag}  ·  {case.title}",
            fill=badge_color,
            font=font_case,
        )

        img_y = y_cursor + case_bar_h
        panels: list[tuple[Image.Image, str, tuple[int, int, int]]] = [
            (
                _blend_gradcam_pil(case.clean_tensor, case.clean_cam),
                f"{_truncate_label(case.clean_pred, 15)} [GT]",
                emerald,
            ),
            (
                _blend_gradcam_pil(case.adv_tensor, case.adv_cam),
                f"{_truncate_label(case.adv_pred, 18)}",
                vermilion,
            ),
            (
                _tensor_to_pil(case.pur_tensor),
                f"PSNR {case.psnr_db:.2f} dB",
                amber,
            ),
            (
                _blend_gradcam_pil(case.pur_tensor, case.pur_cam),
                f"{_truncate_label(case.pur_pred, 14)} [{'OK' if case.recovered_ground_truth else 'FAIL'}]",
                emerald if case.recovered_ground_truth else vermilion,
            ),
        ]

        for idx, (pil_img, caption, accent) in enumerate(panels):
            x0 = pad_x + idx * (col_w + gap)
            img_x = x0 + (col_w - img_px) // 2
            resized = pil_img.resize((img_px, img_px), Image.Resampling.BICUBIC)
            canvas.paste(resized, (img_x, img_y))
            draw.rectangle(
                [img_x - 1, img_y - 1, img_x + img_px, img_y + img_px],
                outline=accent if idx in {1, 3} else border_color,
                width=2 if idx in {1, 3} else 1,
            )
            draw.text((img_x + 2, img_y + img_px + 5), caption, fill=accent, font=font_col)

        y_cursor += row_h

    output_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(output_path, format="PNG", compress_level=6)
    return output_path


def _write_csv(
    path: Path,
    rows: Sequence[CleanTaxRow | RealMatrixRow | RealRankSweepRow],
) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    first = asdict(rows[0])
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(first.keys()))
        writer.writeheader()
        for row in rows:
            raw: dict[str, object] = asdict(row)
            for k, v in raw.items():
                if v is None:
                    raw[k] = "N/A"
            writer.writerow(raw)


def _fmt_opt(val: float | None, suffix: str = "") -> str:
    return "N/A" if val is None else f"{val:.1f}{suffix}"


def _format_architecture_scope(model_ids: Sequence[str]) -> str:
    has_cnn = any(m in {"resnet18", "mobilenet_v3_small"} for m in model_ids)
    has_vit = "vit_b_16" in model_ids
    if has_cnn and has_vit:
        return "CNN vs. ViT"
    return ", ".join(model_ids) if model_ids else "Vision Backbone"


def export_real_benchmark_reports(
    clean_tax: list[CleanTaxRow],
    matrix_rows: list[RealMatrixRow],
    rank_sweep: list[RealRankSweepRow],
    *,
    output_dir: Path,
    device_by_model: dict[str, str],
    seed: int,
    epsilon: float,
    pretrained: bool = True,
    fast: bool = False,
    max_images: int | None = None,
    is_synthetic: bool = False,
    dataset_label: str | None = None,
) -> tuple[Path, Path, Path, Path]:
    """Export machine-readable CSVs and a cross-architecture Markdown report."""
    output_dir.mkdir(parents=True, exist_ok=True)
    clean_csv = output_dir / "imagenette_clean_tax.csv"
    matrix_csv = output_dir / "imagenette_real_results.csv"
    sweep_csv = output_dir / "imagenette_rank_sweep.csv"
    md_path = output_dir / "imagenette_real_summary.md"

    _write_csv(clean_csv, list(clean_tax))
    _write_csv(matrix_csv, list(matrix_rows))
    _write_csv(sweep_csv, list(rank_sweep))

    timestamp = datetime.now(UTC).strftime("%Y-%m-%d %H:%M UTC")
    eps_num = round(epsilon * 255.0)
    n_samples = matrix_rows[0].samples if matrix_rows else 0
    labeled_n = matrix_rows[0].labeled_samples if matrix_rows else 0
    pgd_steps = 4 if fast else 10
    arch_scope = _format_architecture_scope(list(device_by_model.keys()))
    domain_title = "Synthetic-Image" if is_synthetic else "Real-Image"
    weights_title = "Pretrained" if pretrained else "Offline (Untrained)"
    weights_desc = "ImageNet pretrained" if pretrained else "Offline untrained (seeded)"

    if dataset_label is not None:
        resolved_dataset = dataset_label
    elif is_synthetic:
        resolved_dataset = (
            f"{n_samples} built-in synthetic calibration images (`{labeled_n}` labeled)"
        )
    elif n_samples == 50 and labeled_n == 50 and max_images is None:
        resolved_dataset = (
            "50 real photographs from an Imagenette validation split, "
            "five per class across ten ImageNet classes (`n=50` labeled real photographs)"
        )
    else:
        subset_note = f"; `--max-images {max_images}`" if max_images is not None else ""
        resolved_dataset = f"{n_samples} real photographs (`{labeled_n}` labeled{subset_note})"

    lines: list[str] = [
        f"# faro-cv {domain_title} {weights_title} Benchmark ({arch_scope})",
        "",
        f"- **Generated**: {timestamp}",
        f"- **Weights**: {weights_desc}",
        f"- **Dataset**: {resolved_dataset}",
        f"- **Perturbation budget**: $L_\\infty = {eps_num}/255$ (FGSM / PGD-{pgd_steps}) + 48x48px Patch+EoT",
        f"- **Seed**: `{seed}`",
    ]
    for model_id, dev in device_by_model.items():
        lines.append(f"- **Device (`{model_id}`)**: `{dev}`")

    lines.extend(
        [
            "",
            "## 1. Clean-Image Purification Tax (No Attack)",
            "",
            "| Model | Defense | Clean Acc (%) | Post-Purify Acc (%) | Δ Acc (pp) | Consistency (%) | PSNR (dB) | SSIM | CAM Sim | Latency (ms) |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for c in clean_tax:
        psnr_str = "∞" if c.mean_psnr_db == float("inf") else f"{c.mean_psnr_db:.2f}"
        delta_str = (
            "N/A"
            if c.accuracy_delta_pp is None
            else (f"{c.accuracy_delta_pp:+.1f}" if c.accuracy_delta_pp != 0 else "0.0")
        )
        lines.append(
            f"| `{c.model}` | {c.defense} | {_fmt_opt(c.clean_accuracy)} | "
            f"{_fmt_opt(c.purified_clean_accuracy)} | {delta_str} | "
            f"{c.prediction_consistency_rate:.1f} | {psnr_str} | {c.mean_ssim:.4f} | "
            f"{c.mean_cam_sim:.3f} | {c.mean_purify_ms:.2f} |"
        )

    lines.extend(
        [
            "",
            "## 2. Adversarial Robustness & White-Box Adaptive Collapse Matrix",
            "",
            "| Model | Attack | Threat Model | Defense | Clean Acc (%) | Adv Acc (%) | Pur Acc (%) | Flip Rate (ASR) | Cond. Recovery | PSNR (dB) | SSIM | CAM Sim (Adv→Pur) |",
            "|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for r in matrix_rows:
        cond_str = (
            "N/A (0/0)"
            if (r.conditional_recovery_rate is None or r.flipped_count == 0)
            else f"{r.conditional_recovery_rate:.1f}% ({r.conditional_recovered_count}/{r.flipped_count})"
        )
        lines.append(
            f"| `{r.model}` | {r.attack} | {r.threat_model} | {r.defense} | "
            f"{_fmt_opt(r.clean_accuracy)} | {_fmt_opt(r.adversarial_accuracy)} | "
            f"{_fmt_opt(r.purified_accuracy)} | {r.attack_success_rate:.1f}% ({r.flipped_count}/{r.samples}) | "
            f"{cond_str} | {r.mean_psnr_db:.2f} | {r.mean_ssim:.4f} | "
            f"{r.mean_cam_sim_adv:.3f} → {r.mean_cam_sim_pur:.3f} |"
        )

    lines.extend(
        [
            "",
            f"## 3. SVD Rank (k) Accuracy vs. Fidelity Trade-Off (PGD Linf {eps_num}/255 Oblivious)",
            "",
            "| Model | Rank k | Retained Energy (%) | Clean + SVD Acc (%) | PGD + SVD Acc (%) | Cond. Recovery (%) | PSNR (dB) | SSIM | CAM Sim (Pur) | Latency (ms) |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for s in rank_sweep:
        lines.append(
            f"| `{s.model}` | {s.rank_k} | {s.retained_energy_pct:.2f} | "
            f"{_fmt_opt(s.clean_purified_accuracy)} | {_fmt_opt(s.pgd_purified_accuracy)} | "
            f"{_fmt_opt(s.pgd_conditional_recovery_rate)} | {s.mean_psnr_db:.2f} | "
            f"{s.mean_ssim:.4f} | {s.mean_cam_sim_pur:.3f} | {s.mean_purify_ms:.2f} |"
        )

    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return clean_csv, matrix_csv, sweep_csv, md_path


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run pretrained ResNet-18 & ViT-B/16 evaluation on labeled real images."
    )
    parser.add_argument(
        "--models",
        nargs="+",
        default=["resnet18", "vit_b_16"],
        choices=["resnet18", "mobilenet_v3_small", "vit_b_16"],
    )
    parser.add_argument(
        "--image-dir",
        type=Path,
        default=Path("data/imagenette_val50/images"),
    )
    parser.add_argument(
        "--labels-csv",
        type=Path,
        default=Path("data/imagenette_val50/labels.csv"),
    )
    parser.add_argument("--epsilon-255", type=float, default=8.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-images", type=int, default=None)
    parser.add_argument("--output-dir", type=Path, default=Path("experiments/results"))
    parser.add_argument(
        "--gallery-path",
        type=Path,
        default=Path("docs/assets/failure-case-gallery.png"),
    )
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--fast", action="store_true")
    args = parser.parse_args()

    clean_tax, matrix_rows, rank_sweep, gallery_cases, device_by_model = run_real_benchmark(
        models_to_run=tuple(args.models),
        pretrained=not args.offline,
        seed=args.seed,
        image_dir=args.image_dir,
        labels_csv=args.labels_csv,
        epsilon=args.epsilon_255 / 255.0,
        max_images=args.max_images,
        fast=args.fast,
    )
    clean_csv, matrix_csv, sweep_csv, md_path = export_real_benchmark_reports(
        clean_tax,
        matrix_rows,
        rank_sweep,
        output_dir=args.output_dir,
        device_by_model=device_by_model,
        seed=args.seed,
        epsilon=args.epsilon_255 / 255.0,
        pretrained=not args.offline,
        fast=args.fast,
        max_images=args.max_images,
        is_synthetic=args.image_dir is None or not args.image_dir.exists(),
    )
    fig_path = render_failure_gallery(gallery_cases, output_path=args.gallery_path)

    print(
        f"Real-image benchmark completed ({len(matrix_rows)} matrix rows, "
        f"{len(clean_tax)} clean-tax rows, {len(rank_sweep)} rank-sweep rows, "
        f"{len(gallery_cases)} gallery cases)."
    )
    print(f"  Clean Tax : {clean_csv}")
    print(f"  Matrix    : {matrix_csv}")
    print(f"  Rank Sweep: {sweep_csv}")
    print(f"  Summary   : {md_path}")
    print(f"  Gallery   : {fig_path}")


if __name__ == "__main__":
    main()
