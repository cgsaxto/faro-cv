"""Offline unit tests for deterministic ImageNette subsetting & real-image benchmark suite."""

from __future__ import annotations

import io
import tarfile
from pathlib import Path

import pytest
from experiments.prepare_imagenette_subset import (
    IMAGENETTE_CLASSES,
    extract_imagenette_subset,
    load_manifest_csv,
    parse_hf_rows_page,
    verify_imagenet_class_indices,
    verify_local_subset_against_manifest,
)
from experiments.real_benchmark import (
    export_real_benchmark_reports,
    render_failure_gallery,
    run_real_benchmark,
)
from PIL import Image


def _create_mock_imagenette_tarball(tar_path: Path, *, per_class: int = 2) -> Path:
    with tarfile.open(tar_path, mode="w:gz") as archive:
        for synset_idx, synset in enumerate(sorted(IMAGENETTE_CLASSES)):
            for i in range(per_class):
                img = Image.new("RGB", (64, 64), color=(20 * synset_idx, 50 * i, 120))
                buf = io.BytesIO()
                img.save(buf, format="JPEG")
                raw = buf.getvalue()
                info = tarfile.TarInfo(name=f"imagenette2-320/val/{synset}/img_{i:02d}.JPEG")
                info.size = len(raw)
                archive.addfile(info, io.BytesIO(raw))
    return tar_path


def test_verify_imagenet_class_indices_accepts_exact_mapping_and_rejects_mismatch() -> None:
    categories = ["placeholder"] * 1000
    for cls_idx, label in IMAGENETTE_CLASSES.values():
        categories[cls_idx] = label
    verify_imagenet_class_indices(tuple(categories))

    bad_categories = list(categories)
    bad_categories[0] = "wrong_label"
    with pytest.raises(ValueError, match="mismatch"):
        verify_imagenet_class_indices(tuple(bad_categories))


def test_extract_imagenette_subset_is_deterministic_and_verifies_manifest(tmp_path: Path) -> None:
    tarball = _create_mock_imagenette_tarball(tmp_path / "mock.tgz", per_class=3)
    out_dir = tmp_path / "subset"
    manifest = tmp_path / "manifest.csv"

    # Without --update-manifest, missing reference manifest raises FileNotFoundError
    with pytest.raises(FileNotFoundError, match="update-manifest"):
        extract_imagenette_subset(
            tarball,
            output_dir=out_dir,
            per_class=2,
            split="val",
            manifest_path=manifest,
        )

    # Explicitly creating the reference manifest succeeds
    rows, images_dir, labels_csv = extract_imagenette_subset(
        tarball,
        output_dir=out_dir,
        per_class=2,
        split="val",
        manifest_path=manifest,
        update_manifest=True,
    )

    assert len(rows) == 20
    assert labels_csv.exists()
    assert manifest.exists()
    assert len(list(images_dir.glob("*.JPEG"))) == 20
    assert rows[0].image.startswith("n01440764_img_00")
    assert len(rows[0].sha256) == 64

    # Default mode verifies against the existing reference manifest without modifying it
    manifest_before = manifest.read_text(encoding="utf-8")
    rows_again, _, _ = extract_imagenette_subset(
        tarball,
        output_dir=out_dir,
        per_class=2,
        split="val",
        manifest_path=manifest,
    )
    assert rows_again == rows
    assert manifest.read_text(encoding="utf-8") == manifest_before

    # Local verification detects intact vs. tampered files
    verified_local = verify_local_subset_against_manifest(out_dir, manifest)
    assert verified_local == rows
    first_img = images_dir / rows[0].image
    original_bytes = first_img.read_bytes()
    first_img.write_bytes(original_bytes + b"tamper")
    assert verify_local_subset_against_manifest(out_dir, manifest) is None
    first_img.write_bytes(original_bytes)

    # Upstream drift fails verification and leaves the reference manifest untouched
    drifted_tar = _create_mock_imagenette_tarball(tmp_path / "drifted.tgz", per_class=3)
    # Tamper one expected hash in reference manifest to simulate upstream change
    tampered_manifest = tmp_path / "tampered_manifest.csv"
    tampered_text = manifest_before.replace(rows[0].sha256, "0" * 64, 1)
    tampered_manifest.write_text(tampered_text, encoding="utf-8")
    with pytest.raises(ValueError, match="does not match reference manifest"):
        extract_imagenette_subset(
            drifted_tar,
            output_dir=out_dir,
            per_class=2,
            split="val",
            manifest_path=tampered_manifest,
        )
    assert tampered_manifest.read_text(encoding="utf-8") == tampered_text
    assert load_manifest_csv(manifest) == rows


def test_parse_hf_rows_page_extracts_rows() -> None:
    payload = {
        "rows": [
            {
                "row_idx": 12,
                "row": {"label": 0, "image": {"src": "https://huggingface.co/img1.jpg"}},
            },
            {
                "row_idx": 19,
                "row": {"label": 4, "image": {"src": "https://huggingface.co/img2.jpg"}},
            },
        ]
    }
    assert parse_hf_rows_page(payload) == [
        (12, 0, "https://huggingface.co/img1.jpg"),
        (19, 4, "https://huggingface.co/img2.jpg"),
    ]


def test_real_benchmark_offline_pipeline_and_gallery_render(tmp_path: Path) -> None:
    labels_csv = tmp_path / "labels.csv"
    labels_csv.write_text(
        "image,class_index,synset,label\n"
        "beacon_target,10,n0001,beacon\n"
        "harmonic_grid,20,n0002,grid\n",
        encoding="utf-8",
    )

    clean_tax, matrix_rows, rank_sweep, gallery_cases, device_map = run_real_benchmark(
        models_to_run=("resnet18",),
        pretrained=False,
        seed=42,
        image_dir=None,
        labels_csv=labels_csv,
        epsilon=8.0 / 255.0,
        max_images=2,
        fast=True,
    )

    assert len(clean_tax) == 7  # baseline + 6 defenses
    assert any(r.threat_model == "Adaptive Exact (FFT Gauss)" for r in matrix_rows)
    assert any(r.threat_model == "Adaptive Exact (SVD)" for r in matrix_rows)
    assert any(r.threat_model == "BPDA (FFT Ideal)" for r in matrix_rows)
    assert len(rank_sweep) == 6
    assert len(gallery_cases) >= 1
    assert "resnet18" in device_map

    clean_csv, matrix_csv, sweep_csv, md_path = export_real_benchmark_reports(
        clean_tax,
        matrix_rows,
        rank_sweep,
        output_dir=tmp_path / "results",
        device_by_model=device_map,
        seed=42,
        epsilon=8.0 / 255.0,
        pretrained=False,
        fast=True,
        max_images=2,
        is_synthetic=True,
    )
    assert clean_csv.exists()
    assert matrix_csv.exists()
    assert sweep_csv.exists()
    summary = md_path.read_text(encoding="utf-8")
    assert "# faro-cv Synthetic-Image Offline (Untrained) Benchmark (resnet18)" in summary
    assert "50 real photographs" not in summary
    assert "PGD-4" in summary
    assert "Clean-Image Purification Tax" in summary
    assert "Adaptive Exact (FFT Gauss)" in summary
    assert "SVD Rank (k) Accuracy vs. Fidelity Trade-Off" in summary

    gallery_png = render_failure_gallery(
        gallery_cases,
        output_path=tmp_path / "failure-case-gallery.png",
    )
    assert gallery_png.exists()
    with Image.open(gallery_png) as img:
        assert img.width > 600
        assert img.height > 250
