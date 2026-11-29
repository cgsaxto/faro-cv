"""Prepare a deterministic, balanced ImageNette validation subset for pretrained evaluation.

Supports two reproducible sources of real photographs from an Imagenette validation split
(five per class across ten ImageNet classes):
  1. **Official Hugging Face Datasets Server (default, ~2-3 MB total)**: fetches only the
     exact ``per_class`` x 10 = 50 validation images from
     ``leandrodevai/imagenette-320px-resplit`` (config ``320px``, split ``validation``)
     via ``https://datasets-server.huggingface.co`` without downloading the full 326 MB
     training+validation archive.
  2. **Local Fast.ai tarball (``--tarball``)**: deterministically extracts the first
     ``per_class`` lexicographically sorted validation images per synset from a local
     ``imagenette2-320.tgz`` archive.

Outputs:
    - ``<output_dir>/images/<synset>_<filename>`` (gitignored under ``data/``)
    - ``<output_dir>/labels.csv`` (``image,class_index,synset,label,sha256``)
    - Verified reference provenance manifest (``--manifest-path``) containing filenames,
      ImageNet-1K class indices, and SHA-256 digests without committing image binaries.
      By default, prepared/local images are verified against ``--manifest-path`` without
      modifying it; pass ``--update-manifest`` only when intentionally updating the dataset.

Usage:
    .venv/bin/python experiments/prepare_imagenette_subset.py --per-class 5
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import tarfile
import time
import urllib.parse
import urllib.request
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

HF_DATASETS_SERVER = "https://datasets-server.huggingface.co"
HF_IMAGENETTE_DATASET = "leandrodevai/imagenette-320px-resplit"
HF_IMAGENETTE_CONFIG = "320px"

# Ordered list matching ImageNette's canonical 0..9 ClassLabel indices and ImageNet-1K indices.
IMAGENETTE_ORDERED_CLASSES: tuple[tuple[str, int, str], ...] = (
    ("n01440764", 0, "tench"),
    ("n02102040", 217, "English springer"),
    ("n02979186", 482, "cassette player"),
    ("n03000684", 491, "chain saw"),
    ("n03028079", 497, "church"),
    ("n03394916", 566, "French horn"),
    ("n03417042", 569, "garbage truck"),
    ("n03425413", 571, "gas pump"),
    ("n03445777", 574, "golf ball"),
    ("n03888257", 701, "parachute"),
)

# Exact mapping from ImageNette WordNet synset IDs to ImageNet-1K (ILSVRC2012) class indices.
IMAGENETTE_CLASSES: dict[str, tuple[int, str]] = {
    synset: (cls_idx, label) for synset, cls_idx, label in IMAGENETTE_ORDERED_CLASSES
}

VALID_IMAGE_EXTS: frozenset[str] = frozenset({".jpg", ".jpeg", ".png", ".webp"})


@dataclass(frozen=True, slots=True)
class DatasetManifestRow:
    """Single deterministic sample entry with ground-truth class index and SHA-256."""

    image: str
    class_index: int
    synset: str
    label: str
    sha256: str


def verify_imagenet_class_indices(categories: tuple[str, ...]) -> None:
    """Assert that every ImageNette synset maps to the exact torchvision ImageNet-1K label."""
    for synset, (cls_idx, expected_label) in IMAGENETTE_CLASSES.items():
        if cls_idx < 0 or cls_idx >= len(categories):
            raise ValueError(
                f"Class index {cls_idx} for {synset} out of range (len={len(categories)})."
            )
        actual = categories[cls_idx]
        if actual.lower() != expected_label.lower():
            raise ValueError(
                f"ImageNet-1K index mismatch for {synset} (idx={cls_idx}): "
                f"expected '{expected_label}', got '{actual}'."
            )


def _clear_stale_images(images_dir: Path) -> None:
    images_dir.mkdir(parents=True, exist_ok=True)
    for stale in images_dir.iterdir():
        if stale.is_file() and stale.suffix.lower() in VALID_IMAGE_EXTS:
            stale.unlink()


def _http_get_bytes(
    url: str,
    *,
    timeout: float = 30.0,
    retries: int = 4,
    client: Any = None,
) -> bytes:
    last_exc: Exception | None = None
    for attempt in range(retries):
        try:
            if client is not None:
                resp = client.get(url, timeout=timeout)
                resp.raise_for_status()
                return bytes(resp.content)
            req = urllib.request.Request(url, headers={"User-Agent": "faro-cv-benchmark/0.1"})
            with urllib.request.urlopen(req, timeout=timeout) as uresp:
                return bytes(uresp.read())
        except Exception as exc:
            last_exc = exc
            if attempt + 1 < retries:
                time.sleep(0.5 * (2**attempt))
    assert last_exc is not None
    raise last_exc


def _open_http_client() -> Any:
    try:
        import httpx

        return httpx.Client(
            follow_redirects=True,
            headers={"User-Agent": "faro-cv-benchmark/0.1"},
            timeout=30.0,
        )
    except ImportError:
        return None


def parse_hf_rows_page(payload: dict[str, Any]) -> list[tuple[int, int, str]]:
    """Extract deterministic ``(row_idx, hf_label_idx, image_src_url)`` triples from ``/rows``."""
    rows_raw = payload.get("rows")
    if not isinstance(rows_raw, list):
        raise ValueError("Unexpected Hugging Face response: missing 'rows' list.")
    extracted: list[tuple[int, int, str]] = []
    for item in rows_raw:
        if not isinstance(item, dict):
            continue
        row_idx = int(item.get("row_idx", len(extracted)))
        row_obj = item.get("row")
        if not isinstance(row_obj, dict):
            continue
        label_raw = row_obj.get("label")
        image_obj = row_obj.get("image")
        if not isinstance(label_raw, int) or not isinstance(image_obj, dict):
            continue
        src = image_obj.get("src")
        if not isinstance(src, str):
            continue
        extracted.append((row_idx, label_raw, src))
    return extracted


def fetch_imagenette_subset_from_hf(
    *,
    output_dir: Path,
    per_class: int = 5,
    split: str = "validation",
    dataset: str = HF_IMAGENETTE_DATASET,
    config: str = HF_IMAGENETTE_CONFIG,
    manifest_path: Path | None = None,
    update_manifest: bool = False,
    page_size: int = 100,
) -> tuple[list[DatasetManifestRow], Path, Path]:
    """Fetch ``per_class`` x 10 Imagenette validation-split images from Hugging Face ``/rows``."""
    if per_class <= 0:
        raise ValueError(f"per_class must be positive, got {per_class}.")

    images_dir = output_dir / "images"
    _clear_stale_images(images_dir)

    num_classes = len(IMAGENETTE_ORDERED_CLASSES)
    collected: dict[int, list[tuple[int, str]]] = {i: [] for i in range(num_classes)}
    client = _open_http_client()
    try:
        offset = 0
        while any(len(v) < per_class for v in collected.values()):
            query = urllib.parse.urlencode(
                {
                    "dataset": dataset,
                    "config": config,
                    "split": split,
                    "offset": str(offset),
                    "length": str(page_size),
                }
            )
            rows_url = f"{HF_DATASETS_SERVER}/rows?{query}"
            payload = json.loads(_http_get_bytes(rows_url, client=client).decode("utf-8"))
            entries = parse_hf_rows_page(payload)
            if not entries:
                break
            for row_idx, hf_label_idx, src_url in entries:
                if hf_label_idx in collected and len(collected[hf_label_idx]) < per_class:
                    collected[hf_label_idx].append((row_idx, src_url))
            offset += len(entries)

        rows: list[DatasetManifestRow] = []
        for hf_label_idx, (synset, cls_idx, label) in enumerate(IMAGENETTE_ORDERED_CLASSES):
            picked = collected[hf_label_idx]
            if len(picked) < per_class:
                raise ValueError(
                    f"Hugging Face split '{split}' returned only {len(picked)} images for class "
                    f"{hf_label_idx} ({synset}, requested {per_class})."
                )
            for rank, (row_idx, src_url) in enumerate(picked[:per_class]):
                raw = _http_get_bytes(src_url, client=client)
                digest = hashlib.sha256(raw).hexdigest()
                out_name = f"{synset}_hf{row_idx:04d}_{rank:02d}.jpg"
                (images_dir / out_name).write_bytes(raw)
                rows.append(
                    DatasetManifestRow(
                        image=out_name,
                        class_index=cls_idx,
                        synset=synset,
                        label=label,
                        sha256=digest,
                    )
                )
    finally:
        if client is not None:
            client.close()

    labels_csv = output_dir / "labels.csv"
    _write_manifest_csv(labels_csv, rows)
    if manifest_path is not None:
        if update_manifest:
            manifest_path.parent.mkdir(parents=True, exist_ok=True)
            _write_manifest_csv(manifest_path, rows)
        else:
            verify_rows_against_manifest(rows, manifest_path)

    return rows, images_dir, labels_csv


def extract_imagenette_subset(
    tarball_path: Path,
    *,
    output_dir: Path,
    per_class: int = 5,
    split: str = "val",
    manifest_path: Path | None = None,
    update_manifest: bool = False,
) -> tuple[list[DatasetManifestRow], Path, Path]:
    """Deterministically extract ``per_class`` sorted images per synset from a local tarball."""
    if per_class <= 0:
        raise ValueError(f"per_class must be positive, got {per_class}.")

    images_dir = output_dir / "images"
    _clear_stale_images(images_dir)

    members_by_synset: dict[str, list[tarfile.TarInfo]] = {
        synset: [] for synset in sorted(IMAGENETTE_CLASSES)
    }

    with tarfile.open(tarball_path, mode="r:*") as archive:
        for member in archive.getmembers():
            if not member.isfile():
                continue
            parts = Path(member.name).parts
            if len(parts) < 3:
                continue
            if parts[-3] != split:
                continue
            synset = parts[-2]
            if synset not in members_by_synset:
                continue
            if Path(parts[-1]).suffix.lower() not in VALID_IMAGE_EXTS:
                continue
            members_by_synset[synset].append(member)

        rows: list[DatasetManifestRow] = []
        for synset in sorted(IMAGENETTE_CLASSES):
            candidates = sorted(members_by_synset[synset], key=lambda m: Path(m.name).name)
            if len(candidates) < per_class:
                raise ValueError(
                    f"Synset '{synset}' in split '{split}' has only {len(candidates)} images "
                    f"(requested per_class={per_class})."
                )
            cls_idx, label = IMAGENETTE_CLASSES[synset]
            for member in candidates[:per_class]:
                orig_name = Path(member.name).name
                out_name = f"{synset}_{orig_name}"
                extracted = archive.extractfile(member)
                if extracted is None:
                    raise RuntimeError(f"Failed to read archive member '{member.name}'.")
                raw = extracted.read()
                digest = hashlib.sha256(raw).hexdigest()
                (images_dir / out_name).write_bytes(raw)
                rows.append(
                    DatasetManifestRow(
                        image=out_name,
                        class_index=cls_idx,
                        synset=synset,
                        label=label,
                        sha256=digest,
                    )
                )

    labels_csv = output_dir / "labels.csv"
    _write_manifest_csv(labels_csv, rows)
    if manifest_path is not None:
        if update_manifest:
            manifest_path.parent.mkdir(parents=True, exist_ok=True)
            _write_manifest_csv(manifest_path, rows)
        else:
            verify_rows_against_manifest(rows, manifest_path)

    return rows, images_dir, labels_csv


def _write_manifest_csv(path: Path, rows: Sequence[DatasetManifestRow]) -> None:
    fieldnames = ["image", "class_index", "synset", "label", "sha256"]
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(asdict(row))


def load_manifest_csv(path: Path) -> list[DatasetManifestRow]:
    """Load a reference dataset manifest CSV into typed ``DatasetManifestRow`` entries."""
    rows: list[DatasetManifestRow] = []
    with path.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        for item in reader:
            rows.append(
                DatasetManifestRow(
                    image=str(item["image"]).strip(),
                    class_index=int(str(item["class_index"]).strip()),
                    synset=str(item["synset"]).strip(),
                    label=str(item["label"]).strip(),
                    sha256=str(item["sha256"]).strip(),
                )
            )
    return rows


def verify_rows_against_manifest(
    rows: Sequence[DatasetManifestRow],
    reference_path: Path,
) -> None:
    """Verify prepared subset rows match the published reference manifest without modifying it."""
    if not reference_path.exists():
        raise FileNotFoundError(
            f"Reference manifest not found at {reference_path}. "
            "Pass --update-manifest to create it explicitly."
        )
    expected = load_manifest_csv(reference_path)
    actual = list(rows)
    if actual == expected:
        return

    details: list[str] = []
    if len(actual) != len(expected):
        details.append(f"row count expected {len(expected)}, got {len(actual)}")
    expected_by_name = {r.image: r for r in expected}
    actual_by_name = {r.image: r for r in actual}
    for name in sorted(set(expected_by_name) | set(actual_by_name)):
        exp = expected_by_name.get(name)
        act = actual_by_name.get(name)
        if exp is None:
            details.append(f"unexpected image '{name}'")
        elif act is None:
            details.append(f"missing image '{name}'")
        elif exp != act:
            details.append(
                f"'{name}': expected sha256={exp.sha256[:12]}... (cls={exp.class_index}), "
                f"got sha256={act.sha256[:12]}... (cls={act.class_index})"
            )
        if len(details) >= 5:
            break
    if not details:
        details.append("row ordering differs from reference manifest")
    summary = "; ".join(details)
    raise ValueError(
        f"Prepared dataset does not match reference manifest {reference_path}: {summary}. "
        "Reference manifest was NOT modified. Pass --update-manifest only if intentionally "
        "updating the published dataset."
    )


def verify_local_subset_against_manifest(
    output_dir: Path,
    reference_path: Path,
) -> list[DatasetManifestRow] | None:
    """Return verified rows if ``output_dir/images`` already matches ``reference_path``."""
    images_dir = output_dir / "images"
    if not reference_path.exists() or not images_dir.is_dir():
        return None
    expected = load_manifest_csv(reference_path)
    if not expected:
        return None

    actual_files = {
        p.name for p in images_dir.iterdir() if p.is_file() and p.suffix.lower() in VALID_IMAGE_EXTS
    }
    expected_files = {r.image for r in expected}
    if actual_files != expected_files:
        return None

    for row in expected:
        img_path = images_dir / row.image
        digest = hashlib.sha256(img_path.read_bytes()).hexdigest()
        if digest != row.sha256:
            return None

    labels_csv = output_dir / "labels.csv"
    if not labels_csv.exists() or load_manifest_csv(labels_csv) != expected:
        _write_manifest_csv(labels_csv, expected)
    return expected


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Fetch or verify a deterministic ImageNette validation subset against the "
            "published SHA-256 reference manifest."
        )
    )
    parser.add_argument("--per-class", type=int, default=5)
    parser.add_argument("--split", default="validation", choices=["validation", "test", "val"])
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data/imagenette_val50"),
    )
    parser.add_argument(
        "--tarball",
        type=Path,
        default=None,
        help="Optional local path to imagenette2-320.tgz (uses tarball instead of Hugging Face).",
    )
    parser.add_argument(
        "--manifest-path",
        type=Path,
        default=Path("experiments/results/imagenette_val50_manifest.csv"),
    )
    parser.add_argument(
        "--update-manifest",
        action="store_true",
        help=(
            "Overwrite --manifest-path with newly computed hashes instead of verifying "
            "against the published reference manifest."
        ),
    )
    parser.add_argument(
        "--force-download",
        action="store_true",
        help="Re-fetch or re-extract images even if local files match --manifest-path.",
    )
    args = parser.parse_args()

    # Cross-check ImageNet-1K class indices against torchvision metadata
    from torchvision import models

    categories = tuple(str(c) for c in models.ResNet18_Weights.DEFAULT.meta["categories"])
    verify_imagenet_class_indices(categories)

    expected_count = args.per_class * len(IMAGENETTE_ORDERED_CLASSES)
    if (
        not args.update_manifest
        and not args.force_download
        and args.manifest_path is not None
        and args.manifest_path.exists()
    ):
        verified = verify_local_subset_against_manifest(args.output_dir, args.manifest_path)
        if verified is not None and len(verified) == expected_count:
            print(
                f"Verified {len(verified)} existing local images against reference manifest "
                "(all SHA-256 digests match)."
            )
            print(f"  Images   : {args.output_dir / 'images'}")
            print(f"  Labels   : {args.output_dir / 'labels.csv'}")
            print(f"  Manifest : {args.manifest_path} (verified, untouched)")
            return

    if args.tarball is not None:
        tar_split = "val" if args.split == "validation" else args.split
        rows, images_dir, labels_csv = extract_imagenette_subset(
            args.tarball,
            output_dir=args.output_dir,
            per_class=args.per_class,
            split=tar_split,
            manifest_path=args.manifest_path,
            update_manifest=args.update_manifest,
        )
    else:
        hf_split = "validation" if args.split == "val" else args.split
        rows, images_dir, labels_csv = fetch_imagenette_subset_from_hf(
            output_dir=args.output_dir,
            per_class=args.per_class,
            split=hf_split,
            manifest_path=args.manifest_path,
            update_manifest=args.update_manifest,
        )

    manifest_status = (
        "updated (--update-manifest)" if args.update_manifest else "verified (exact SHA-256 match)"
    )
    print(f"Prepared {len(rows)} labeled ImageNette ({args.split}) images across 10 classes.")
    print(f"  Images   : {images_dir}")
    print(f"  Labels   : {labels_csv}")
    print(f"  Manifest : {args.manifest_path} ({manifest_status})")


if __name__ == "__main__":
    main()
