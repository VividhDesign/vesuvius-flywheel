"""Pinned HuggingFace weight downloader with strict SHA256 verification."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from typing import Any

from huggingface_hub import hf_hub_download


def _default_manifest_path() -> Path:
    return Path(__file__).resolve().parents[3] / "configs" / "weights_manifest.json"


@dataclass(frozen=True)
class PinnedWeightSpec:
    repo_id: str
    filename: str
    revision: str
    sha256: str | None
    size: int | None


def load_weights_manifest(path: Path | str | None = None) -> dict[str, Any]:
    p = Path(path) if path else _default_manifest_path()
    return json.loads(p.read_text(encoding="utf-8"))


def sha256_file(path: Path | str, *, chunk_bytes: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        while True:
            buf = f.read(chunk_bytes)
            if not buf:
                break
            h.update(buf)
    return h.hexdigest()


def get_pinned_spec(
    repo_id: str,
    filename: str,
    *,
    manifest_path: Path | str | None = None,
) -> PinnedWeightSpec:
    manifest = load_weights_manifest(manifest_path)
    if repo_id not in manifest:
        raise KeyError(f"Repository {repo_id!r} not in weights manifest")
    repo_entry = manifest[repo_id]
    files = repo_entry.get("files", {})
    if filename not in files:
        raise KeyError(f"File {filename!r} not pinned for {repo_id!r}")
    fmeta = files[filename]
    return PinnedWeightSpec(
        repo_id=repo_id,
        filename=filename,
        revision=str(repo_entry["revision"]),
        sha256=fmeta.get("sha256"),
        size=fmeta.get("size"),
    )


def download_pinned_weight(
    repo_id: str,
    filename: str,
    *,
    cache_dir: Path | str | None = None,
    manifest_path: Path | str | None = None,
    verify_sha256: bool = True,
) -> Path:
    """Download a pinned HuggingFace artifact at its exact commit hash and verify SHA256."""
    spec = get_pinned_spec(repo_id, filename, manifest_path=manifest_path)
    local_path = Path(
        hf_hub_download(
            repo_id=spec.repo_id,
            filename=spec.filename,
            revision=spec.revision,
            cache_dir=str(cache_dir) if cache_dir else None,
        )
    )
    if verify_sha256 and spec.sha256 is not None:
        actual = sha256_file(local_path)
        if actual != spec.sha256:
            raise ValueError(
                f"SHA256 mismatch for {spec.repo_id}/{spec.filename}@{spec.revision}: "
                f"expected {spec.sha256}, got {actual}"
            )
    return local_path
