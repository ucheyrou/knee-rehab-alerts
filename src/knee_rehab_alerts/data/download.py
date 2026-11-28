"""Download the KneE-PAD dataset from Zenodo (10.5281/zenodo.12112951).

KneE-PAD: Kasnesis et al., Scientific Data 2025, doi:10.1038/s41597-025-04963-4.
Licensed CC BY 4.0. The data are downloaded on demand and never committed to git.

Run ``uv run python -m knee_rehab_alerts.data.download --root data/raw/kneepad``.
"""

from __future__ import annotations

import argparse
import hashlib
import shutil
import urllib.request
import zipfile
from pathlib import Path

USER_AGENT = "knee-rehab-alerts/0.1"

KNEEPAD_FILES: list[tuple[str, str, str]] = [
    (
        "metadata.txt",
        "https://zenodo.org/api/records/12112951/files/metadata.txt/content",
        "81cd1a83a576effeb5e0ddb676acdee4",
    ),
    (
        "dataset.zip",
        "https://zenodo.org/api/records/12112951/files/dataset.zip/content",
        "7fb619392dd7cb5cf46ed30a8d94f224",
    ),
]


def md5sum(path: Path, chunk: int = 1 << 20) -> str:
    """Return the hex MD5 digest of a file, read in chunks."""
    digest = hashlib.md5()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            digest.update(block)
    return digest.hexdigest()


def fetch(url: str, dest: Path, md5: str) -> Path:
    """Download ``url`` to ``dest`` unless ``dest`` already has the expected MD5."""
    if dest.exists() and md5sum(dest) == md5:
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_suffix(dest.suffix + ".part")
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(request, timeout=60) as response, part.open("wb") as out:
        shutil.copyfileobj(response, out, 1 << 20)
    actual = md5sum(part)
    if actual != md5:
        part.unlink()
        raise ValueError(f"MD5 mismatch for {dest.name}: expected {md5}, got {actual}")
    part.replace(dest)
    return dest


def safe_extract(zip_path: Path, dest: Path) -> None:
    """Extract ``zip_path`` into ``dest``, rejecting members that escape ``dest``."""
    if (dest / "dataset").exists():
        return
    root = dest.resolve()
    with zipfile.ZipFile(zip_path) as archive:
        for name in archive.namelist():
            target = (root / name).resolve()
            if not target.is_relative_to(root):
                raise ValueError(f"Unsafe path in archive: {name!r}")
        archive.extractall(root)


def download_kneepad(root: Path = Path("data/raw/kneepad")) -> Path:
    """Fetch the KneE-PAD metadata and dataset archive into ``root`` and extract the archive."""
    root.mkdir(parents=True, exist_ok=True)
    paths = {name: fetch(url, root / name, md5) for name, url, md5 in KNEEPAD_FILES}
    safe_extract(paths["dataset.zip"], root)
    return root


def main() -> None:
    parser = argparse.ArgumentParser(description="Download the KneE-PAD dataset from Zenodo.")
    parser.add_argument("--root", type=Path, default=Path("data/raw/kneepad"))
    args = parser.parse_args()
    root = download_kneepad(args.root)
    print(f"KneE-PAD ready in {root} ({len(KNEEPAD_FILES)} files checked by MD5)")


if __name__ == "__main__":
    main()
