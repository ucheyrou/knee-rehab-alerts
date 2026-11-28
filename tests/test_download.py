"""KneE-PAD download helpers, tested offline (urlopen is monkeypatched)."""

import hashlib
import io
import urllib.request
import zipfile
from pathlib import Path

import pytest

from knee_rehab_alerts.data import download as dl


def test_md5sum_matches_hashlib(tmp_path: Path) -> None:
    payload = b"knee rehab" * 100_000
    path = tmp_path / "blob.bin"
    path.write_bytes(payload)
    assert dl.md5sum(path, chunk=4096) == hashlib.md5(payload).hexdigest()


def test_fetch_skips_when_md5_matches(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    content = b"already here"
    dest = tmp_path / "metadata.txt"
    dest.write_bytes(content)

    def boom(*args: object, **kwargs: object) -> None:
        raise AssertionError("network must not be used")

    monkeypatch.setattr(urllib.request, "urlopen", boom)
    result = dl.fetch("https://example.invalid/x", dest, hashlib.md5(content).hexdigest())
    assert result == dest
    assert dest.read_bytes() == content


def test_fetch_raises_on_md5_mismatch(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        urllib.request, "urlopen", lambda *args, **kwargs: io.BytesIO(b"wrong content")
    )
    dest = tmp_path / "dataset.zip"
    with pytest.raises(ValueError, match="MD5 mismatch"):
        dl.fetch("https://example.invalid/x", dest, "0" * 32)
    assert not dest.exists()
    assert not (tmp_path / "dataset.zip.part").exists()


def test_safe_extract_rejects_path_traversal(tmp_path: Path) -> None:
    zip_path = tmp_path / "evil.zip"
    with zipfile.ZipFile(zip_path, "w") as archive:
        archive.writestr("../evil.txt", "nope")
    dest = tmp_path / "out"
    dest.mkdir()
    with pytest.raises(ValueError, match="Unsafe path"):
        dl.safe_extract(zip_path, dest)
    assert not (tmp_path / "evil.txt").exists()


def test_safe_extract_extracts_normal_zip(tmp_path: Path) -> None:
    zip_path = tmp_path / "dataset.zip"
    with zipfile.ZipFile(zip_path, "w") as archive:
        archive.writestr("dataset/Subject_1/0/Trial_1/emg.txt", "signal")
    dest = tmp_path / "out"
    dest.mkdir()
    dl.safe_extract(zip_path, dest)
    assert (dest / "dataset" / "Subject_1" / "0" / "Trial_1" / "emg.txt").read_text() == "signal"
