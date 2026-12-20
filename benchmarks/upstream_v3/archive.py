"""Verified access to the privately supplied RKO C++ 3.0 archive.

Objective:
- Accept the owner-supplied `RKO_cpp_v3.0.zip` only when its SHA-256 matches the pinned digest,
  and extract it outside the repository so the archive and its documentation are never committed.

Technical approach:
- The digest is compared in streaming chunks before any member is read.
- Extraction is refused when the destination already holds files, and every member name is
  checked for absolute paths and parent-directory segments before writing.
- The returned tree is the `Program/` folder, which holds the C++ sources and configuration files.

Flow (pseudocode):
1. Stream the archive through SHA-256 and compare with the pinned digest.
2. Refuse a non-empty destination.
3. Reject unsafe member names, then extract every member under the destination.
4. Return the path of the `Program/` folder.

Important criteria:
- A digest mismatch raises before extraction; no other version is ever substituted.
- The archive is read-only input; nothing is copied into the repository.

Inputs/Outputs:
- Input: archive path, destination folder and expected SHA-256 hex digest.
- Output: path of the extracted `Program/` folder and the verified digest.
"""

import hashlib
import zipfile
from pathlib import Path

EXPECTED_SHA256 = "878e6d5d968f9deafc541e1a4f6e205960ae17ba1107d071144a8888d3fe3e96"
PROGRAM_FOLDER = "Program"
CHUNK_BYTES = 1 << 20


class ArchiveError(RuntimeError):
    """Raised when the archive is missing, fails its digest or contains unsafe members."""


def sha256_file(path: Path) -> str:
    """Return the SHA-256 hex digest of a file, read in fixed-size chunks.

    Args:
        path (Path): File to hash.

    Returns:
        str: Lowercase hexadecimal digest.

    Raises:
        OSError: If the file cannot be read.
    """
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(CHUNK_BYTES), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_archive(path: Path, expected: str = EXPECTED_SHA256) -> str:
    """Check that an archive exists and matches the pinned digest.

    Args:
        path (Path): Archive to verify.
        expected (str): Lowercase hexadecimal SHA-256 that the archive must have.

    Returns:
        str: The verified digest.

    Raises:
        ArchiveError: If the file is missing or its digest differs from `expected`.
    """
    if not path.is_file():
        raise ArchiveError(f"RKO C++ 3.0 archive not found: {path}")
    actual = sha256_file(path)
    if actual != expected:
        raise ArchiveError(f"SHA-256 mismatch for {path}: expected {expected}, got {actual}")
    return actual


def _safe_member(name: str) -> bool:
    """Tell whether a zip member name stays inside the extraction folder.

    Args:
        name (str): Member name as stored in the archive.

    Returns:
        bool: False for absolute names, drive letters and any `..` segment.
    """
    parts = Path(name).parts
    if name.startswith(("/", "\\")) or ":" in name.split("/")[0]:
        return False
    return ".." not in parts and not Path(name).is_absolute()


def extract_program(archive: Path, destination: Path, expected: str = EXPECTED_SHA256) -> Path:
    """Verify the archive and extract it into an empty destination folder.

    Args:
        archive (Path): Owner-supplied RKO C++ 3.0 zip file.
        destination (Path): Folder to create or reuse when it is empty.
        expected (str): Digest the archive must match before extraction.

    Returns:
        Path: The extracted `Program/` folder.

    Raises:
        ArchiveError: If the digest differs, the destination is not empty, a member name is
            unsafe, or the archive has no `Program/` folder.
        zipfile.BadZipFile: If the file is not a valid zip archive.
    """
    verify_archive(archive, expected)
    if destination.exists() and any(destination.iterdir()):
        raise ArchiveError(f"destination is not empty: {destination}")
    destination.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive) as bundle:
        _check_members(bundle.namelist())
        bundle.extractall(destination)
    return destination / PROGRAM_FOLDER


def _check_members(names: list[str]) -> None:
    """Reject archives with unsafe member names or without the `Program/` folder.

    Args:
        names (list[str]): Member names of the archive.

    Raises:
        ArchiveError: If a member name is unsafe or no member lies under `Program/`.
    """
    unsafe = [name for name in names if not _safe_member(name)]
    if unsafe:
        raise ArchiveError(f"unsafe member names in archive: {unsafe[:3]}")
    if not any(name.startswith(f"{PROGRAM_FOLDER}/") for name in names):
        raise ArchiveError(f"archive has no {PROGRAM_FOLDER}/ folder")
