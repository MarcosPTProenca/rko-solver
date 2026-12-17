"""Release payload types and bounded source archive inspection.

Objective:
- Represent verified distribution identities and inspect source archives without extracting files.

Technical approach:
- Check the archive's expanded size and entry count before reading required members.
- Compare bundled license bytes with the approved source when building a payload.

Flow (pseudocode):
1. Bound and inspect archive entries.
2. Read package metadata and licenses from regular files.
3. Return member names and metadata to the release validation policy.

Important criteria:
- Reject links and non-file members used as package metadata or licenses.

Inputs/Outputs:
- Input: Distribution paths, expected archive prefix, and optional trusted license root.
- Output: Source archive names and metadata, or a validation error.
"""

import tarfile
from pathlib import Path
from typing import TypedDict


class ReleaseArtifact(TypedDict):
    """Describe the verified identity of one distribution file.

    Responsibilities:
    - Record the file name, target, length, and content digest.

    Attributes:
        filename (str): File name inside the distribution directory.
        platform (str): Supported wheel target or source distribution marker.
        size (int): File length in bytes.
        sha256 (str): Hexadecimal file digest.
    """

    filename: str
    platform: str
    size: int
    sha256: str


class ReleaseManifest(TypedDict):
    """Bind distribution files to the exact source and version.

    Responsibilities:
    - Describe the immutable manifest checked before promotion.

    Attributes:
        schema_version (int): Manifest format version.
        distribution (str): Distribution name.
        version (str): Normalized package version.
        tag (str): Matching release tag.
        source_sha (str): Source commit identifier.
        files (list[ReleaseArtifact]): Verified distribution metadata.
    """

    schema_version: int
    distribution: str
    version: str
    tag: str
    source_sha: str
    files: list[ReleaseArtifact]


class SourceArchive:
    """Inspect source distributions without writing archive members to disk.

    Responsibilities:
    - Enforce expanded size and member count limits.
    - Read required metadata and check license files.
    """

    @classmethod
    def inspect(
        cls, path: Path, prefix: str, licenses: tuple[str, ...], source: Path | None
    ) -> tuple[list[str], bytes]:
        """Check source archive members and return package metadata.

        Args:
            path (Path): Source distribution archive.
            prefix (str): Expected top-level prefix including its trailing slash.
            licenses (tuple[str, ...]): Required license and notice paths.
            source (Path | None): Trusted source root for content comparisons, if required.

        Returns:
            tuple[list[str], bytes]: Archive member names and package metadata bytes.

        Raises:
            ValueError: If member limits or the source content policy are violated.
            KeyError: If a required member is absent.
            OSError: If the archive or trusted source cannot be read.
        """
        with tarfile.open(path) as archive:
            names = cls._bounded_member_names(archive)
            metadata = cls._read_tar_member(archive, prefix + "PKG-INFO")
            for name in licenses:
                content = cls._read_tar_member(archive, prefix + name)
                if source is not None and content != (source / name).read_bytes():
                    raise ValueError("Source license/notice differs from approved source.")
        return names, metadata

    @staticmethod
    def _bounded_member_names(archive: tarfile.TarFile) -> list[str]:
        """Read the inventory within its count and expanded-size limits.

        Args:
            archive (tarfile.TarFile): Open source archive.

        Returns:
            list[str]: Archive member names in header order.

        Raises:
            ValueError: If the archive exceeds a limit or contains a link.
        """
        members: list[tarfile.TarInfo] = []
        expanded = 0
        for member in archive:
            expanded += member.size
            if len(members) >= 5000 or member.size > 5_000_000 or expanded > 100_000_000:
                raise ValueError("Source archive exceeds its expanded-size/count bound.")
            members.append(member)
        if any(member.issym() or member.islnk() for member in members):
            raise ValueError("Release source archives cannot contain links.")
        return [member.name for member in members]

    @staticmethod
    def _read_tar_member(archive: tarfile.TarFile, name: str) -> bytes:
        """Read a required file from an open source archive.

        Args:
            archive (tarfile.TarFile): Open source archive.
            name (str): Exact required member path.

        Returns:
            bytes: Contents of the member.

        Raises:
            ValueError: If the archive member cannot be read as a file.
            KeyError: If the required member does not exist.
        """
        member = archive.extractfile(name)
        if member is None:
            raise ValueError(f"Source archive member {name!r} must be a file.")
        with member:
            return member.read()
