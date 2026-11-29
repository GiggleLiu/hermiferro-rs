#!/usr/bin/env python3
"""Generate a Julia Artifacts.toml from hermiferro .tar.gz release archives."""

from __future__ import annotations

import argparse
import hashlib
import re
import tarfile
from pathlib import Path

PLATFORM_SPECS = [
    ("aarch64-apple-darwin", "tar.gz", {"arch": "aarch64", "os": "macos"}),
    ("x86_64-apple-darwin", "tar.gz", {"arch": "x86_64", "os": "macos"}),
    (
        "x86_64-unknown-linux-gnu",
        "tar.gz",
        {"arch": "x86_64", "libc": "glibc", "os": "linux"},
    ),
    ("x86_64-pc-windows-msvc", "tar.gz", {"arch": "x86_64", "os": "windows"}),
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def git_blob_hash(data: bytes) -> bytes:
    header = f"blob {len(data)}\0".encode("ascii")
    return hashlib.sha1(header + data).digest()


def git_tree_hash_dict(tree: dict) -> bytes:
    """Compute Git tree SHA-1 matching Julia's Pkg.GitTools.tree_hash."""
    entries: list[tuple[bytes, bytes, bytes]] = []
    for name, value in tree.items():
        name_bytes = name.encode("utf-8")
        if isinstance(value, dict):
            sort_key = name_bytes + b"/"
            mode = b"40000"
            digest = git_tree_hash_dict(value)
        else:
            mode, digest = value
            sort_key = name_bytes
        entries.append((sort_key, mode + b" " + name_bytes + b"\0" + digest, digest))
    entries.sort(key=lambda item: item[0])
    body = b"".join(raw for _, raw, _ in entries)
    header = f"tree {len(body)}\0".encode("ascii")
    return hashlib.sha1(header + body).digest()


def insert_entry(root: dict, rel_path: str, mode: bytes, data: bytes) -> None:
    parts = [p for p in rel_path.replace("\\", "/").split("/") if p and p != "."]
    if not parts or any(p == ".." for p in parts):
        raise ValueError(f"unsafe archive member path: {rel_path}")
    node = root
    for part in parts[:-1]:
        child = node.setdefault(part, {})
        if not isinstance(child, dict):
            raise ValueError(f"path conflict at {part} in {rel_path}")
        node = child
    node[parts[-1]] = (mode, git_blob_hash(data))


def archive_tree_hash(path: Path) -> str:
    """Return the lowercase hex git-tree-sha1 of an extracted .tar.gz archive."""
    root: dict = {}
    if not (path.name.endswith(".tar.gz") or path.name.endswith(".tgz")):
        raise ValueError(
            f"Julia Pkg.Artifacts requires a .tar.gz archive; got {path.name}"
        )
    with tarfile.open(path, "r:gz") as tf:
        for member in tf.getmembers():
            if member.isdir():
                continue
            if member.issym():
                insert_entry(
                    root,
                    member.name,
                    b"120000",
                    member.linkname.encode("utf-8"),
                )
            elif member.isfile():
                stream = tf.extractfile(member)
                assert stream is not None
                data = stream.read()
                mode = b"100755" if (member.mode & 0o111) else b"100644"
                insert_entry(root, member.name, mode, data)
    return git_tree_hash_dict(root).hex()


def read_crate_version(repo_root: Path) -> str:
    cargo = (repo_root / "Cargo.toml").read_text(encoding="utf-8")
    m = re.search(r'(?m)^version\s*=\s*"([^"]+)"', cargo)
    if not m:
        raise RuntimeError("could not find version in Cargo.toml")
    return m.group(1)


def render_artifacts_toml(
    releases_dir: Path,
    url_prefix: str,
    version: str,
    artifact_name: str = "hermiferro",
    lazy: bool = True,
    require_all: bool = False,
) -> str:
    prefix = url_prefix.rstrip("/")
    sections: list[str] = [
        f"# Auto-generated for hermiferro v{version} by tools/generate_artifacts_toml.py",
        "",
    ]
    found = 0
    for target, ext, fields in PLATFORM_SPECS:
        filename = f"hermiferro-v{version}-{target}.{ext}"
        archive = releases_dir / filename
        if not archive.is_file():
            if require_all:
                raise FileNotFoundError(f"missing release archive: {archive}")
            continue
        found += 1
        tree_sha1 = archive_tree_hash(archive)
        archive_sha256 = sha256_file(archive)
        url = f"{prefix}/{filename}"
        lines = [f"[[{artifact_name}]]"]
        for k, v in sorted(fields.items()):
            lines.append(f'{k} = "{v}"')
        lines.append(f'git-tree-sha1 = "{tree_sha1}"')
        if lazy:
            lines.append("lazy = true")
        lines.append("")
        lines.append(f"    [[{artifact_name}.download]]")
        lines.append(f'    sha256 = "{archive_sha256}"')
        lines.append(f'    url = "{url}"')
        lines.append("")
        sections.append("\n".join(lines))
    if found == 0:
        raise RuntimeError(
            f"no hermiferro-v{version}-*.tar.gz archives found in {releases_dir}"
        )
    return "\n".join(sections)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--releases-dir", type=Path, required=True)
    url_group = parser.add_mutually_exclusive_group(required=True)
    url_group.add_argument(
        "--url-prefix",
        help="Direct download URL prefix containing the archives (e.g. https://github.com/GiggleLiu/hermiferro-rs/releases/download/v0.1.0)",
    )
    url_group.add_argument(
        "--base-url",
        help="Static site base URL (archives resolved at <base-url>/releases/<filename>)",
    )
    parser.add_argument("--version", default=None)
    parser.add_argument("--artifact-name", default="hermiferro")
    parser.add_argument(
        "--eager",
        action="store_true",
        help="Omit lazy = true (default is lazy = true for on-demand download)",
    )
    parser.add_argument("--require-all", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parent.parent
    version = args.version or read_crate_version(repo_root)
    url_prefix = (
        args.url_prefix
        if args.url_prefix
        else f"{args.base_url.rstrip('/')}/releases"
    )
    toml_text = render_artifacts_toml(
        releases_dir=args.releases_dir,
        url_prefix=url_prefix,
        version=version,
        artifact_name=args.artifact_name,
        lazy=not args.eager,
        require_all=args.require_all,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(toml_text, encoding="utf-8")
    print(f"Wrote {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
