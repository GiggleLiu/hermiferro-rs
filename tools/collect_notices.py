#!/usr/bin/env python3
"""Collect dependency notices from a locked Cargo cache and reviewed supplements.

This does not fetch files or decide license compatibility. Supplement receipts
must identify the exact package revision. The output is new and never overwritten.
"""

import argparse
import hashlib
import json
import re
import subprocess
import tomllib
from pathlib import Path


def digest(data):
    return hashlib.sha256(data).hexdigest()


def license_file(path):
    return path.name.lower().startswith(
        ("license", "licence", "copying", "copyright", "notice", "unlicense")
    )


def git_notices(cache, source):
    """Read notices from committed objects, walking from crate to repository root."""
    repository, sep, revision = source.removeprefix("git+").rpartition("#")
    if not sep or not repository or not re.fullmatch(r"[a-f0-9]{40}", revision):
        raise ValueError(f"Git dependency lacks a locked commit: {source}")

    def git(directory, *args):
        return subprocess.check_output(["git", "-C", str(directory), *args])

    checkout = Path(
        git(cache, "rev-parse", "--show-toplevel").decode().strip()
    ).resolve()
    if git(checkout, "rev-parse", "HEAD").decode().strip() != revision:
        raise ValueError(f"Git checkout revision differs from Cargo.lock: {source}")
    crate = cache.resolve().relative_to(checkout)
    if crate != Path(".") and not git(
        checkout, "ls-tree", revision, "--", (crate / "Cargo.toml").as_posix()
    ):
        raise ValueError(f"Git dependency manifest missing at {revision}: {crate}")

    entries = {}
    for directory in [crate, *crate.parents]:
        tree = (
            revision if directory == Path(".") else f"{revision}:{directory.as_posix()}"
        )
        for record in git(checkout, "ls-tree", "-z", tree).split(b"\0"):
            if not record:
                continue
            descriptor, name = record.split(b"\t", 1)
            mode, kind, blob = descriptor.split()
            filename = Path(name.decode())
            if (
                kind != b"blob"
                or mode not in (b"100644", b"100755")
                or not license_file(filename)
            ):
                continue
            path = (directory / filename).as_posix()
            label = filename.name
            if label in entries:
                label = f"inherited/{path}"
            entries[label] = {
                "data": git(checkout, "cat-file", "blob", blob.decode()),
                "source": f"{source}:{path}",
            }
    return entries, {
        "git_source": source,
        "git_revision": revision,
        "git_crate_path": crate.as_posix(),
    }


def cached_archive(cache, identity):
    """Locate the original registry archive next to Cargo's source cache."""
    registry = cache.parent
    if registry.parent.name != "src":
        raise ValueError(f"Not a Cargo registry cache path: {cache}")
    return registry.parent.parent / "cache" / registry.name / f"{identity}.crate"


def collect(root, metadata, supplements, output):
    if output.exists():
        raise FileExistsError(output)
    lock = tomllib.loads((root / "Cargo.lock").read_text())
    locked = {(p["name"], p["version"], p.get("source")): p for p in lock["package"]}
    files = {}
    packages = []
    identities = set()
    source_archives = {}
    for package in sorted(
        metadata["packages"], key=lambda p: (p["name"], p["version"])
    ):
        if package["name"] == "hermiferro":
            continue
        name, version = package["name"], package["version"]
        identity = f"{name}-{version}"
        if identity in identities:
            raise ValueError(f"Conflicting package notice paths for {identity}")
        identities.add(identity)
        cache = Path(package["manifest_path"]).parent
        source = package.get("source")
        lock_package = locked.get((name, version, source))
        if lock_package is None:
            raise ValueError(f"Dependency absent from Cargo.lock: {identity} ({source})")
        checksum = lock_package.get("checksum")
        local_source = source is None
        registry_source = source is not None and source.startswith("registry+")
        git_source = source is not None and source.startswith("git+")
        if not (local_source or registry_source or git_source):
            raise ValueError(f"Unsupported dependency source: {identity} ({source})")
        if local_source:
            raise ValueError(f"Unreviewed local dependency: {identity}")
        if (registry_source and not checksum) or not package["license"]:
            raise ValueError(f"Missing locked registry checksum or license for {identity}")
        source_receipt = {}
        if git_source:
            entries, source_receipt = git_notices(cache, source)
        else:
            entries = {}
            for path in sorted(cache.iterdir()):
                if path.is_file() and not path.is_symlink() and license_file(path):
                    entries[path.name] = {
                        "data": path.read_bytes(),
                        "source": f"https://static.crates.io/crates/{name}/{identity}.crate#{identity}/{path.name}",
                    }
        if registry_source:
            source_receipt["registry_checksum"] = checksum
        supplement = supplements / identity
        if supplement.exists() and registry_source:
            receipt = json.loads((supplement / "receipt.json").read_text())
            vcs = json.loads((cache / ".cargo_vcs_info.json").read_text())
            if receipt["package"] != name or receipt["version"] != version:
                raise ValueError(f"Supplement identity mismatch for {identity}")
            if receipt["commit"] != vcs["git"]["sha1"]:
                raise ValueError(f"Supplement revision mismatch for {identity}")
            for entry in receipt["files"]:
                filename = entry["file"]
                if Path(filename).name != filename or not license_file(Path(filename)):
                    raise ValueError("Supplement must name one notice file")
                data = (supplement / filename).read_bytes()
                if digest(data) != entry["sha256"]:
                    raise ValueError(
                        f"Supplement hash mismatch for {identity}/{filename}"
                    )
                if filename in entries and entries[filename]["data"] != data:
                    raise ValueError(
                        f"Supplement replaces a different notice: {identity}/{filename}"
                    )
                entries[filename] = {"data": data, "source": entry["url"]}
        if not entries:
            raise ValueError(f"No notice text found for {identity}")
        notices = []
        for filename, entry in sorted(entries.items()):
            relative = f"{identity}/{filename}"
            files[relative] = entry["data"]
            notices.append(
                {
                    "file": relative,
                    "sha256": digest(entry["data"]),
                    "source": entry["source"],
                }
            )
        packages.append(
            {
                "name": name,
                "version": version,
                "declared_license": package["license"],
                "notices": notices,
                **source_receipt,
            }
        )
        if registry_source and name in ("faer", "t4a-faer", "colmat"):
            archive = supplement / f"{identity}.crate"
            if not archive.is_file():
                archive = cached_archive(cache, identity)
            data = archive.read_bytes()
            if digest(data) != checksum:
                raise ValueError(f"Source archive differs from Cargo.lock: {identity}")
            relative = f"{identity}/{identity}.crate"
            files[relative] = data
            source_archives[name.replace("-", "_") + "_source"] = {
                "file": relative,
                "sha256": checksum,
                "modified": False,
            }

    sysroot = Path(
        subprocess.check_output(["rustc", "--print", "sysroot"], text=True).strip()
    )
    rust_docs = sysroot / "share/doc/rust"
    runtime_notices = [rust_docs / "COPYRIGHT-library.html"]
    runtime_notices += sorted(
        p for p in (rust_docs / "licenses").iterdir() if p.is_file()
    )
    if not runtime_notices[0].is_file():
        raise ValueError("Rust standard-library copyright notices unavailable")
    for path in runtime_notices:
        files[f"rust-standard-library/{path.name}"] = path.read_bytes()
    manifest = {
        "scope": (
            "Dependencies present in the supplied Cargo metadata, including any "
            "build and target-specific packages it resolved. Inclusion does not "
            "assert that a package is linked in the CLI."
        ),
        "packages": packages,
        **source_archives,
        "rustc": subprocess.check_output(["rustc", "-vV"], text=True).strip(),
        "files": {
            name: {"sha256": digest(data), "bytes": len(data)}
            for name, data in sorted(files.items())
        },
    }
    output.mkdir(parents=True, exist_ok=False)
    for relative, data in files.items():
        path = output / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metadata", type=Path, required=True)
    parser.add_argument("--supplements", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    manifest = collect(
        root, json.loads(args.metadata.read_text()), args.supplements, args.output
    )
    print(
        json.dumps(
            {
                "packages": len(manifest["packages"]),
                "notice_and_source_files": len(manifest["files"]),
            }
        )
    )


if __name__ == "__main__":
    main()
