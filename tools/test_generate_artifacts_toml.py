import io
import subprocess
import tarfile
import tempfile
import tomllib
import unittest
from pathlib import Path

from generate_artifacts_toml import archive_tree_hash, render_artifacts_toml, sha256_file


class GenerateArtifactsTomlTests(unittest.TestCase):
    def test_tree_hash_matches_git_write_tree(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            pkg = root / "hermiferro-v0.1.0-aarch64-apple-darwin"
            pkg.mkdir()
            (pkg / "libhermiferro.dylib").write_bytes(b"\xcf\xfa\xed\xfepayload")
            (pkg / "libhermiferro.dylib").chmod(0o755)
            (pkg / "LICENSE").write_text("Apache-2.0\n", encoding="utf-8")

            archive = root / "hermiferro-v0.1.0-aarch64-apple-darwin.tar.gz"
            with tarfile.open(archive, "w:gz") as tf:
                for p in sorted(pkg.iterdir()):
                    tf.add(p, arcname=f"{pkg.name}/{p.name}")

            git_dir = root / "gitcheck"
            git_dir.mkdir()
            with tarfile.open(archive, "r:gz") as tf:
                tf.extractall(git_dir, filter="data")
            subprocess.check_call(["git", "-C", str(git_dir), "init", "-q"])
            subprocess.check_call(["git", "-C", str(git_dir), "add", "."])
            expected = subprocess.check_output(
                ["git", "-C", str(git_dir), "write-tree"], text=True
            ).strip()

            self.assertEqual(archive_tree_hash(archive), expected)

    def test_render_all_four_platforms_lazy_tar_gz(self):
        with tempfile.TemporaryDirectory() as tmp:
            rel = Path(tmp)
            for target, libname in [
                ("aarch64-apple-darwin", "libhermiferro.dylib"),
                ("x86_64-apple-darwin", "libhermiferro.dylib"),
                ("x86_64-unknown-linux-gnu", "libhermiferro.so"),
                ("x86_64-pc-windows-msvc", "hermiferro.dll"),
            ]:
                archive = rel / f"hermiferro-v0.1.0-{target}.tar.gz"
                with tarfile.open(archive, "w:gz") as tf:
                    data = f"binary-{target}".encode("utf-8")
                    info = tarfile.TarInfo(f"hermiferro-v0.1.0-{target}/{libname}")
                    info.size = len(data)
                    info.mode = 0o755
                    tf.addfile(info, io.BytesIO(data))

            rendered = render_artifacts_toml(
                releases_dir=rel,
                url_prefix="https://github.com/GiggleLiu/hermiferro-rs/releases/download/v0.1.0",
                version="0.1.0",
                lazy=True,
                require_all=True,
            )
            parsed = tomllib.loads(rendered)
            entries = parsed["hermiferro"]
            self.assertEqual(len(entries), 4)
            oses = {e["os"] for e in entries}
            self.assertEqual(oses, {"macos", "linux", "windows"})
            for entry in entries:
                self.assertTrue(entry["lazy"])
                self.assertEqual(len(entry["git-tree-sha1"]), 40)
                dl = entry["download"][0]
                self.assertTrue(dl["url"].endswith(".tar.gz"))
                archive_name = dl["url"].rsplit("/", 1)[-1]
                self.assertEqual(dl["sha256"], sha256_file(rel / archive_name))


if __name__ == "__main__":
    unittest.main()
