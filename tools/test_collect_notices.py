import subprocess
import tempfile
import unittest
from pathlib import Path

from collect_notices import git_notices


class GitNoticesTests(unittest.TestCase):
    def test_inherits_from_locked_commit(self):
        with tempfile.TemporaryDirectory() as temp:
            checkout = Path(temp)
            crate = checkout / "crates" / "example"
            crate.mkdir(parents=True)
            (crate / "Cargo.toml").write_text('[package]\nname = "example"\n')
            root_notice = checkout / "LICENSE-MIT"
            root_notice.write_text("original upstream notice\n")
            (crate / "NOTICE").write_text("crate notice\n")

            def git(*args):
                return subprocess.check_output(
                    ["git", "-C", str(checkout), *args], stderr=subprocess.PIPE
                )

            git("init", "-q")
            git("add", ".")
            git("-c", "user.name=Notice Test", "-c", "user.email=test@example.invalid",
                "-c", "commit.gpgsign=false", "commit", "-qm", "test fixture")
            revision = git("rev-parse", "HEAD").decode().strip()
            root_notice.write_text("local modification\n")
            (crate / "LICENSE-APACHE").write_text("untracked local notice\n")

            source = f"git+https://example.invalid/repo?rev={revision}#{revision}"
            notices, receipt = git_notices(crate, source)

            self.assertEqual(set(notices), {"LICENSE-MIT", "NOTICE"})
            self.assertEqual(notices["LICENSE-MIT"]["data"], b"original upstream notice\n")
            self.assertEqual(notices["NOTICE"]["source"], f"{source}:crates/example/NOTICE")
            self.assertEqual(receipt["git_revision"], revision)
            self.assertEqual(receipt["git_crate_path"], "crates/example")
            self.assertNotIn("registry_checksum", receipt)
            with self.assertRaisesRegex(ValueError, "revision differs"):
                git_notices(crate, source.replace(revision, "0" * 40))


if __name__ == "__main__":
    unittest.main()
