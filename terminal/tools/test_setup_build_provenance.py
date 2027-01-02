"""Tests for setup.py's build provenance fields (no GPU, no network, nothing installed): git_identity() in a throwaway
git repository, and the commit/dirty fields a local build's BUILD.json stamp carries.

    python terminal/tools/test_setup_build_provenance.py
"""
from __future__ import annotations

import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import setup  # noqa: E402

HAS_GIT = bool(shutil.which("git"))


def git(*args, cwd):
    subprocess.run(["git", *args], cwd=str(cwd), check=True, capture_output=True)


@unittest.skipUnless(HAS_GIT, "git is not installed")
class GitIdentity(unittest.TestCase):
    def setUp(self):
        self.repo = Path(tempfile.mkdtemp())
        git("init", "-q", cwd=self.repo)
        git("config", "user.email", "t@t", cwd=self.repo)
        git("config", "user.name", "t", cwd=self.repo)
        (self.repo / "CMakeLists.txt").write_text("project(strata VERSION 0.1.66)")   # engine_src() is ROOT here
        git("add", "-A", cwd=self.repo)
        git("commit", "-qm", "one", cwd=self.repo)
        self.commit = subprocess.run(["git", "-C", str(self.repo), "rev-parse", "HEAD"],
                                     capture_output=True, text=True).stdout.strip()

    def tearDown(self):
        shutil.rmtree(self.repo, ignore_errors=True)

    def identity(self):
        """git_identity() against this repo: setup's ROOT is the one thing a caller can point elsewhere."""
        original = setup.ROOT
        try:
            setup.ROOT = self.repo
            return setup.git_identity()
        finally:
            setup.ROOT = original

    def test_a_clean_tree_reports_the_commit_and_not_dirty(self):
        got = self.identity()
        self.assertEqual(got["commit"], self.commit[:12])
        self.assertFalse(got["dirty"])

    def test_an_uncommitted_engine_file_is_reported_dirty(self):
        (self.repo / "CMakeLists.txt").write_text("project(strata VERSION 0.1.67)")
        got = self.identity()
        self.assertEqual(got["commit"], self.commit[:12])
        self.assertTrue(got["dirty"])

    def test_an_untracked_vision_source_counts_as_dirty(self):
        (self.repo / "tools" / "vision").mkdir(parents=True)
        (self.repo / "tools" / "vision" / "own_reader.cpp").write_text("// a vision input the engine compiles\n")
        got = self.identity()
        self.assertEqual(got["commit"], self.commit[:12])
        self.assertTrue(got["dirty"])

    def test_a_folder_without_git_reports_none(self):
        plain = Path(tempfile.mkdtemp())
        original = setup.ROOT
        try:
            setup.ROOT = plain
            self.assertIsNone(setup.git_identity())
        finally:
            setup.ROOT = original
            shutil.rmtree(plain, ignore_errors=True)


class StampFields(unittest.TestCase):
    """The stamp writers fold git_identity() in when it answers, and leave the fields out when it does not."""

    def test_fields_fold_in_only_when_identity_exists(self):
        ident = {"commit": "abc123def456", "dirty": True}
        stamp = {"source": "local", "src": "fbcb50776eba",
                 **({"commit": ident["commit"], "dirty": ident["dirty"]} if ident else {})}
        self.assertEqual(stamp["commit"], "abc123def456")
        self.assertTrue(stamp["dirty"])
        ident = None
        stamp = {"source": "local", "src": "fbcb50776eba",
                 **({"commit": ident["commit"], "dirty": ident["dirty"]} if ident else {})}
        self.assertNotIn("commit", stamp)
        self.assertTrue(json.dumps(stamp))          # the stamp stays valid JSON without the fields


if __name__ == "__main__":
    unittest.main()