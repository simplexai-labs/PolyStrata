"""Unit tests for tools/packaging/sync_g0_attestations.py."""
from __future__ import annotations

import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path

_PKG_DIR = Path(__file__).resolve().parent
if str(_PKG_DIR) not in sys.path:
    sys.path.insert(0, str(_PKG_DIR))

import sync_g0_attestations as mod  # noqa: E402


def _make_attestation(archive_name: str, platform: str, block_name: str, payload: bytes) -> dict:
    return {
        "schema": mod.G0_ATTESTATION_SCHEMA,
        "tag": "v0.2.20-poly.20",
        "commit": "0" * 40,
        "generated_at": "2026-12-30T14:04:52Z",
        "asset": {
            "name": archive_name,
            "sha256": hashlib.sha256(payload).hexdigest(),
            "size_bytes": len(payload),
            "platform": platform,
            "backend": "metal" if platform == "darwin-arm64" else "cuda",
        },
        "build_json": {"source": "release"},
        block_name: {"ok": True},
    }


class SyncG0AttestationsTests(unittest.TestCase):
    def test_sync_updates_drifted_macos_attestation_and_passes_verify(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            arc_name = "strata-poly-macos-arm64-48f533fef5ea3daa.tar.gz"
            old_bytes = b"pre-repack-macos-archive-bytes" * 40
            new_bytes = b"post-repack-signed-macos-archive" * 35
            arc = root / arc_name
            arc.write_bytes(new_bytes)
            att = root / f"{arc_name}.g0-attestation.json"
            att.write_text(
                json.dumps(_make_attestation(arc_name, "darwin-arm64", "macos_metal", old_bytes)),
                encoding="utf-8",
            )

            # Before sync, fail-closed verify rejects the drifted sidecar.
            verified, errs = mod.verify_directory(root, min_count=1)
            self.assertEqual(verified, 0)
            self.assertTrue(any("asset.sha256 mismatch" in e for e in errs))
            self.assertTrue(any("asset.size_bytes mismatch" in e for e in errs))

            # Sync fixes sha256 + size_bytes + generated_at in place.
            rc = mod.main(["sync", "--archive", str(arc), "--attestation", str(att)])
            self.assertEqual(rc, 0)
            updated = json.loads(att.read_text(encoding="utf-8"))
            self.assertEqual(updated["asset"]["sha256"], hashlib.sha256(new_bytes).hexdigest())
            self.assertEqual(updated["asset"]["size_bytes"], len(new_bytes))
            self.assertNotEqual(updated["generated_at"], "2026-12-30T14:04:52Z")

            # After sync, verify-dir passes.
            self.assertEqual(mod.main(["verify-dir", str(root), "--min-count", "1"]), 0)

    def test_sync_rejects_mismatched_archive_name(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            arc = root / "strata-poly-macos-arm64-aaaa.tar.gz"
            arc.write_bytes(b"payload")
            att = root / "strata-poly-macos-arm64-bbbb.tar.gz.g0-attestation.json"
            att.write_text(
                json.dumps(_make_attestation("strata-poly-macos-arm64-bbbb.tar.gz", "darwin-arm64", "macos_metal", b"payload")),
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "asset.name"):
                mod.sync_attestation(arc, att)

    def test_verify_dir_checks_all_platforms_and_enforces_min_count(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            specs = [
                ("strata-poly-linux-x64-cuda13-1111.tar.gz", "linux-x64", "linux_elf", b"linux-bin"),
                ("strata-poly-macos-arm64-2222.tar.gz", "darwin-arm64", "macos_metal", b"macos-bin"),
                ("strata-poly-windows-x64-3333.zip", "win32-x64", "windows_pe", b"win-bin"),
            ]
            for name, plat, blk, data in specs:
                (root / name).write_bytes(data)
                (root / f"{name}.g0-attestation.json").write_text(
                    json.dumps(_make_attestation(name, plat, blk, data)),
                    encoding="utf-8",
                )
            self.assertEqual(mod.main(["verify-dir", str(root), "--min-count", "3"]), 0)
            self.assertEqual(mod.main(["verify-dir", str(root), "--min-count", "4"]), 1)

            # Corrupt one archive after writing attestation -> verify-dir fails closed.
            (root / "strata-poly-windows-x64-3333.zip").write_bytes(b"tampered")
            self.assertEqual(mod.main(["verify-dir", str(root), "--min-count", "3"]), 1)


if __name__ == "__main__":
    unittest.main()
