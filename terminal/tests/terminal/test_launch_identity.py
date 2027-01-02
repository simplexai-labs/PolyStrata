"""An owned server attests the bytes and arguments it actually received; the launch identity names the engine binary."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from serve.launch_identity import attestation, engine_identity
from strata_control import readiness


class LaunchIdentityTests(unittest.TestCase):
    def test_attestation_changes_with_source_args_and_key(self):
        key = bytes(range(32))
        cfg = b'{"api_key":"a private setting","model_name":"fake"}'
        args = ["--config", "/tmp/run.json", "--parallel", "4"]
        value = attestation(key, cfg, args)
        self.assertEqual(len(value), 64)
        self.assertEqual(value, attestation(key, cfg, args))
        self.assertNotEqual(value, attestation(key, cfg + b" ", args))
        self.assertNotEqual(value, attestation(key, cfg, [*args, "--batch-telemetry"]))
        self.assertNotEqual(value, attestation(bytes(reversed(key)), cfg, args))
        self.assertNotIn("private", value)

    def test_wrong_or_absent_server_attestation_rejects_readiness_before_generation(self):
        ready = {"bound_host": "127.0.0.1", "bound_port": 1234,
                 "model_id": "fake", "model_state": "ready"}
        cfg = json.dumps({"model_name": "fake"}).encode()
        for reported in (None, "0" * 64):
            with self.subTest(reported=reported), mock.patch.object(readiness, "_request") as request:
                request.return_value = {"instance": {"id": "one", "launch_attestation": reported},
                                        "model": {"id": "fake", "loaded": True}}
                with self.assertRaisesRegex(readiness.ReadinessError,
                                            "probe_launch_attestation_mismatch"):
                    readiness.verify(ready, cfg, expected_host="127.0.0.1",
                                     expected_instance="one", expected_attestation="f" * 64,
                                     timeout=1)
                self.assertEqual(request.call_count, 1)

    def test_attested_lazy_model_reports_unloaded_without_generation(self):
        ready = {"bound_host": "127.0.0.1", "bound_port": 1234,
                 "model_id": "fake", "model_state": "unloaded"}
        with mock.patch.object(readiness, "_request", return_value={
                "instance": {"id": "one", "launch_attestation": "f" * 64},
                "model": {"id": "fake", "loaded": False}}) as request:
            result = readiness.verify(ready, b'{"model_name":"fake"}',
                                      expected_host="127.0.0.1", expected_instance="one",
                                      expected_attestation="f" * 64, timeout=1)
        self.assertTrue(result["launch_attested"])
        self.assertFalse(result["generation_ready"])
        self.assertEqual(request.call_count, 1)


class EngineIdentityTests(unittest.TestCase):
    """The server names the executable it launched and the source revision its BUILD.json records."""

    def stamp(self, meta):
        folder = tempfile.mkdtemp()
        (Path(folder) / "BUILD.json").write_text(json.dumps(meta))
        return str(Path(folder) / "strata-poly")

    def test_a_stamp_with_commit_and_dirty_names_them(self):
        exe = self.stamp({"source": "local", "version": "0.1.66", "src": "fbcb50776eba",
                          "commit": "80d6218c6abc", "dirty": True})
        line = engine_identity(exe)
        self.assertIn("engine 0.1.66", line)
        self.assertIn("src fbcb50776eba", line)
        self.assertIn("commit 80d6218c6abc + uncommitted changes", line)

    def test_a_clean_commit_is_named_without_the_dirty_word(self):
        exe = self.stamp({"source": "local", "version": "0.1.66", "commit": "80d6218c6abc", "dirty": False})
        line = engine_identity(exe)
        self.assertIn("commit 80d6218c6abc", line)
        self.assertNotIn("uncommitted", line)

    def test_an_old_stamp_still_names_version_and_src(self):
        exe = self.stamp({"source": "release", "version": "0.1.66", "src": "da0e075dee23"})
        line = engine_identity(exe)
        self.assertIn("engine 0.1.66", line)
        self.assertIn("source release", line)
        self.assertNotIn("commit", line)

    def test_a_missing_or_empty_stamp_stays_silent(self):
        folder = tempfile.mkdtemp()
        self.assertIsNone(engine_identity(str(Path(folder) / "strata")))
        self.assertIsNone(engine_identity(str(Path(folder) / "strata-poly")))   # a mock engine with no folder beside it

    def test_valid_json_that_is_not_an_object_stays_silent(self):
        folder = tempfile.mkdtemp()
        (Path(folder) / "BUILD.json").write_text("[1, 2]")
        self.assertIsNone(engine_identity(str(Path(folder) / "strata-poly")))


if __name__ == "__main__":
    unittest.main()
