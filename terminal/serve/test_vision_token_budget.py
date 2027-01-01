"""Unit tests for Vision startup token-budget visibility and defaults."""
from __future__ import annotations

import io
import sys
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest import mock

_TERMINAL = Path(__file__).resolve().parents[1]
if str(_TERMINAL) not in sys.path:
    sys.path.insert(0, str(_TERMINAL))

from serve import server as srv  # noqa: E402


class _FakePipe:
    def __init__(self, lines: list[str]):
        self._lines = list(lines)

    def readline(self) -> str:
        return self._lines.pop(0) if self._lines else ""

    def close(self) -> None:
        pass


class _FakeStdin:
    def write(self, _s: str) -> int:
        return 0

    def flush(self) -> None:
        pass

    def close(self) -> None:
        pass


class _FakeProc:
    def __init__(self, ready_line: str = "READY 3584 own\n"):
        self.stdout = _FakePipe([ready_line])
        self.stdin = _FakeStdin()
        self.returncode = None

    def poll(self):
        return self.returncode

    def terminate(self):
        self.returncode = 0

    def kill(self):
        self.returncode = -9

    def wait(self, timeout=None):
        return 0


class VisionTokenBudgetTests(unittest.TestCase):
    def test_default_limits_and_budget_notices(self):
        cpu_cfg = {"exe": "strata-vision", "mmproj": "mm.gguf", "model": "m.gguf", "gpu": False}
        gpu_cfg = {"exe": "strata-vision", "mmproj": "mm.gguf", "model": "m.gguf", "gpu": True}
        self.assertEqual(srv.Vision.token_limit(cpu_cfg), 300)
        self.assertEqual(srv.Vision.token_limit(gpu_cfg), 1024)

        cpu_msg = srv.Vision.format_budget_notice(cpu_cfg, 300, on_cpu=True)
        self.assertIn("cpu", cpu_msg)
        self.assertIn("default vision.max_tokens=300", cpu_msg)
        self.assertIn("--vision-tokens", cpu_msg)

        gpu_msg = srv.Vision.format_budget_notice(gpu_cfg, 1024, on_cpu=False)
        self.assertIn("gpu", gpu_msg)
        self.assertIn("default vision.max_tokens=1024", gpu_msg)

        explicit_cfg = dict(cpu_cfg, max_tokens=2048)
        explicit_msg = srv.Vision.format_budget_notice(explicit_cfg, 2048, on_cpu=True)
        self.assertIn("vision.max_tokens=2048", explicit_msg)
        self.assertNotIn("default", explicit_msg)

        unlimited_cfg = dict(gpu_cfg, max_tokens=0)
        unlimited_msg = srv.Vision.format_budget_notice(unlimited_cfg, 0, on_cpu=False)
        self.assertIn("no token limit", unlimited_msg)
        self.assertIn("vision.max_tokens=0", unlimited_msg)

    def test_startup_budget_notice_tracks_backend_and_fallback(self):
        cpu_cfg = {"exe": "strata-vision", "mmproj": "mm.gguf", "model": "m.gguf", "gpu": False}
        vis_cpu = srv.Vision(cpu_cfg, log=None, lazy=True)
        self.assertIn("(cpu, default vision.max_tokens=300", vis_cpu.startup_budget_notice())
        self.assertIn("--vision-tokens", vis_cpu.startup_budget_notice())

        gpu_cfg = {"exe": "strata-vision", "mmproj": "mm.gguf", "model": "m.gguf", "gpu": True}
        vis_gpu = srv.Vision(gpu_cfg, log=None, lazy=True)
        self.assertEqual(vis_gpu.max_tokens, 1024)
        self.assertIn("(gpu, default vision.max_tokens=1024", vis_gpu.startup_budget_notice())
        # After a GPU->CPU fallback, startup_budget_notice reports the CPU default (300), not GPU (1024).
        vis_gpu.on_cpu = True
        self.assertIn("(cpu, default vision.max_tokens=300", vis_gpu.startup_budget_notice())
        self.assertNotIn("max_tokens=1024", vis_gpu.startup_budget_notice())

    def test_start_reader_stays_silent_and_fallback_emits_one_line_with_cpu_budget(self):
        cfg = {
            "exe": "/e/strata-vision-hip",
            "cpu_exe": "/e/strata-vision",
            "gpu": True,
            "mmproj": "/m/mm.gguf",
            "model": "/m/t.gguf",
        }
        vis = srv.Vision(cfg, log=None, lazy=True)
        answers = {
            "strata-vision-hip": _FakeProc("ERR unsupported GPU\n"),
            "strata-vision": _FakeProc("READY 2048 own\n"),
        }
        buf = io.StringIO()
        with (
            mock.patch.object(srv, "popen", side_effect=lambda _w, args, **_kw: answers[Path(args[0]).name]),
            redirect_stdout(buf),
        ):
            vis._start()
        out = buf.getvalue()
        self.assertEqual(out.count("\n"), 1)
        self.assertIn("CPU", out)
        self.assertIn("vision.max_tokens=300", out)
        vis.close()


if __name__ == "__main__":
    unittest.main()
