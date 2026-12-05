"""Isolated behavioral tests for the repository's qwen4-run.sh launcher.

Fake hardware/build commands and tiny artifact files keep these tests offline: no GPU, download, compilation,
model conversion, or server is used.
"""
from __future__ import annotations

import json
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import textwrap
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
SHARD1 = "UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf"
SHARD2 = "UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf"
MTP = "MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf"
TRUNK = "trunk40/Qwen4-35B-A3B-UD-IQ4_XS-trunk40.gguf"
ARTIFACTS = ("dense.bin", "dense.txt", "experts.bin", "experts.txt")


def put(path: Path, data: bytes = b"x") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)


def executable(path: Path, text: str) -> None:
    put(path, textwrap.dedent(text).encode())
    path.chmod(0o755)


class LauncherTests(unittest.TestCase):
    def setUp(self):
        self.td = tempfile.TemporaryDirectory()
        self.root = Path(self.td.name) / "clone"
        self.root.mkdir()
        self.script = self.root / "qwen4-run.sh"
        shutil.copy2(REPO / "qwen4-run.sh", self.script)
        self.model = Path(self.td.name) / "models"
        self.pack = Path(self.td.name) / "pack"
        self.fake = Path(self.td.name) / "bin"
        self.fake.mkdir()
        self.cmake_log = Path(self.td.name) / "cmake.log"
        self.pip_log = Path(self.td.name) / "pip.log"
        self.tool_log = Path(self.td.name) / "tools.log"
        self.make_commands()
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            self.port = s.getsockname()[1]

    def tearDown(self):
        self.td.cleanup()

    def make_commands(self):
        executable(self.fake / "nvidia-smi", """\
            #!/usr/bin/env bash
            if [[ "$*" == *"memory.total,memory.free,compute_cap"* ]]; then
              printf '%s, %s, %s\\n' "${FAKE_GPU_TOTAL:-12288}" "${FAKE_GPU_FREE:-12288}" "${FAKE_GPU_CC:-8.6}"
            else
              printf '%s\\n' "${FAKE_GPU_TOTAL:-12288}"
            fi
        """)
        executable(self.fake / "nvcc", """\
            #!/usr/bin/env bash
            printf 'Cuda compilation tools, release 12.8, V12.8.0\\n'
        """)
        executable(self.fake / "cmake", """\
            #!/usr/bin/env bash
            printf '%s\\n' "$*" >> "$CMAKE_LOG"
            if [ "$1" = "--build" ]; then
              mkdir -p "$TEST_ROOT/build-q4lite"
              printf x > "$TEST_ROOT/build-q4lite/strata"
              chmod +x "$TEST_ROOT/build-q4lite/strata"
            fi
        """)
        for name in ("ninja", "gcc-14", "g++-14"):
            executable(self.fake / name, "#!/usr/bin/env bash\nexit 0\n")

    def env(self, **extra):
        env = os.environ.copy()
        env.update({
            "PATH": str(self.fake) + os.pathsep + env["PATH"],
            "HOME": str(Path(self.td.name) / "home"),
            "QWEN4_MODEL_DIR": str(self.model),
            "QWEN4_PACK_DIR": str(self.pack),
            "QWEN4_HOST": "127.0.0.1",
            "QWEN4_PORT": str(self.port),
            "TEST_ROOT": str(self.root),
            "CMAKE_LOG": str(self.cmake_log),
            "PIP_LOG": str(self.pip_log),
            "TOOL_LOG": str(self.tool_log),
            "REAL_PYTHON": sys.executable,
        })
        env.update({k: str(v) for k, v in extra.items()})
        return env

    def run_script(self, *args, **extra):
        return subprocess.run([str(self.script), *args], env=self.env(**extra), text=True,
                              stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=30)

    def make_venv(self):
        executable(self.root / "terminal/.venv/bin/python", """\
            #!/usr/bin/env bash
            if [ "$1" = "-c" ]; then
              case "$2" in
                *"import numpy"*) exit "${REQUIREMENTS_STATUS:-0}" ;;
                *"import huggingface_hub"*) exit 0 ;;
              esac
            fi
            if [ "$1" = "-m" ] && [ "$2" = "pip" ]; then
              printf '%s\\n' "$*" >> "$PIP_LOG"
              exit 0
            fi
            case "$1" in
              *.py) printf '%s\\n' "$*" >> "$TOOL_LOG"; exit 0 ;;
            esac
            exec "$REAL_PYTHON" "$@"
        """)
        put(self.root / "terminal/requirements.txt", b"# test fixture\n")

    def sources(self):
        for rel in (SHARD1, SHARD2, MTP, TRUNK):
            put(self.model / rel)

    def complete_pack(self):
        for rel in ("index.txt", "dense.bin", "conversions.json", "native_experts.txt",
                    "expert-profile.bin", "tokenizer/vocab.json", "tokenizer/chat_template.jinja"):
            put(self.pack / rel)

    def complete_mtp(self):
        rt = self.pack / "mtp-rt"
        sizes = {}
        for name in ARTIFACTS:
            put(rt / name)
            sizes[name] = (rt / name).stat().st_size
        put(rt / "complete.json", json.dumps({
            "schema": 1,
            "source": {"name": Path(MTP).name, "size": (self.model / MTP).stat().st_size},
            "artifacts": sizes,
            "indexer": True,
        }).encode())

    def prepare_all(self):
        self.sources()
        self.complete_pack()
        self.complete_mtp()
        self.make_venv()

    def test_check_does_not_create_output_directories(self):
        result = self.run_script("--check")
        self.assertEqual(result.returncode, 0, result.stdout)
        self.assertIn("nothing was changed", result.stdout)
        for path in (self.model, self.pack, self.root / "terminal/.venv", self.root / "build-q4lite"):
            self.assertFalse(path.exists(), path)

    def test_check_rejects_insufficient_free_vram(self):
        result = self.run_script("--check", FAKE_GPU_FREE=1000)
        self.assertNotEqual(result.returncode, 0, result.stdout)
        self.assertIn("free", result.stdout.lower())
        self.assertFalse(self.model.exists())

    def test_check_rejects_a_busy_port_before_preparation(self):
        with socket.socket() as listener:
            listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            listener.bind(("127.0.0.1", self.port))
            listener.listen()
            result = self.run_script("--check")
        self.assertNotEqual(result.returncode, 0, result.stdout)
        self.assertIn("port", result.stdout.lower())
        self.assertFalse(self.cmake_log.exists())
        self.assertFalse(self.model.exists())

    def test_build_uses_detected_arch_full_requirements_and_merges_settings(self):
        self.prepare_all()
        put(self.root / "terminal/strata-qwen4-35b-ud-iq4_xs.shared-settings.json",
            json.dumps({"max_tokens": 123, "custom": "keep"}).encode())
        result = self.run_script("--build-only", FAKE_GPU_CC="9.0", REQUIREMENTS_STATUS=1)
        self.assertEqual(result.returncode, 0, result.stdout)
        self.assertIn("90-real;90-virtual", self.cmake_log.read_text())
        self.assertIn("-m pip install -q -r", self.pip_log.read_text())
        self.assertIn("terminal/requirements.txt", self.pip_log.read_text())
        shared = json.loads((self.root / "terminal/strata-qwen4-35b-ud-iq4_xs.shared-settings.json").read_text())
        self.assertEqual(shared, {"max_tokens": 123, "custom": "keep"})
        cfg = json.loads((self.root / "terminal/strata-qwen4-35b-ud-iq4_xs.json").read_text())
        self.assertEqual(cfg["aliases"], ["qwen4", "qwen4-35b", "Qwen4-35B-A3B"])
        self.assertFalse(list((self.root / "terminal").glob("*.tmp")))

    def test_pack_without_its_completion_marker_is_rebuilt(self):
        self.prepare_all()
        (self.pack / "native_experts.txt").unlink()
        executable(self.root / "build-q4lite/strata", "#!/usr/bin/env bash\nexit 0\n")
        result = self.run_script("--build-only")
        self.assertNotEqual(result.returncode, 0, result.stdout)
        self.assertIn("iq_pack.py", self.tool_log.read_text())

    def test_mtp_without_a_complete_manifest_is_rebuilt(self):
        self.prepare_all()
        (self.pack / "mtp-rt/complete.json").unlink()
        executable(self.root / "build-q4lite/strata", "#!/usr/bin/env bash\nexit 0\n")
        result = self.run_script("--build-only")
        self.assertNotEqual(result.returncode, 0, result.stdout)
        self.assertIn("mtp_qwen4_rt.py", self.tool_log.read_text())

    def test_mtp_runtime_from_before_the_indexer_is_rebuilt(self):
        # A drafter converted before the indexer existed is byte-consistent with its own record, so the sizes cannot
        # tell it apart. Without the marker the launcher must reconvert: serving it would silently keep the dense
        # attention approximation instead of the drafter's QSA selection.
        self.prepare_all()
        rt = self.pack / "mtp-rt"
        record = json.loads((rt / "complete.json").read_text(encoding="utf-8"))
        del record["indexer"]
        put(rt / "complete.json", json.dumps(record).encode())
        executable(self.root / "build-q4lite/strata", "#!/usr/bin/env bash\nexit 0\n")
        result = self.run_script("--build-only")
        self.assertNotEqual(result.returncode, 0, result.stdout)
        self.assertIn("mtp_qwen4_rt.py", self.tool_log.read_text())

    def test_mtp_runtime_with_the_indexer_marker_is_reused(self):
        self.prepare_all()
        executable(self.root / "build-q4lite/strata", "#!/usr/bin/env bash\nexit 0\n")
        result = self.run_script("--build-only")
        self.assertEqual(result.returncode, 0, result.stdout)
        logged = self.tool_log.read_text() if self.tool_log.exists() else ""
        self.assertNotIn("mtp_qwen4_rt.py", logged)


if __name__ == "__main__":
    unittest.main()
