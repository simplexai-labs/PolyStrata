"""Atomic publication tests for the Qwen4 MTP runtime conversion.

The fixtures are small synthetic Q8_0 sidecars: no model download or native engine is needed.
"""
from __future__ import annotations

import contextlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from _paths import gguf_lib  # noqa: E402

gguf = gguf_lib()
import mtp_qwen4_rt as MTP  # noqa: E402

Q = gguf.GGMLQuantizationType
V = gguf.GGUFValueType
BLOCK = "blk.40."
ARTIFACTS = ("dense.bin", "dense.txt", "experts.bin", "experts.txt")

# The fixture's indexer: 2 query heads x 32 key dims over a 32-wide residual.  Distinctive values, so the tests check
# the converted bytes and not just the entries' presence.
IDX_Q = (np.arange(64 * 32, dtype=np.float32).reshape(64, 32) - 1024.0) / 512.0
IDX_K = (np.arange(32 * 32, dtype=np.float32).reshape(32, 32) - 512.0) / 256.0
IDX_QN = np.linspace(0.5, 1.5, 32, dtype=np.float32)
IDX_KN = np.linspace(1.5, 0.5, 32, dtype=np.float32)


def q8(path_writer, name: str, shape: tuple[int, ...]) -> None:
    """Add raw Q8_0 data; numpy's last dimension holds 34 bytes per 32-value row."""
    raw_shape = (*shape[:-1], (shape[-1] // 32) * 34)
    path_writer.add_tensor(name, np.zeros(raw_shape, dtype=np.uint8), raw_dtype=Q.Q8_0)


def write_sidecar(path: Path, bad_down: bool = False, indexer: bool = True) -> None:
    w = gguf.GGUFWriter(str(path), arch="qwen4exp")
    w.add_key_value("qwen4exp.block_count", 41, V.UINT32)
    w.add_key_value("qwen4exp.nextn_predict_layers", 1, V.UINT32)
    w.add_key_value("qwen4exp.hyper_connection.count", 2, V.UINT32)

    def f32(name: str, shape: tuple[int, ...]) -> None:
        w.add_tensor(name, np.zeros(shape, dtype=np.float32))

    def f32v(name: str, values: np.ndarray) -> None:
        w.add_tensor(name, np.ascontiguousarray(values, dtype=np.float32))

    f32(BLOCK + "nextn.eh_proj.weight", (32, 64))
    for name in ("nextn.enorm.weight", "nextn.hnorm.weight", "nextn.hc_head_norm.weight",
                 "hc_attn_norm.weight", "hc_ffn_norm.weight", "attn_q_norm.weight", "attn_k_norm.weight",
                 "ffn_gate_inp_shexp.weight"):
        f32(BLOCK + name, (32,))
    f32(BLOCK + "nextn.hc_head_down.weight", (4, 32))
    f32(BLOCK + "nextn.hc_head_up.weight", (32, 4))
    for prefix in ("hc_attn", "hc_ffn"):
        f32(BLOCK + prefix + "_down_inject.weight", (6, 32))
        f32(BLOCK + prefix + "_up.weight", (32, 32))
    for name in ("attn_q.weight", "attn_k.weight", "attn_v.weight", "attn_output.weight",
                 "ffn_gate_shexp.weight", "ffn_up_shexp.weight", "ffn_down_shexp.weight"):
        q8(w, BLOCK + name, (32, 32))
    if indexer:
        f32v(BLOCK + "indexer.q_proj.weight", IDX_Q)
        f32v(BLOCK + "indexer.k_proj.weight", IDX_K)
        f32v(BLOCK + "indexer.q_norm.weight", IDX_QN)
        f32v(BLOCK + "indexer.k_norm.weight", IDX_KN)
    f32(BLOCK + "ffn_gate_inp.weight", (2, 32))
    q8(w, "token_embd.weight", (32, 32))
    q8(w, "output.weight", (32, 32))
    q8(w, BLOCK + "ffn_gate_exps.weight", (2, 32, 32))
    q8(w, BLOCK + "ffn_up_exps.weight", (2, 32, 32))
    if bad_down:
        f32(BLOCK + "ffn_down_exps.weight", (2, 32, 32))
    else:
        q8(w, BLOCK + "ffn_down_exps.weight", (2, 32, 32))
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()


def run(src: Path, out: Path, extra: tuple[str, ...] = ()) -> int:
    with patch.object(sys, "argv", ["mtp_qwen4_rt.py", "--gguf", str(src), "--out", str(out), *extra]):
        with contextlib.redirect_stdout(io.StringIO()):
            return MTP.main()


def dense_entries(out: Path) -> dict[str, tuple[str, int, int, int, int]]:
    entries = {}
    for line in (out / "dense.txt").read_text(encoding="utf-8").splitlines():
        name, kind, rows, cols, off, nbytes = line.split()
        entries[name] = (kind, int(rows), int(cols), int(off), int(nbytes))
    return entries


class AtomicPublicationTests(unittest.TestCase):
    def test_complete_runtime_has_a_size_checked_completion_record(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            src, out = root / "mtp.gguf", root / "rt"
            write_sidecar(src)
            self.assertEqual(run(src, out), 0)
            for name in ARTIFACTS:
                self.assertGreater((out / name).stat().st_size, 0)
            complete = json.loads((out / "complete.json").read_text(encoding="utf-8"))
            self.assertEqual(complete["schema"], 1)
            self.assertEqual(complete["source"], {"name": src.name, "size": src.stat().st_size})
            self.assertEqual(complete["artifacts"], {name: (out / name).stat().st_size for name in ARTIFACTS})
            self.assertIs(complete["indexer"], True)
            self.assertFalse(list(root.glob("rt.tmp-*")))

    def test_late_failure_preserves_artifacts_but_invalidates_completion(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            src, out = root / "bad.gguf", root / "rt"
            write_sidecar(src, bad_down=True)
            out.mkdir()
            before = {}
            for name in ARTIFACTS:
                (out / name).write_bytes(("previous " + name).encode())
                before[name] = (out / name).read_bytes()
            (out / "complete.json").write_text("previous completion", encoding="utf-8")
            with self.assertRaisesRegex(SystemExit, "down experts"):
                run(src, out)
            for name in ARTIFACTS:
                self.assertEqual((out / name).read_bytes(), before[name], name)
            self.assertFalse((out / "complete.json").exists())
            self.assertFalse(list(root.glob("rt.tmp-*")))


class IndexerConversionTests(unittest.TestCase):
    """The drafter's QSA selection needs the sidecar's own indexer projections and norms (blk.40.indexer.*)."""

    EXPECTED = {
        "indexer.q_proj.weight": ("bf16", 64, 32, IDX_Q),
        "indexer.k_proj.weight": ("bf16", 32, 32, IDX_K),
        "indexer.q_norm.weight": ("f32", 1, 32, IDX_QN),
        "indexer.k_norm.weight": ("f32", 1, 32, IDX_KN),
    }

    def check(self, out: Path, plus_one: bool = False) -> None:
        entries = dense_entries(out)
        blob = (out / "dense.bin").read_bytes()
        for name, (kind, rows, cols, values) in self.EXPECTED.items():
            self.assertIn(name, entries, f"{name} was not converted")
            k, r, c, off, nbytes = entries[name]
            self.assertEqual((k, r, c), (kind, rows, cols), name)
            raw = MTP.f32(values + 1.0 if plus_one else values) if kind == "f32" else MTP.bf16(values)
            self.assertEqual(nbytes, len(raw), name)
            self.assertEqual(blob[off:off + nbytes], raw, name)

    def test_indexer_projections_and_norms_reach_the_runtime(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            src, out = root / "mtp.gguf", root / "rt"
            write_sidecar(src)
            self.assertEqual(run(src, out), 0)
            self.check(out)

    def test_plus_one_norms_apply_to_the_indexer_norms(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            src, out = root / "mtp.gguf", root / "rt"
            write_sidecar(src)
            self.assertEqual(run(src, out, ("--plus-one-norms",)), 0)
            self.check(out, plus_one=True)

    def test_a_sidecar_without_an_indexer_still_converts(self):
        # an older sidecar: the runtime keeps its dense attention, so the conversion must not require the tensors
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            src, out = root / "mtp.gguf", root / "rt"
            write_sidecar(src, indexer=False)
            self.assertEqual(run(src, out), 0)
            entries = dense_entries(out)
            for name in self.EXPECTED:
                self.assertNotIn(name, entries)
            complete = json.loads((out / "complete.json").read_text(encoding="utf-8"))
            self.assertIs(complete["indexer"], False)


if __name__ == "__main__":
    unittest.main()
