"""Exact-equivalence and speed tests for bounded monitor JSON serialization."""
from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from serve.server_parts.monitor_json import MONITOR_CHARS, dump_bounded


class MonitorJsonTests(unittest.TestCase):
    def test_exact_prefix_parity_across_limits_and_shapes(self):
        cases = [
            {},
            [],
            {"a": ""},
            ["", "a"],
            ["ab", "c"],
            {"a": "x", "b": "y"},
            {"a": "1234", "b": "quote\"slash\\nl\nuni🚀中文"},
            {"messages": [{"role": "user", "content": "x" * 1000}, {"role": "assistant", "content": "y" * 2000}]},
            {"k" * 50: "v" * 50, "k" * 50 + "2": "w" * 50},
            {"nums": [0, 1, 2, 3, -4, 5.5, True, False, None], "nested": (1, {"z": [2, 3]})},
            {1: "int-key", 2: "other"},
        ]
        for obj in cases:
            for indent in (None, 2):
                full = json.dumps(obj, ensure_ascii=False, indent=indent)
                for limit in (0, 1, 2, 3, 4, 5, 6, 7, 10, 25, 64, 512, len(full) - 1, len(full), len(full) + 1):
                    if limit < 0:
                        continue
                    got, trunc = dump_bounded(obj, limit, indent=indent)
                    exp = full[:limit]
                    exp_trunc = len(full) > limit
                    self.assertEqual((got, trunc), (exp, exp_trunc),
                                     f"mismatch indent={indent} limit={limit} obj={obj!r}")

    def test_large_payload_prefix_matches_full_dump(self):
        payload = {
            "model": "qwen4",
            "messages": [
                {"role": "system", "content": "System prompt " * 200},
                {"role": "user", "content": [{"type": "text", "text": "Analyze this image."},
                                             {"type": "image_url", "image_url": {"url": "data:image/png;base64," + "A" * 2_000_000}}]},
            ],
        }
        full = json.dumps(payload, ensure_ascii=False, indent=2)
        got, trunc = dump_bounded(payload, MONITOR_CHARS, indent=2)
        self.assertTrue(trunc)
        self.assertEqual(got, full[:MONITOR_CHARS])

    def test_circular_reference_raises_value_error(self):
        a = {}
        a["self"] = a
        with self.assertRaises(ValueError):
            dump_bounded(a, 100)
        b = []
        b.append(b)
        with self.assertRaises(ValueError):
            dump_bounded(b, 100)

    def test_does_not_mutate_input(self):
        orig = {"a": "x" * 500, "b": ["y" * 500, {"c": "z" * 500}]}
        snap = json.dumps(orig, ensure_ascii=False)
        got, trunc = dump_bounded(orig, 32, indent=2)
        self.assertTrue(trunc)
        self.assertEqual(len(got), 32)
        self.assertEqual(json.dumps(orig, ensure_ascii=False), snap)

    def test_subclasses_and_deep_nesting_are_bounded(self):
        from collections import OrderedDict

        class MyStr(str):
            pass

        class MyList(list):
            pass

        od = OrderedDict([(MyStr("k"), MyList([MyStr("A" * 2_000_000)]))])
        got, trunc = dump_bounded(od, 64, indent=2)
        full = json.dumps(od, ensure_ascii=False, indent=2)
        self.assertTrue(trunc)
        self.assertEqual(got, full[:64])

        # Deeply nested JSON (950 levels, accepted by C json.loads) must not hit RecursionError in _clip_for_dump.
        deep = json.loads("[" * 950 + "1" + "]" * 950)
        got_d, trunc_d = dump_bounded(deep, 128, indent=2)
        self.assertTrue(trunc_d)
        self.assertEqual(len(got_d), 128)
        self.assertTrue(got_d.startswith("[\n  [\n"))


if __name__ == "__main__":
    unittest.main()
