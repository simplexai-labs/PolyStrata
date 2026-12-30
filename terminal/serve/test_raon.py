"""Raon-1 behind the server: its pre-tokenizer (with the NFC normalization before it), the Qwen-style XML tool calls
it writes, and its backend entry.

    python -m unittest serve.test_raon
"""
import sys
import unicodedata
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT))

import strata_tokenizer as ST  # noqa: E402
from serve.frontend import OutputParser  # noqa: E402
from serve.models import BACKENDS  # noqa: E402


class PreTokenizer(unittest.TestCase):
    def pieces(self, text):
        return ST.Tokenizer(["a"], [], pre="raon")._pieces(text)

    def test_a_known_type(self):
        self.assertEqual(ST.pre_tokenizer_kind("raon"), "poly")
        self.assertTrue(ST.Tokenizer(["a"], [], pre="raon").nfc)
        self.assertFalse(ST.Tokenizer(["a"], [], pre="qwen35").nfc)

    def test_letters_join_across_single_spaces(self):
        # KRAFTON's LLAMA_VOCAB_PRE_TYPE_RAON: Hangul is not in its CJK ranges, so a Korean phrase is one piece
        self.assertEqual(self.pieces("대한민국의 수도는 서울"), ["대한민국의 수도는 서울"])
        self.assertEqual(self.pieces("a, b\n\nc"), ["a", ",", " b", "\n\n", "c"])

    def test_cjk_and_kana_runs_stand_alone(self):
        self.assertEqual(self.pieces("東京タワー です"), ["東京タワー", " です"])

    def test_digits_three_at_a_time_from_the_right(self):
        self.assertEqual(self.pieces("pay 1234567 now"), ["pay", " ", "1", "234", "567", " now"])

    def test_text_is_nfc_normalized_before_the_split(self):
        # 'e' + combining acute is the same token as the precomposed 'é' (llama.cpp: tokenizer.ggml.normalizer.nfc)
        tk = ST.Tokenizer(["a"], [], pre="raon")
        seen = []
        tk._pieces = lambda text: seen.append(text) or []
        tk._fast_bpe = None
        tk._encode_plain("cafe\u0301")
        self.assertEqual(seen, [unicodedata.normalize("NFC", "cafe\u0301")])


class ToolCalls(unittest.TestCase):
    SCHEMA = [{"name": "get_weather", "parameters": {"properties": {"city": {"type": "string"}}}}]
    # what Raon's chat template asks for: Qwen 3.5's XML call
    TEXT = ("the user wants the weather</think>\n\n<tool_call>\n<function=get_weather>\n<parameter=city>\n부산\n"
            "</parameter>\n</function>\n</tool_call>")

    def test_the_xml_call_is_parsed_however_it_arrives(self):
        for step in (1, 7, 10_000):
            with self.subTest(step=step):
                p = OutputParser(thinking=True, tools=self.SCHEMA, call_format="function", opened=True)
                evs = [e for i in range(0, len(self.TEXT), step) for e in p.feed(self.TEXT[i:i + step])] + p.finish()
                calls = [e.call for e in evs if e.kind == "tool_call"]
                self.assertEqual([(c.name, c.arguments) for c in calls], [("get_weather", {"city": "부산"})])
                self.assertEqual("".join(e.text for e in evs if e.kind == "reasoning"), "the user wants the weather")


class Backend(unittest.TestCase):
    def test_raon1_runs_on_strata_poly(self):
        self.assertEqual(BACKENDS["raon1"], "raon1")


if __name__ == "__main__":
    unittest.main()
