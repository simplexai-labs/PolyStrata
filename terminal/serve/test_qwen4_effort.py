"""serve/test_qwen4_effort.py - Qwen4-35B-A3B's chat template behind the server (mock engine, no GPU).

The model's template names its own thinking levels (xhigh, high, low, off) at the top of every prompt, stops on any other
word ("medium" included, the level most OpenAI clients send), and writes the thinking with no blank lines around it:
<think>...</think>answer, and <think></think> for a reply that does not think.  This pins that the server knows the
template when it sees it, that every way a client sets the level gives a prompt the template accepts, and that the texts
the server writes into a reply (the closed thinking, the empty thinking block) are the template's own spelling.

fixtures/qwen4_chat_template.jinja is the published template, byte for byte: tokenizer.chat_template in the header of
UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf, unsloth/Qwen4-35B-A3B-GGUF at revision 85a51187d937 (Apache 2.0;
11,373 characters, SHA-256 50383841da44f207c2963a785171af043576cd160e905140878537cf72dd4e78).

    python -m unittest serve.test_qwen4_effort -v
"""
from __future__ import annotations

import gzip
import json
import sys
import tempfile
import unittest
import urllib.error
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import serve.frontend as frontend  # noqa: E402
from serve.frontend import ChatTemplate  # noqa: E402
from serve.server import REASONING_CLOSE, REASONING_WRAP_UP, ByteTokenizer, MockEngine, Service, closed_with, serve  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
FIXTURES = Path(__file__).resolve().parent / "fixtures"
MSG = [{"role": "user", "content": "hello"}]
THINKS, NO_THINK = "<|im_start|>assistant\n<think>", "<|im_start|>assistant\n<think></think>"


def qwen4_template() -> ChatTemplate:
    return ChatTemplate(FIXTURES / "qwen4_chat_template.jinja")


def level_of(prompt: str) -> str:
    """The level the template wrote at the top of the prompt, checked against how the prompt ends."""
    head = prompt.split("<|im_end|>", 1)[0]
    level = head.rsplit("Reasoning effort is set to ", 1)[1].split(".", 1)[0]
    if prompt.endswith(NO_THINK) != (level == "off") or not prompt.endswith((THINKS, NO_THINK)):
        return f"{level}, but the prompt ends {prompt[-40:]!r}"
    return level


class Detection(unittest.TestCase):
    def test_the_published_template_is_known(self):
        self.assertTrue(qwen4_template().qwen4)

    def test_other_templates_are_not_taken_for_it(self):
        self.assertFalse(ChatTemplate(ROOT / "serve/chat_template.jinja").qwen4)       # Qwen3.8-Flash-Next's
        with gzip.open(FIXTURES / "family_templates.json.gz", "rt", encoding="utf-8") as f:
            families = {name: entry["chat_template"] for name, entry in json.load(f).items()}   # every strata-poly family's
        self.assertIn("qwen36", families)
        others = {"refuses everything": "{{ raise_exception('no') }}",
                  "opens the thinking with a line break": "{% for m in messages %}{{ m.content }}{% endfor %}<|im_start|>assistant\n<think>\n",
                  "no thinking at all": "{% for m in messages %}{{ m.content }}{% endfor %}"}
        with tempfile.TemporaryDirectory() as d:
            for name, source in {**families, **others}.items():
                with self.subTest(name):
                    path = Path(d) / "t.jinja"
                    path.write_text(source, encoding="utf-8")
                    self.assertFalse(ChatTemplate(path).qwen4)

    def test_the_words_of_each_table(self):
        try:
            frontend.use_family("qwen4")
            self.assertEqual(frontend.effort_kwargs("medium"), {"reasoning_effort": "high"})
            self.assertEqual(frontend.effort_kwargs("high"), {"reasoning_effort": "high"})
            self.assertEqual(frontend.effort_kwargs("xhigh"), {"reasoning_effort": "xhigh"})
            self.assertEqual(frontend.effort_kwargs("off"), {"enable_thinking": False})
            frontend.use_family(None)                                                  # Flash-Next: high means xhigh, medium is a level
            self.assertEqual(frontend.effort_kwargs("medium"), {"reasoning_effort": "medium"})
            self.assertEqual(frontend.effort_kwargs("high"), {"reasoning_effort": "xhigh"})
        finally:
            frontend.use_family(None)


class ClosedThinking(unittest.TestCase):
    def test_compact_closing_has_no_line_breaks(self):
        self.assertEqual(closed_with(REASONING_CLOSE, "</think>", True), "</think>")
        self.assertEqual(closed_with(REASONING_WRAP_UP, "</think>", True),
                         "\n\nI have thought about this long enough; time to give my answer.</think>")

    def test_the_other_models_keep_theirs(self):
        self.assertEqual(closed_with(REASONING_CLOSE, "</think>"), REASONING_CLOSE)
        self.assertEqual(closed_with(REASONING_WRAP_UP, "</think>", False), REASONING_WRAP_UP)
        self.assertEqual(closed_with(REASONING_CLOSE, "<channel|>"), "\n<channel|>")
        self.assertEqual(closed_with(REASONING_CLOSE, "<channel|>", True), "\n<channel|>")


class EffortPaths(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tok = ByteTokenizer()
        cls.engine = MockEngine(cls.tok, "<think>hm</think>ok", max_context=16384)
        cls.svc = Service(cls.engine, cls.tok, qwen4_template())
        cls.httpd = serve(cls.svc, port=0)
        cls.base = f"http://127.0.0.1:{cls.httpd.server_address[1]}"

    @classmethod
    def tearDownClass(cls):
        cls.httpd.shutdown()
        cls.httpd.server_close()
        frontend.use_family(None)                    # the words are module state: the next suite's models are not Qwen4

    def setUp(self):
        self.svc.config_effort = None
        self.svc.shared = {}
        self.svc.effort_end = False

    def post(self, path, body):
        req = urllib.request.Request(self.base + path, data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        self.engine.last_prompt = []
        try:
            with urllib.request.urlopen(req, timeout=30) as r:
                return r.status, json.loads(r.read())
        except urllib.error.HTTPError as e:
            with e:
                return e.code, json.loads(e.read())

    def prompt(self, path, body):
        status, answer = self.post(path, body)
        self.assertEqual(status, 200, (path, body, answer))
        return self.tok.decode(self.engine.last_prompt)

    def level(self, path, body):
        return level_of(self.prompt(path, body))

    def chat(self, **extra):
        return self.level("/v1/chat/completions", {"messages": MSG, "max_tokens": 8, **extra})

    def test_the_server_knows_the_model(self):
        self.assertTrue(self.svc.qwen4)
        self.assertIsNone(self.svc.family)             # the Qwen form: tool-call retries and the rest stay as they are

    def test_no_level_is_the_models_default(self):
        self.assertEqual(self.chat(), "high")

    def test_openai_levels(self):
        for sent, got in (("low", "low"), ("medium", "high"), ("high", "high"), ("xhigh", "xhigh"), ("max", "xhigh"),
                          ("none", "off"), ("off", "off"), ("minimal", "off"), (False, "off")):
            with self.subTest(sent):
                self.assertEqual(self.chat(reasoning_effort=sent), got)
                self.assertEqual(self.chat(reasoning={"effort": sent}), got)

    def test_template_kwargs(self):
        for kwargs, got in (({"reasoning_effort": "medium"}, "high"), ({"reasoning_effort": "off"}, "off"),
                            ({"enable_thinking": False}, "off"), ({"enable_thinking": True}, "high"),
                            ({"enable_thinking": False, "reasoning_effort": "low"}, "off"),
                            ({"thinking_mode": "xhigh"}, "xhigh")):
            with self.subTest(kwargs):
                self.assertEqual(self.chat(chat_template_kwargs=kwargs), got)

    def test_an_unknown_level_is_a_400_with_the_servers_words(self):
        status, answer = self.post("/v1/chat/completions", {"messages": MSG, "max_tokens": 8, "reasoning_effort": "bogus"})
        self.assertEqual(status, 400)
        self.assertIn("unknown reasoning effort", json.dumps(answer))

    def test_anthropic(self):
        base = {"model": "m", "max_tokens": 4096, "messages": MSG}
        for thinking, got in (({"type": "enabled", "budget_tokens": 1024}, "low"),
                              ({"type": "enabled", "budget_tokens": 4096}, "high"),      # medium: the model's default level
                              ({"type": "enabled", "budget_tokens": 32000}, "high"),
                              ({"type": "disabled"}, "off")):
            with self.subTest(thinking):
                self.assertEqual(self.level("/v1/messages", {**base, "thinking": thinking}), got)
        self.assertEqual(self.level("/v1/messages", {**base, "output_config": {"effort": "medium"}}), "high")

    def test_responses(self):
        self.assertEqual(self.level("/v1/responses", {"input": "hello", "reasoning": {"effort": "medium"}}), "high")
        self.assertEqual(self.level("/v1/responses", {"input": "hello", "reasoning": {"effort": "low"}}), "low")

    def test_the_configs_level(self):
        self.svc.config_effort = "low"
        self.assertEqual(self.chat(), "low")
        self.assertEqual(self.chat(reasoning_effort="medium"), "high")          # the request's own level wins
        self.assertEqual(self.chat(chat_template_kwargs={"enable_thinking": False}), "off")

    def test_a_tool_call_in_the_history_renders(self):
        call = {"id": "c1", "type": "function", "function": {"name": "get_weather", "arguments": "{\"city\": \"Lisbon\"}"}}
        tools = [{"type": "function", "function": {"name": "get_weather", "parameters": {
            "type": "object", "properties": {"city": {"type": "string"}}}}}]
        prompt = self.prompt("/v1/chat/completions", {"max_tokens": 8, "tools": tools, "reasoning_effort": "medium", "messages": [
            {"role": "user", "content": "weather?"}, {"role": "assistant", "content": "", "tool_calls": [call]},
            {"role": "tool", "tool_call_id": "c1", "content": "19 C"}]})
        self.assertIn("<tool_call>\n<function=get_weather>\n<parameter=city>\nLisbon\n</parameter>\n</function>\n</tool_call>", prompt)
        self.assertIn("<|im_start|>tool\n19 C\n<|im_end|>", prompt)
        self.assertEqual(level_of(prompt), "high")

    def test_effort_position_end(self):
        """The opt-in "effort_position": "end": the history is the default level's whatever the request asks, and the
        level follows in the template's own sentence right before the answer."""
        self.svc.effort_end = True
        default = self.prompt("/v1/chat/completions", {"messages": MSG, "max_tokens": 8})
        history = default[:-len(THINKS)]
        self.assertEqual(self.prompt("/v1/chat/completions", {"messages": MSG, "max_tokens": 8, "reasoning_effort": "medium"}), default)
        for sent in ("low", "xhigh"):
            with self.subTest(sent):
                got = self.prompt("/v1/chat/completions", {"messages": MSG, "max_tokens": 8, "reasoning_effort": sent})
                self.assertEqual(got, history + f"<|im_start|>system\nReasoning effort is set to {sent}.<|im_end|>\n" + THINKS)
        off = self.prompt("/v1/chat/completions", {"messages": MSG, "max_tokens": 8, "reasoning_effort": "none"})
        self.assertEqual(off, history + NO_THINK)


if __name__ == "__main__":
    unittest.main()
