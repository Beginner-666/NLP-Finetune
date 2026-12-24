"""CPU regression checks. Run with PYTHONPATH=src python3 -m unittest scripts.test_pipeline."""
import json
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import mock_open, patch

from stage1_eval import decode_output, parse_prefix, score, stop_ids, tools_for_scheme, training_eos
from stage2_train import IGNORE, read_examples
from stage3_data import compact, convert_tool, infer_required, make_row


class CharacterTokenizer:
    eos_token_id = 1

    def get_added_vocab(self):
        return {"<|im_end|>": 2}

    def encode(self, text, **kwargs):
        return list(map(ord, text))

    def decode(self, ids, **kwargs):
        return "".join(map(chr, ids))


class PipelineTests(unittest.TestCase):
    def test_prefix(self):
        calls = [{"name": "f", "arguments": {"a": [1, "]", {"b": True}]}}]
        raw = compact(calls)
        self.assertEqual(parse_prefix(" \n" + raw + "extra"), (calls, "extra"))
        for bad in ("", raw[:-1], "explanation " + raw, "```" + raw, '[{"name":0,"arguments":{}}]'):
            self.assertIsNone(parse_prefix(bad)[0])
        self.assertEqual(score([], []), "correct")
        self.assertEqual(score(None, []), "format")

    def test_stopping(self):
        tok = CharacterTokenizer()
        cfg = SimpleNamespace(eos_token_id=1, vocab_size=256)
        eos = stop_ids(cfg, tok)
        ids = tok.encode("[]")
        self.assertEqual(decode_output(tok, ids + [1], eos)["stop_token_id"], 1)
        self.assertTrue(decode_output(tok, ids + tok.encode("tail") + [2], eos)["has_trailing_text"])
        self.assertEqual(decode_output(tok, ids, eos)["stop_reason"], "max_new_tokens")
        self.assertEqual(decode_output(tok, ids + [1, 1], eos, len(ids))["stop_reason"], "array")

    def test_schema(self):
        tool = {"name": "f", "parameters": {
            "ticker": {"type": "str", "default": "XYZ"},
            "n": {"type": "int, optional", "default": "123"},
            "enabled": {"type": "bool", "description": "Defaults to false.", "default": False},
            "expr": {"type": "Callable[[float], float]"},
        }}
        nested = convert_tool(tool)
        params = nested["parameters"]
        self.assertEqual(params["required"], ["ticker", "expr"])
        self.assertNotIn("default", params["properties"]["n"])
        self.assertNotIn("default", params["properties"]["ticker"])
        self.assertIs(params["properties"]["enabled"]["default"], False)
        self.assertEqual(params["properties"]["expr"]["type"], "string")
        self.assertEqual(convert_tool(nested), nested)
        self.assertIn("default", tool["parameters"]["ticker"])

    def test_required_evidence(self):
        cases = [
            ({"default": "example"}, True),
            ({"description": "Default value is 30."}, False),
            ({"description": "If not provided, a default value is used."}, False),
            ({"description": "JSON (default) or CSV."}, False),
            ({"description": "Not optional. Default is 30."}, True),
            ({"description": "No default is provided."}, True),
            ({"description": "This field is not required."}, False),
            ({"type": "int, optional", "description": "Required for some requests."}, False),
            ({"required": True, "type": "str, optional"}, True),
            ({"optional": True, "description": "Mandatory."}, False),
        ]
        for fields, expected in cases:
            with self.subTest(fields=fields):
                self.assertIs(infer_required({"type": "str", **fields}), expected)

    def test_explicit_required_survives_round_trip(self):
        props = {"a": {"type": "integer", "description": "Optional."},
                 "b": {"type": "integer", "default": 3}}
        for required in ([], ["a"], ["b", "a"]):
            tool = {"name": "f", "parameters": {"type": "dict", "properties": props,
                                                "required": required}}
            result = tools_for_scheme([tool], "b")[0]
            self.assertEqual(result["parameters"]["required"], required)

    def test_supervision_and_validation(self):
        tok = CharacterTokenizer()
        eos = training_eos(SimpleNamespace(eos_token_id=3, vocab_size=256))
        row = make_row("sys", [{"name": "f", "parameters": {"n": {"type": "int"}}}], "request", "[]")
        with patch.object(Path, "open", mock_open(read_data=json.dumps(row))):
            examples, meta = read_examples(Path("validation.jsonl"), tok, 1024, None,
                                           end_id=eos, schema="nested")
        self.assertIn('"properties"', meta["prompt"])
        self.assertIn("request", meta["prompt"])
        self.assertEqual(meta["source_schema"], "flat")
        self.assertEqual(examples[0]["labels"], [IGNORE] * meta["prompt_tokens"] + tok.encode("[]") + [eos])

    def test_exact_matching(self):
        refs = [("f", {"n": [i]}, {"n"}) for i in (1, 2)]
        calls = [{"name": "f", "arguments": {"n": i}} for i in (2, 1)]
        self.assertEqual(score(calls, refs), "correct")
        self.assertEqual(score(calls[:1], refs), "call_count")
        self.assertEqual(score([calls[0]] * 2, refs), "arguments")
        calls[1]["arguments"]["n"] = True
        self.assertEqual(score(calls, refs), "arguments")
