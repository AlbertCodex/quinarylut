"""CPU unit tests for QuinaryLUT v16 Stable OpenAI-compatible serving utilities."""

from __future__ import annotations

import json
import unittest

from quinarylut.serve.modal_l4_openai import (
    normalize_openai_messages,
    parse_qwen4_tool_xml,
    resolve_thinking_mode,
)


class TestOpenAIServeHelpers(unittest.TestCase):
    def test_thinking_modes_and_aliases(self) -> None:
        self.assertEqual(resolve_thinking_mode({"enable_thinking": False}), ("off", None))
        self.assertEqual(resolve_thinking_mode({"reasoning_effort": "off"}), ("off", None))
        self.assertEqual(resolve_thinking_mode({"reasoning_effort": "none"}), ("off", None))
        self.assertEqual(resolve_thinking_mode({"reasoning_effort": "minimal"}), ("low", None))
        self.assertEqual(resolve_thinking_mode({"reasoning_effort": "low"}), ("low", None))
        self.assertEqual(resolve_thinking_mode({"reasoning_effort": "medium"}), ("high", None))
        self.assertEqual(resolve_thinking_mode({"reasoning_effort": "high"}), ("high", None))
        self.assertEqual(resolve_thinking_mode({"reasoning_effort": "xhigh"}), ("xhigh", None))
        self.assertEqual(resolve_thinking_mode({"reasoning_effort": "max", "thinking_budget": 2048}), ("xhigh", 2048))
        self.assertEqual(resolve_thinking_mode({}), ("high", None))

    def test_parse_qwen4_xml_tool_call_typed(self) -> None:
        tools = [
            {
                "type": "function",
                "function": {
                    "name": "read_file",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "path": {"type": "string"},
                            "start_line": {"type": "integer"},
                            "recursive": {"type": "boolean"},
                        },
                    },
                },
            }
        ]
        xml = (
            "\n<function=read_file>\n"
            "<parameter=path>\nREADME.md\n</parameter>\n"
            "<parameter=start_line>\n10\n</parameter>\n"
            "<parameter=recursive>\ntrue\n</parameter>\n"
            "</function>\n"
        )
        parsed = parse_qwen4_tool_xml(xml, tools)
        self.assertIsNotNone(parsed)
        assert parsed is not None
        self.assertEqual(parsed["name"], "read_file")
        args = json.loads(parsed["arguments"])
        self.assertEqual(args, {"path": "README.md", "start_line": 10, "recursive": True})

    def test_normalize_opencode_messages(self) -> None:
        msgs = [
            {"role": "developer", "content": [{"type": "text", "text": "Be concise."}]},
            {"role": "user", "content": [{"type": "text", "text": "Hi"}]},
            {
                "role": "assistant",
                "content": None,
                "reasoning": "Let me check",
                "tool_calls": [
                    {"id": "call_1", "type": "function", "function": {"name": "read_file", "arguments": '{"path":"a.py"}'}}
                ],
            },
            {"role": "tool", "tool_call_id": "call_1", "content": "print(1)"},
        ]
        norm = normalize_openai_messages(msgs)
        self.assertEqual(norm[0], {"role": "system", "content": "Be concise."})
        self.assertEqual(norm[1], {"role": "user", "content": "Hi"})
        self.assertEqual(norm[2]["reasoning_content"], "Let me check")
        self.assertEqual(norm[2]["content"], "")
        self.assertEqual(len(norm[2]["tool_calls"]), 1)
        self.assertEqual(norm[3]["tool_call_id"], "call_1")


if __name__ == "__main__":
    unittest.main()
