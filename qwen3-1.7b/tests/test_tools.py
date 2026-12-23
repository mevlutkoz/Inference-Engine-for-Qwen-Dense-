"""Qwen3 tool calling (phase 5, sub-step 5): grammar and parser, CPU only.

- Our tool grammar is the same as XGrammar's built-in "qwen_3" template, except for the think
  part, where the built-in one rejects a model that writes "<think>" itself (why we build ours).
- The grammar enforces each tool_choice mode (checked with a matcher on token ids).
- The parser gives the same content and calls however the text is cut into deltas, and the
  streamed pieces add up to the final calls.
"""

from __future__ import annotations

import json
import random

import pytest
import xgrammar as xgr

from qengine.sampling import SamplingParams
from qengine.sampling.structured import GrammarBackend
from qengine.server.reasoning import reasoning_structural_tag
from qengine.server.tools import Qwen3ToolParser, check_tools, tool_format
from qengine.tokenizer import Qwen3Tokenizer
from qengine.tokenizer.detokenizer import IncrementalDetokenizer

TOK = Qwen3Tokenizer("models/Qwen3-0.6B")
WEATHER = {"type": "function", "function": {
    "name": "get_weather", "description": "Current weather",
    "parameters": {"type": "object", "properties": {"city": {"type": "string"},
                                                    "unit": {"type": "string", "enum": ["c", "f"]}},
                   "required": ["city"], "additionalProperties": False}}}
TIME = {"type": "function", "function": {"name": "get_time"}}  # no parameters: any JSON
TOOLS = [WEATHER, TIME]


def _call(name, args):
    return f'<tool_call>\n{{"name": "{name}", "arguments": {args}}}\n</tool_call>'


# ------------------------------------------------------------------------------ grammar

@pytest.mark.parametrize("choice,parallel", [("auto", None), ("required", None), ("required", False),
                                             ("get_weather", None), ("get_time", None)])
def test_tool_format_equals_xgrammar_builtin(choice, parallel):
    tc = choice if choice in ("auto", "required") else {"type": "function", "function": {"name": choice}}
    builtin = xgr.get_model_structural_tag("qwen_3", tools=TOOLS, tool_choice=tc, reasoning=False,
                                           parallel_tool_calls=parallel is not False)
    ours = xgr.StructuralTag.model_validate({"type": "structural_tag", "format": tool_format(TOOLS, choice, parallel)})
    assert ours.model_dump() == builtin.model_dump()


@pytest.fixture(scope="module")
def backend():
    return GrammarBackend(TOK, 151936, 4)


def _accepts(backend, tag: dict, text: str, end: bool = True) -> bool:
    m = backend.matcher(SamplingParams(structural_tag=tag))
    if not all(m.accept_token(t) for t in TOK.encode(text)):
        return False
    return m.accept_token(min(TOK.eos_token_ids)) if end else True


def test_think_part_why_we_build_our_own_tag(backend):
    out = "<think>\nok\n</think>\n\n" + _call("get_weather", '{"city": "Paris"}')
    builtin = xgr.get_model_structural_tag("qwen_3", tools=TOOLS, tool_choice="auto", reasoning=True).model_dump()
    assert not _accepts(backend, builtin, out)  # expects the prompt to have opened <think>
    assert _accepts(backend, builtin, out[len("<think>"):])
    assert _accepts(backend, reasoning_structural_tag(tool_format(TOOLS, "auto", None), "open"), out)
    assert _accepts(backend, reasoning_structural_tag(tool_format(TOOLS, "auto", None), "inside"), out[len("<think>"):])


def _tag(choice, parallel=None):
    return {"type": "structural_tag", "format": tool_format(TOOLS, choice, parallel)}


W_PARIS = _call("get_weather", '{"city": "Paris"}')
T_ANY = _call("get_time", '[1, "x"]')


@pytest.mark.parametrize("choice,parallel,text,ok", [
    ("auto", None, "Just text, no call.", True),
    ("auto", None, "Let me check.\n" + W_PARIS + "\n" + T_ANY, True),
    ("auto", None, _call("get_weather", '{"town": "Paris"}'), False),        # not in the schema
    ("auto", None, _call("get_weather", '{"city": 3}'), False),              # wrong type
    ("auto", None, _call("get_weather", '{"city": "P", "unit": "k"}'), False),  # not in the enum
    ("auto", None, _call("delete_all", "{}"), False),                        # unknown tool
    ("auto", None, '<tool_call>\n{"name": "get_weather", "arguments": {"city": "Paris"', False),  # unclosed
    ("required", None, "No call here.", False),
    ("required", None, W_PARIS, True),
    ("required", None, W_PARIS + "\n" + W_PARIS, True),
    ("required", False, W_PARIS + "\n" + W_PARIS, False),                    # parallel_tool_calls=False
    ("get_time", None, T_ANY, True),
    ("get_time", None, W_PARIS, False),                                     # another tool
    ("get_time", None, "Sure. " + T_ANY, False),                            # text before the call
])
def test_grammar_enforces_tool_choice(backend, choice, parallel, text, ok):
    assert _accepts(backend, _tag(choice, parallel), text) is ok


def test_check_tools_validation():
    assert check_tools(None, None, None) == ([], "none")
    assert check_tools(TOOLS, None, None)[1] == "auto"
    assert check_tools(TOOLS, {"type": "function", "function": {"name": "get_time"}}, None)[1] == "get_time"
    for tools, choice, msg in [
        ([{"type": "function"}], None, "each tool"),
        ([{"type": "code_interpreter"}], None, "each tool"),
        ([WEATHER, WEATHER], None, "unique"),
        (TOOLS, {"type": "function", "function": {"name": "nope"}}, "not in tools"),
        (TOOLS, "sometimes", "unsupported tool_choice"),
        (None, "required", "needs tools"),
        ([{"type": "function", "function": {"name": "f", "parameters": "x"}}], None, "JSON schema"),
    ]:
        with pytest.raises(ValueError, match=msg):
            check_tools(tools, choice, None)


# ------------------------------------------------------------------------------- parser

def _deltas(text):
    ids = TOK.encode(text)
    d = IncrementalDetokenizer(TOK, SamplingParams())
    out = []
    for k, t in enumerate(ids):
        d.update(t)
        out.append(d.next_chunk(k == len(ids) - 1))
    assert "".join(out) == text
    return out


def _groupings(pieces, n=40):
    yield pieces
    yield ["".join(pieces)]
    text = "".join(pieces)
    rng = random.Random(0)
    for _ in range(n):  # cuts at any character, as stop-string hold-back can produce
        cuts = sorted(set(rng.sample(range(1, len(text)), k=min(len(text) - 1, rng.randint(1, 10)))))
        b = [0] + cuts + [len(text)]
        yield [text[x:y] for x, y in zip(b, b[1:])]


def _parse(groups):
    p = Qwen3ToolParser()
    content, streamed = "", {}
    for k, g in enumerate(groups):
        c, deltas = p.feed(g, final=k == len(groups) - 1)
        content += c
        for d in deltas:
            o = d.to_openai()
            if d.index not in streamed:
                assert "id" in o and o["function"]["name"], "the first piece of a call carries id and name"
                streamed[d.index] = {"id": o["id"], "name": o["function"]["name"], "arguments": ""}
            else:
                assert "id" not in o
            streamed[d.index]["arguments"] += o["function"]["arguments"]
    final = [{"id": c.id, "name": c.name, "arguments": c.arguments} for c in p.calls]
    assert [streamed[i] for i in sorted(streamed)] == final  # the stream adds up to the calls
    return content, [(c.name, c.arguments, c.complete) for c in p.calls]


NESTED = '{"q": {"a": [1, {"b": "}"}]}, "s": "x\\n</tool_call>"}'
PARSE_CASES = [
    ("text only", "Hello 🌸 İstanbul\n\n", "Hello 🌸 İstanbul\n\n", []),
    ("one call", W_PARIS, "", [("get_weather", '{"city": "Paris"}', True)]),
    ("text, then calls", "Let me check ş.\n\n" + W_PARIS + "\n" + T_ANY + "\n",
     "Let me check ş.", [("get_weather", '{"city": "Paris"}', True), ("get_time", '[1, "x"]', True)]),
    ("call, then text", W_PARIS + "\n\nDone, ğ.\n", "Done, ğ.", [("get_weather", '{"city": "Paris"}', True)]),
    ("nested braces and a tag inside a string", _call("get_time", NESTED), "", [("get_time", NESTED, True)]),
    ("cut inside the arguments", '<tool_call>\n{"name": "get_weather", "arguments": {"city": "Par', "",
     [("get_weather", '{"city": "Par', False)]),
    ("cut inside the head", 'ok <tool_call>\n{"name": "get_wea', "ok", []),
    ("cut inside the start tag", "ok <tool_", "ok <tool_", []),
]


@pytest.mark.parametrize("case", PARSE_CASES, ids=[c[0] for c in PARSE_CASES])
def test_parser_any_chunking(case):
    _, text, exp_content, exp_calls = case
    for groups in _groupings(_deltas(text)):
        assert _parse(groups) == (exp_content, exp_calls), groups


def test_parsed_arguments_are_json():
    _, calls = _parse([W_PARIS + "\n" + _call("get_time", NESTED)])
    assert [json.loads(a) for _, a, _ in calls] == [{"city": "Paris"}, json.loads(NESTED)]
