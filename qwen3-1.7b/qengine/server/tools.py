"""Qwen3 tool calling: request validation, the grammar that enforces calls, and the parser that
turns the model's text into OpenAI `tool_calls` (phase 5, sub-step 5).

Qwen3 calls tools in the Hermes format that its chat template teaches in the system prompt:

    <tool_call>
    {"name": "get_weather", "arguments": {"city": "Paris"}}
    </tool_call>

Enforcement. Every request with tools (and tool_choice other than "none") carries an XGrammar
structural tag. Before "<tool_call>" the text is free; once the model writes "<tool_call>", the
grammar allows only `\\n{"name": "<one of the tools>", "arguments": ` + JSON matching that tool's
parameter schema + `}\\n</tool_call>`. So every call parses and validates: it is not hoped for.

    tool_choice   grammar
    -----------   -------------------------------------------------------------------
    "auto"        free text; any number of calls (triggered tags, at_least_one=False)
    "required"    at least one call (at_least_one=True)
    named         exactly that tool's call, nothing else
    "none"        no grammar, and the tools are not shown to the model at all

The pieces are the same as XGrammar's built-in "qwen_3" template (a test checks that they are
identical). We build them here instead of calling `xgrammar.get_model_structural_tag` because:
- with thinking on, the built-in tag starts the think block with begin "" and forbids "<think>"
  in the text, i.e. it expects the prompt to have opened the block. Our template lets the model
  write "<think>" itself, and the built-in tag rejected such an output (checked in sub-step 4/5).
  The thinking part comes from reasoning.reasoning_structural_tag, which knows the prompt state.
- importing xgrammar takes 1.25 s and loads torch in the API process, which otherwise has neither.

Parsing works on the content text that the reasoning parser lets through. A tool call is found by
its text "<tool_call>", the same rule the grammar's trigger uses, so the parser and the grammar
always agree. Whitespace next to a tool call block (the model writes "\\n\\n" between blocks) is
dropped, in streaming and non-streaming alike.
"""

from __future__ import annotations

import json
import re
import uuid
from dataclasses import dataclass, field

CALL_START = "<tool_call>"
CALL_END = "</tool_call>"
_ARGS_END = "}\n" + CALL_END  # closes the outer {"name": ..., "arguments": ...} object
_HEAD = re.compile(r'\n\{"name": "((?:[^"\\]|\\.)*)", "arguments": ')


def check_tools(tools: list[dict] | None, tool_choice, parallel_tool_calls: bool | None) -> tuple[list[dict], object]:
    """Validate the OpenAI `tools` / `tool_choice` fields; returns (tools, normalized tool_choice).
    Raises ValueError (HTTP 400) for anything we cannot enforce."""
    tools = tools or []
    names = []
    for t in tools:
        f = t.get("function") if isinstance(t, dict) else None
        if not isinstance(t, dict) or t.get("type") != "function" or not isinstance(f, dict) \
                or not isinstance(f.get("name"), str) or not f["name"]:
            raise ValueError('each tool must be {"type": "function", "function": {"name": ...}}')
        params = f.get("parameters", True)
        if not isinstance(params, (dict, bool)):
            raise ValueError(f"tool {f['name']!r}: parameters must be a JSON schema object")
        names.append(f["name"])
    if len(set(names)) != len(names):
        raise ValueError("tool names must be unique")
    if tool_choice is None:
        tool_choice = "auto" if tools else "none"  # OpenAI's default
    if isinstance(tool_choice, dict):
        name = (tool_choice.get("function") or {}).get("name") if tool_choice.get("type") == "function" else None
        if not isinstance(name, str):
            raise ValueError('tool_choice must be "none", "auto", "required" or '
                             '{"type": "function", "function": {"name": ...}}')
        if name not in names:
            raise ValueError(f"tool_choice names {name!r}, which is not in tools")
        tool_choice = name
    elif tool_choice not in ("none", "auto", "required"):
        raise ValueError(f"unsupported tool_choice {tool_choice!r}")
    elif tool_choice != "none" and not tools:
        raise ValueError(f'tool_choice "{tool_choice}" needs tools')
    if parallel_tool_calls not in (None, True, False):
        raise ValueError("parallel_tool_calls must be a boolean")
    return tools, tool_choice


def _call_tag(f: dict) -> dict:
    return {"type": "tag", "begin": f'{CALL_START}\n{{"name": "{f["name"]}", "arguments": ',
            "content": {"type": "json_schema", "json_schema": f.get("parameters", True)},
            "end": _ARGS_END}


def tool_format(tools: list[dict], tool_choice: str, parallel_tool_calls: bool | None) -> dict:
    """The structural-tag format (the part inside {"type": "structural_tag", "format": ...}) that
    enforces tool_choice. tool_choice is the normalized value from check_tools, not "none"."""
    funcs = [t["function"] for t in tools]
    if tool_choice not in ("auto", "required"):  # a named tool: exactly one call of it
        return _call_tag(next(f for f in funcs if f["name"] == tool_choice))
    return {"type": "triggered_tags", "triggers": [CALL_START], "tags": [_call_tag(f) for f in funcs],
            "at_least_one": tool_choice == "required",
            "stop_after_first": parallel_tool_calls is False,
            # The think block is handled by the reasoning part of the tag; its markers must not
            # appear again in the answer.
            "excludes": ["<think>", "</think>"]}


@dataclass
class ToolCallDelta:
    """One streaming piece of a tool call, in OpenAI's shape: the first piece of a call carries
    its id and name, later pieces only more of the arguments text."""
    index: int
    id: str | None = None
    name: str | None = None
    arguments: str = ""

    def to_openai(self) -> dict:
        d: dict = {"index": self.index}
        fn: dict = {"arguments": self.arguments}
        if self.id is not None:
            d["id"], d["type"] = self.id, "function"
            fn["name"] = self.name
        d["function"] = fn
        return d


@dataclass
class ToolCall:
    id: str
    name: str
    arguments: str = ""
    complete: bool = False


@dataclass
class Qwen3ToolParser:
    """Content text in, (plain content, tool call pieces) out, any chunking.

    States: "text" (outside a call) and "call" (after "<tool_call>"). In "text", a trailing piece
    that may be the start of "<tool_call>", and trailing whitespace, are held back until the next
    text shows what they are. In "call", the name is sent as soon as the head
    `\\n{"name": "...", "arguments": ` is complete, then the arguments text as it grows, holding
    back a tail that may be the start of `}\\n</tool_call>`.

    A call cut off by max_tokens stays incomplete (its arguments are partial JSON); the response's
    finish_reason "length" says so, and streaming and non-streaming report the same pieces."""
    calls: list[ToolCall] = field(default_factory=list)
    _state: str = "text"
    _buf: str = ""
    _ws: str = ""          # held-back whitespace outside calls
    _after_call: bool = False  # drop the whitespace right after a call block

    def feed(self, text: str, final: bool) -> tuple[str, list[ToolCallDelta]]:
        self._buf += text
        out, deltas = "", []
        while True:
            if self._state == "text":
                i = self._buf.find(CALL_START)
                if i < 0:
                    out += self._emit_text(final)
                    return out, deltas
                out += self._text(self._buf[:i], before_call=True)
                self._buf = self._buf[i + len(CALL_START):]
                self._state = "call"
                self.calls.append(ToolCall(id=f"call_{uuid.uuid4().hex[:24]}", name=""))
            else:
                call = self.calls[-1]
                if not call.name:
                    m = _HEAD.match(self._buf)
                    if m is None:
                        if final:  # cut off inside the head: no name to report
                            self.calls.pop()
                            self._buf = ""
                        return out, deltas
                    call.name = json.loads(f'"{m.group(1)}"')
                    self._buf = self._buf[m.end():]
                    deltas.append(ToolCallDelta(len(self.calls) - 1, call.id, call.name))
                j = self._buf.find(_ARGS_END)
                if j < 0:
                    keep = 0 if final else _partial_suffix(self._buf, _ARGS_END)
                    piece, self._buf = self._buf[:len(self._buf) - keep], self._buf[len(self._buf) - keep:]
                    self._add_args(deltas, piece)
                    return out, deltas
                self._add_args(deltas, self._buf[:j])
                call.complete = True
                self._buf = self._buf[j + len(_ARGS_END):]
                self._state = "text"
                self._after_call = True

    def _add_args(self, deltas: list[ToolCallDelta], piece: str) -> None:
        if not piece:
            return
        self.calls[-1].arguments += piece
        idx = len(self.calls) - 1
        if deltas and deltas[-1].index == idx:
            deltas[-1].arguments += piece
        else:
            deltas.append(ToolCallDelta(idx, arguments=piece))

    def _emit_text(self, final: bool) -> str:
        keep = 0 if final else _partial_suffix(self._buf, CALL_START)
        piece, self._buf = self._buf[:len(self._buf) - keep], self._buf[len(self._buf) - keep:]
        out = self._text(piece, before_call=False)
        if final and self._ws and not self.calls:
            out, self._ws = out + self._ws, ""  # no call at all: the text is returned exactly
        return out

    def _text(self, piece: str, before_call: bool) -> str:
        if self._after_call:
            piece = piece.lstrip()
            if not piece:
                return ""
            self._after_call = False
        if before_call:  # whitespace in front of a call block is dropped
            piece = piece.rstrip()
            # Held-back whitespace between words stays ("Let " + "me" must not become "Letme":
            # caught by the character-level chunking test).
            out = self._ws + piece if piece else ""
            self._ws = ""
            return out
        if not piece:
            return ""
        stripped = piece.rstrip()
        if not stripped:
            self._ws += piece
            return ""
        out = self._ws + stripped
        self._ws = piece[len(stripped):]
        return out


def _partial_suffix(s: str, marker: str) -> int:
    """Length of the longest end of s that is a proper start of marker."""
    for k in range(min(len(marker) - 1, len(s)), 0, -1):
        if s.endswith(marker[:k]):
            return k
    return 0
