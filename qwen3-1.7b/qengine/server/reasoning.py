"""Qwen3 reasoning parser: split `<think>...</think>` from the answer (phase 5, sub-step 4).

In thinking mode Qwen3 writes its reasoning first:

    <think>\\nThe user asks for 17 * 23. 17 * 20 = 340, 17 * 3 = 51 ...\\n</think>\\n\\n391

OpenAI-style clients expect the reasoning in its own field and the answer in `content`:

    reasoning: "The user asks for 17 * 23. 17 * 20 = 340, 17 * 3 = 51 ..."
    content:   "391"

How the parser decides, on the token stream and the text stream together:
- `<think>` (151667) and `</think>` (151668) are single tokens in Qwen3's vocabulary (checked in
  tokenizer.json), and they are not "special" tokens, so their text also appears in the output
  text. The switch from reasoning to content happens at the first "</think>" in the text, and
  only once the `</think>` TOKEN has actually been generated. So the string "</think>" written
  with several smaller tokens does not end the reasoning on its own, and after the switch the
  answer may contain it freely. Known limitation (vLLM's text-based parser shares it): if such a
  hand-built "</think>" appears inside the reasoning and the real token follows later, the split
  happens at the hand-built one. Exact positions would need the detokenizer to report where each
  token's text starts.
- Where reasoning starts: (a) the output's first token is `<think>` (Qwen3 hybrid models with
  enable_thinking=True), or (b) the prompt already ends inside an open think block (templates of
  thinking-only models put `<think>` into the prompt). With enable_thinking=False the template
  pre-fills an empty `<think>\\n\\n</think>\\n\\n`, so the output is all content.
- A request cut off by max_tokens while still thinking returns reasoning and no content. (vLLM's
  Qwen3 parser returns such text as content in non-streaming mode; a truncated chain of thought
  is not an answer, so we keep it as reasoning.)
- Newlines around the tags are layout, not text: the reasoning loses its leading and trailing
  newlines and the content its leading ones. While streaming, trailing newlines and a possible
  start of "</think>" are held back until the next text shows what they are, so the streamed
  pieces always add up to exactly the non-streamed result.
"""

from __future__ import annotations

THINK_START, THINK_END = "<think>", "</think>"
THINK_START_ID, THINK_END_ID = 151667, 151668
IM_START_ID = 151644


def template_has_reasoning(chat_template: str) -> bool:
    """Does this model think in <think> blocks? Its own chat template says so (phase 6).

    Hybrid Qwen3 (0.6B / 1.7B) templates handle <think> and enable_thinking; the
    Qwen3-*-Instruct-2507 template has neither: that model never thinks. With the parser on, the
    tool / response-format grammar of a non-thinking model would force it to open a <think> block
    it never closes (the reply could not end). vLLM leaves this choice to the user
    (--reasoning-parser per model); "auto" reads it from the template instead."""
    return THINK_START in chat_template


def prompt_reasoning_state(prompt_ids: list[int]) -> str:
    """Where a chat prompt leaves the model: "closed" (an empty think block was pre-filled:
    no reasoning), "inside" (the prompt opened <think>: the output starts as reasoning) or
    "open" (the model decides by writing <think> itself, or not)."""
    last_turn = len(prompt_ids) - 1 - prompt_ids[::-1].index(IM_START_ID) if IM_START_ID in prompt_ids else 0
    tail = prompt_ids[last_turn:]
    if THINK_END_ID in tail:
        return "closed"
    if THINK_START_ID in tail:
        return "inside"
    return "open"


class Qwen3ReasoningParser:
    def __init__(self, prompt_state: str):
        # "pending": nothing generated yet, the first token decides (only in "open").
        self.state = {"inside": "reasoning", "open": "pending", "closed": "content"}[prompt_state]
        self.used_reasoning = self.state == "reasoning"
        self._buf = ""              # reasoning text not emitted yet
        self._end_seen = False      # the </think> token has been generated
        self._drop_start = False    # the "<think>" text is still at the front of _buf
        self._r_started = False     # some reasoning character was emitted (leading \\n stripped)
        self._c_started = False     # same for content

    def feed(self, text: str, token_ids: list[int], final: bool) -> tuple[str, str]:
        """One delta in -> (reasoning delta, content delta)."""
        if self.state == "pending" and token_ids:
            if token_ids[0] == THINK_START_ID:
                self.state, self.used_reasoning, self._drop_start = "reasoning", True, True
            else:
                self.state = "content"
        if THINK_END_ID in token_ids:
            self._end_seen = True
        if self.state == "content" or self.state == "pending":
            return "", self._content(text)
        self._buf += text
        if self._drop_start and self._buf.startswith(THINK_START):
            self._buf = self._buf[len(THINK_START):]
            self._drop_start = False
        elif self._drop_start and THINK_START.startswith(self._buf):
            return "", ""  # "<think>" has not fully arrived as text yet
        else:
            self._drop_start = False
        if self._end_seen and (i := self._buf.find(THINK_END)) != -1:
            reasoning = self._reasoning(self._buf[:i].rstrip("\n"))
            rest = self._buf[i + len(THINK_END):]
            self._buf, self.state = "", "content"
            return reasoning, self._content(rest)
        if final:
            out, self._buf = self._buf.rstrip("\n"), ""
            return self._reasoning(out), ""
        # Hold back what could still change meaning: trailing newlines (dropped if "</think>"
        # follows) and a partial "</think>" at the end.
        keep = len(self._buf.rstrip("\n"))
        for k in range(min(len(THINK_END) - 1, keep), 0, -1):
            if self._buf[:keep].endswith(THINK_END[:k]):
                keep -= k
                # The newlines before a partial "</think>" are held back as well (caught by a
                # test: "abc\n</th" leaked "abc\n").
                keep = len(self._buf[:keep].rstrip("\n"))
                break
        out, self._buf = self._buf[:keep], self._buf[keep:]
        return self._reasoning(out), ""

    def _reasoning(self, s: str) -> str:
        if not self._r_started:
            s = s.lstrip("\n")
            self._r_started = bool(s)
        return s

    def _content(self, s: str) -> str:
        if not self._c_started and self.used_reasoning:
            s = s.lstrip("\n")  # the "\\n\\n" after </think> is layout
        self._c_started = self._c_started or bool(s)
        return s


def reasoning_structural_tag(fmt: dict, prompt_state: str) -> dict:
    """An XGrammar structural tag that leaves the reasoning free and constrains what follows
    "</think>\\n\\n" (the answer) with `fmt` (an XGrammar format: json_schema / regex / grammar).
    The same shape as XGrammar's built-in "qwen_3" template, which assumes the prompt opened the
    think block; here the model may also have to write <think> itself."""
    think = {"type": "tag", "begin": "" if prompt_state == "inside" else THINK_START,
             "content": {"type": "any_text"}, "end": THINK_END}
    return {"type": "structural_tag",
            "format": {"type": "sequence", "elements": [think, {"type": "const_string", "value": "\n\n"}, fmt]}}
