"""Qwen3 reasoning parser (phase 5, sub-step 4): CPU only.

Deltas are made the way the server sees them: tokens go through the phase 4 detokenizer one at
a time (text pieces may be empty while a UTF-8 character is incomplete), and then consecutive
deltas are merged in many different groupings, as AsyncLLM does for a slow reader. Whatever the
grouping, the reasoning and the content must add up to the same strings.
"""

from __future__ import annotations

import random

import pytest

from qengine.sampling import SamplingParams
from qengine.server.reasoning import (THINK_END_ID, THINK_START_ID, Qwen3ReasoningParser,
                                      prompt_reasoning_state)
from qengine.tokenizer import Qwen3Tokenizer
from qengine.tokenizer.detokenizer import IncrementalDetokenizer

TOK = Qwen3Tokenizer("models/Qwen3-0.6B")


def _deltas(ids, params=None):
    """Per-token (text, [id]) deltas through the real detokenizer; the last one is final."""
    d = IncrementalDetokenizer(TOK, params or SamplingParams())
    out = []
    for k, t in enumerate(ids):
        d.update(t)
        out.append((d.next_chunk(k == len(ids) - 1), [t]))
    return out


def _groupings(deltas, n_random=30):
    yield deltas  # one per token
    yield [("".join(t for t, _ in deltas), [i for _, ids in deltas for i in ids])]  # all at once
    rng = random.Random(0)
    for _ in range(n_random):
        cuts = sorted(rng.sample(range(1, len(deltas)), k=min(len(deltas) - 1, rng.randint(1, 6))))
        groups, start = [], 0
        for c in cuts + [len(deltas)]:
            part = deltas[start:c]
            groups.append(("".join(t for t, _ in part), [i for _, ids in part for i in ids]))
            start = c
        yield groups


def _char_groupings(deltas, n_random=30):
    """Cuts at arbitrary characters, not token boundaries (what stop-string hold-back produces):
    a token's id travels with the piece where its text starts, or earlier if its text is empty."""
    text = "".join(t for t, _ in deltas)
    starts, pos = [], 0
    for t, ids in deltas:
        starts.append((pos, ids))
        pos += len(t)
    rng = random.Random(1)
    for _ in range(n_random):
        cuts = sorted(set(rng.sample(range(1, len(text)), k=min(len(text) - 1, rng.randint(1, 8))))) if len(text) > 1 else []
        bounds = [0] + cuts + [len(text)]
        groups = []
        for a, b in zip(bounds, bounds[1:]):
            last = b == len(text)
            ids = [i for p, ids_ in starts if (a <= p < b) or (last and p >= b) or (a == 0 and p < a)
                   for i in ids_]
            groups.append((text[a:b], ids))
        yield groups


def _parse(state, groups):
    p = Qwen3ReasoningParser(state)
    r = c = ""
    for k, (text, ids) in enumerate(groups):
        dr, dc = p.feed(text, ids, final=k == len(groups) - 1)
        r += dr
        c += dc
    return r, c, p.used_reasoning


def _ids(*parts):
    """Token ids from text parts; a part that is an int is used as a token id."""
    out = []
    for p in parts:
        out += [p] if isinstance(p, int) else TOK.encode(p)
    return out


CASES = [
    # (name, prompt state, ids, expected reasoning, expected content, used_reasoning)
    ("thinking", "open", _ids(THINK_START_ID, "\nLet me think: 17 * 20 = 340.\nThen 51.\n", THINK_END_ID,
                              "\n\nThe answer is 391."),
     "Let me think: 17 * 20 = 340.\nThen 51.", "The answer is 391.", True),
    ("empty think", "open", _ids(THINK_START_ID, "\n\n", THINK_END_ID, "\n\nHi!"), "", "Hi!", True),
    ("cut while thinking", "open", _ids(THINK_START_ID, "\nhmm, İstanbul 🌸\n"), "hmm, İstanbul 🌸", "", True),
    ("no think block", "open", _ids("Hello\n\nworld 🇹🇷\n"), "", "Hello\n\nworld 🇹🇷\n", False),
    ("thinking disabled", "closed", _ids("\n\nAnswer\n"), "", "\n\nAnswer\n", False),
    ("prompt opened it", "inside", _ids("\nreason ş\n", THINK_END_ID, "\n\nans ğ"), "reason ş", "ans ğ", True),
    ("hand-built tag in the answer", "open",
     _ids(THINK_START_ID, "\nr\n", THINK_END_ID, "\n\nuse ", "</", "think", ">", " to close"),
     "r", "use </think> to close", True),
    ("hand-built tag, no real end", "open", _ids(THINK_START_ID, "\na ", "</", "think", "> b"),
     "a </think> b", "", True),
    ("newlines inside reasoning", "open", _ids(THINK_START_ID, "\n\nx\n\n\ny\n\n", THINK_END_ID, "\n\n\nz\n"),
     "x\n\n\ny", "z\n", True),
]


@pytest.mark.parametrize("case", CASES, ids=[c[0] for c in CASES])
def test_every_grouping_gives_the_same_split(case):
    _, state, ids, exp_r, exp_c, used = case
    plain = _deltas(ids)
    # With a stop string the detokenizer holds text back (phase 4), so pieces lag the tokens and
    # can end inside "</think>".
    held = _deltas(ids, SamplingParams(stop=["#a-stop-that-never-matches#"]))
    for groups in [*_groupings(plain), *_groupings(held), *_char_groupings(plain)]:
        assert _parse(state, groups) == (exp_r, exp_c, used), groups


def test_hand_built_tags_are_really_several_tokens():
    pieces = _ids("</", "think", ">")
    assert THINK_END_ID not in pieces and len(pieces) == 3
    assert TOK.decode(pieces) == "</think>"


def test_tag_split_across_deltas_is_held_back():
    """Stop-string hold-back can cut "</think>" in the middle of its text: nothing of it may
    leak into the reasoning."""
    p = Qwen3ReasoningParser("open")
    assert p.feed("<think>\nabc\n</th", [THINK_START_ID, 1, 2, THINK_END_ID], False) == ("abc", "")
    assert p.feed("ink>\n\nok", [5], True) == ("", "ok")


def test_prompt_reasoning_state():
    chat = lambda think: TOK.encode_chat([{"role": "user", "content": "hi"}], enable_thinking=think)  # noqa: E731
    assert prompt_reasoning_state(chat(True)) == "open"
    assert prompt_reasoning_state(chat(False)) == "closed"
    assert prompt_reasoning_state(chat(True) + [THINK_START_ID] + TOK.encode("\n")) == "inside"
    # A finished think block in an EARLIER turn does not count: only the last turn matters.
    history = TOK.encode_chat([{"role": "user", "content": "a"},
                               {"role": "assistant", "content": "<think>\nx\n</think>\n\nb"},
                               {"role": "user", "content": "c"}], enable_thinking=True)
    assert prompt_reasoning_state(history) == "open"
