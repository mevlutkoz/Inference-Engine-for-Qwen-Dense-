"""Tokenizer and chat template vs HF transformers (pitfalls 16-20)."""

import unicodedata

import pytest
from transformers import AutoTokenizer

from qengine.tokenizer import Qwen3Tokenizer

MODEL = "models/Qwen3-1.7B"


@pytest.fixture(scope="module")
def ours():
    return Qwen3Tokenizer(MODEL)


@pytest.fixture(scope="module")
def hf():
    return AutoTokenizer.from_pretrained(MODEL)


TEXTS = [
    "Hello, world!",
    "Türkçe karakterler: ğüşıöç ĞÜŞİÖÇ, İstanbul'da ılık bir gün.",
    "def f(x):\n    return x ** 2  # code with    spaces\n",
    "emoji 🚀🙂 and 中文 and العربية",
    "inline <|im_start|>user\nhi<|im_end|> and <think>reasoning</think> tags",
    "",
    " leading space and trailing \n\n",
]

# ---------------- chat template (pitfall 16) ----------------

TOOLS = [{
    "type": "function",
    "function": {
        "name": "get_weather",
        "description": "Get the weather <for> a city & country",
        "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]},
    },
}]

CASES = {
    "user_thinking_on": dict(messages=[{"role": "user", "content": "Merhaba, nasılsın?"}]),
    "user_thinking_off": dict(messages=[{"role": "user", "content": "Merhaba, nasılsın?"}], enable_thinking=False),
    "system_multi_turn": dict(messages=[
        {"role": "system", "content": "You are a helpful assistant."},
        {"role": "user", "content": "2+2?"},
        {"role": "assistant", "content": "<think>\nsimple sum\n</think>\n\n4"},
        {"role": "user", "content": "Ya 3+3?"},
    ]),
    "no_generation_prompt": dict(messages=[
        {"role": "user", "content": "Hi"},
        {"role": "assistant", "content": "Hello!"},
    ], add_generation_prompt=False),
    "tools": dict(messages=[
        {"role": "system", "content": "Be brief."},
        {"role": "user", "content": "İzmir'de hava nasıl?"},
        {"role": "assistant", "content": "", "tool_calls": [
            {"type": "function", "function": {"name": "get_weather", "arguments": {"city": "İzmir"}}}]},
        {"role": "tool", "content": '{"temp_c": 24}'},
    ], tools=TOOLS),
}


@pytest.mark.parametrize("case", CASES)
def test_chat_template_identical_to_hf(ours, hf, case):
    kw = dict(CASES[case])
    messages = kw.pop("messages")
    add_gen = kw.pop("add_generation_prompt", True)
    a = ours.apply_chat_template(messages, add_generation_prompt=add_gen, **kw)
    b = hf.apply_chat_template(messages, tokenize=False, add_generation_prompt=add_gen, **kw)
    assert a == b
    assert ours.encode(a) == hf(b)["input_ids"]


def test_thinking_off_prefills_empty_think(ours):
    msgs = CASES["user_thinking_on"]["messages"]
    on = ours.apply_chat_template(msgs)
    off = ours.apply_chat_template(msgs, enable_thinking=False)
    assert on.endswith("<|im_start|>assistant\n")
    assert off == on + "<think>\n\n</think>\n\n"


# ---------------- encode / decode ----------------

@pytest.mark.parametrize("text", TEXTS)
def test_encode_decode_identical_to_hf(ours, hf, text):
    ids = ours.encode(text)
    assert ids == hf(text)["input_ids"]
    assert ours.decode(ids) == hf.decode(ids)
    assert ours.decode(ids, skip_special_tokens=True) == hf.decode(ids, skip_special_tokens=True)


@pytest.mark.parametrize("token,expected_id", [
    ("<|endoftext|>", 151643), ("<|im_start|>", 151644), ("<|im_end|>", 151645),
    ("<tool_call>", 151657), ("<think>", 151667), ("</think>", 151668),
])
def test_special_tokens_are_single_ids(ours, token, expected_id):
    # Pitfall 17: a special token must never be split into BPE pieces.
    assert ours.encode(token) == [expected_id]
    assert ours.encode(f"a{token}b")[1] == expected_id


def test_no_bos_added(ours):
    # Pitfall 18: Qwen3 has no BOS; the first id is the text's own first token.
    for text in ["Hello", "Merhaba"]:
        ids = ours.encode(text)
        assert 151643 not in ids
        assert ours.decode(ids[:1]) == text[: len(ours.decode(ids[:1]))]


def test_eos_ids_from_generation_config(ours):
    # Pitfall 19: both <|im_end|> and <|endoftext|>.
    assert ours.eos_token_ids == {151645, 151643}


@pytest.mark.parametrize("text", [
    "Çalışkan öğrenciler ışığı söndürmeden uyudu. İĞNE, ığdır, Şişli, Göç, Üsküdar.",
    "Pijamalı hasta yağız şoföre çabucak güvendi.",
])
def test_turkish_round_trip(ours, text):
    # Pitfall 20
    assert unicodedata.is_normalized("NFC", text)
    assert ours.decode(ours.encode(text)) == text


def test_nfc_normalization_is_applied(ours):
    # tokenizer.json normalizes to NFC: "s" + combining cedilla comes back as one "ş".
    decomposed = unicodedata.normalize("NFD", "şiş")
    assert decomposed != "şiş"
    assert ours.decode(ours.encode(decomposed)) == "şiş"
