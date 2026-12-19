"""Incremental detokenization and stop strings (phase 4, sub-step 5). Tokenizer only, no GPU.

Two tokenizations of each text:
  natural     tokenizer.encode(text)
  byte-split  one token per UTF-8 byte (Qwen3's vocab has a token for each of the 256 bytes),
              so every multi-byte character (ş, İ, 🌸, 🇹🇷) is split over several tokens: the
              worst case for a streaming decoder.
"""

import pytest

from qengine.sampling import SamplingParams
from qengine.tokenizer import Qwen3Tokenizer
from qengine.tokenizer.detokenizer import IncrementalDetokenizer

TOK = Qwen3Tokenizer("models/Qwen3-0.6B")
TEXTS = [
    "Işığın ötesinde şu çiçek güzel; İstanbul'da ĞÜŞİÖÇ ğüşıöç.",
    "Emoji: 🌸🇹🇷👩‍💻 and 中文字符 mixed with Türkçe.",
    "Satır 1\n\nSatır 2 — «tırnak» ve ‘alıntı’ … €100.",
]


def _byte_unicode() -> dict[int, str]:
    """GPT-2's byte -> printable-character table that byte-level BPE vocabularies use."""
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {b: chr(c) for b, c in zip(bs, cs)}


BYTE_TOKEN = {b: TOK.token_to_id(c) for b, c in _byte_unicode().items()}


def byte_split(text: str) -> list[int]:
    return [BYTE_TOKEN[b] for b in text.encode("utf-8")]


def stream(ids, params=None, stop_at_match=True):
    """Feed ids one by one, collect streamed chunks. Returns (detok, chunks, tokens fed, stop)."""
    d = IncrementalDetokenizer(TOK, params or SamplingParams())
    chunks, stop, n = [], None, 0
    for t in ids:
        n += 1
        stop = d.update(t)
        if stop is not None and stop_at_match:
            break
        chunks.append(d.next_chunk(finished=False))
    chunks.append(d.next_chunk(finished=True))
    return d, chunks, n, stop


def reference_offsets(ids):
    """vLLM V0 / TGI incremental decoding with prefix and read offsets, as cumulative texts."""
    out, text, prefix, read = [], "", 0, 0
    for n in range(1, len(ids) + 1):
        prefix_text = TOK.decode(ids[prefix:read], skip_special_tokens=True)
        new_text = TOK.decode(ids[prefix:n], skip_special_tokens=True)
        if len(new_text) > len(prefix_text) and not new_text.endswith("�"):
            text += new_text[len(prefix_text):]
            prefix, read = read, n
        out.append(text)
    return out


def test_byte_tokens_exist():
    assert all(v is not None for v in BYTE_TOKEN.values()) and len(set(BYTE_TOKEN.values())) == 256
    assert TOK.decode(byte_split(TEXTS[0])) == TEXTS[0]


@pytest.mark.parametrize("split", ["natural", "byte"])
@pytest.mark.parametrize("text", TEXTS)
def test_streamed_chunks_join_to_the_full_text(text, split):
    ids = TOK.encode(text) if split == "natural" else byte_split(text)
    d, chunks, _, _ = stream(ids)
    assert "".join(chunks) == d.text == TOK.decode(ids, skip_special_tokens=True) == text
    assert not any("�" in c for c in chunks)
    if split == "byte":
        assert any(c == "" for c in chunks[:-1])  # guard: partial characters really were held
    # No prompt context is needed: the prompt's text plus the streamed text is the whole text.
    prompt = TOK.encode_chat([{"role": "user", "content": "Merhaba"}], enable_thinking=False)
    assert TOK.decode(prompt + ids) == TOK.decode(prompt) + "".join(chunks)


@pytest.mark.parametrize("split", ["natural", "byte"])
@pytest.mark.parametrize("text", TEXTS)
def test_decode_stream_matches_reference_offsets(text, split):
    ids = TOK.encode(text) if split == "natural" else byte_split(text)
    d = IncrementalDetokenizer(TOK, SamplingParams())
    ours = []
    for t in ids:
        d.update(t)
        ours.append(d.text)
    assert ours == reference_offsets(ids)  # same text after every single token


STOPS = ["</answer>", "\n\n", "ğüş", "🇹🇷", "END"]
A, B = "Cevap: kırk iki, tamam", " sonra gelen metin"


@pytest.mark.parametrize("include", [False, True])
@pytest.mark.parametrize("stop", STOPS)
def test_stop_string_split_at_every_boundary(stop, include):
    """The stop string is cut at every character position (and every byte, byte-split), the
    pieces tokenized separately: found every time, text after it never shown."""
    want = A + (stop if include else "")
    cases = [TOK.encode(A + stop[:k]) + TOK.encode(stop[k:] + B) for k in range(1, len(stop))]
    cases += [TOK.encode(A + stop + B), TOK.encode(A) + byte_split(stop) + TOK.encode(B)]
    for ids in cases:
        assert TOK.decode(ids) == A + stop + B
        params = SamplingParams(stop=["nope", stop], include_stop_str_in_output=include)
        d, chunks, n, got = stream(ids, params)
        assert got == stop
        assert d.text == "".join(chunks) == want, (ids, chunks)
        # It stops on the token that completes the stop string, not later.
        first = next(i for i in range(1, len(ids) + 1) if stop in TOK.decode(ids[:i]))
        assert n == first
        # Streaming never showed a character that was then cut away.
        shown = ""
        for c in chunks:
            shown += c
            assert want.startswith(shown)


def test_hold_back_only_while_a_stop_could_still_match():
    ids = TOK.encode("abc def ghi")
    _, chunks, _, _ = stream(ids, SamplingParams(stop=["#####"]))
    assert chunks[-1] != "" and "".join(chunks) == "abc def ghi"  # the tail came at the end
    _, chunks, _, _ = stream(ids, SamplingParams(stop=["#####"], include_stop_str_in_output=True))
    assert chunks[-1] == ""  # nothing held back: nothing can be cut before a stop's end


def test_earliest_stop_wins_and_cut_inside_one_token():
    d, _, _, got = stream(TOK.encode(A + " X Y" + B), SamplingParams(stop=["Y", "X"]))
    assert got == "X" and d.text == A + " "
    # A stop string in the middle of a single token: the token's tail is cut too.
    tid = TOK.encode(" Hello")
    assert len(tid) == 1
    d, _, _, got = stream(tid, SamplingParams(stop=["ell"]))
    assert got == "ell" and d.text == " H"
    # Two stop strings in the same chunk: the earliest position wins, not the first listed.
    d, _, _, got = stream(tid, SamplingParams(stop=["lo", "He"]))
    assert got == "He" and d.text == " "


def test_min_tokens_delays_stop_strings():
    ids = TOK.encode("x\n\ny\n\nz w v")
    _, _, n0, got = stream(ids, SamplingParams(stop=["\n\n"]))
    _, _, n1, got1 = stream(ids, SamplingParams(stop=["\n\n"], min_tokens=n0 + 1, max_new_tokens=64))
    assert got == got1 == "\n\n" and n1 > n0


def test_stop_terminated_token_leaves_no_text():
    d = IncrementalDetokenizer(TOK, SamplingParams(skip_special_tokens=False))
    ids = TOK.encode("Tamam")
    for t in ids:
        d.update(t)
    d.update(TOK.token_to_id("<|im_end|>"), stop_terminated=True)
    assert d.text == "Tamam" and d.num_tokens == len(ids) + 1  # counted, not decoded
    d = IncrementalDetokenizer(TOK, SamplingParams(skip_special_tokens=False, include_stop_str_in_output=True))
    d.update(TOK.token_to_id("<|im_end|>"), stop_terminated=True)
    assert d.text == "<|im_end|>"


@pytest.mark.parametrize("bad", [dict(stop=[""]), dict(stop=[3]), dict(stop_token_ids=[-1]), dict(stop_token_ids=[1.0])])
def test_stop_params_validation(bad):
    with pytest.raises(ValueError):
        SamplingParams(**bad)
    assert SamplingParams(stop="x").stop == ["x"]
