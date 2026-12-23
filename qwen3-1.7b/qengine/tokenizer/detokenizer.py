"""Incremental detokenization and stop strings (phase 4, sub-step 5).

Tokens arrive one at a time; text has to go out one piece at a time, and two things make that
harder than calling decode() on each token.

1. A character can span tokens. Qwen3's tokenizer is byte-level: a token is a run of BYTES, and
   one UTF-8 character can be split between two tokens (the flag 🇹🇷 is 8 bytes over 3 tokens).
   Decoding the first token alone gives "�" (U+FFFD, the replacement character "�").
   tokenizers' DecodeStream keeps such tokens until the character is complete and returns None
   meanwhile:

       ids:    ...  129607   18086   72      ...
       step:   ...  None     None    " 🌸"   ...   (bytes kept until the character completes)

   The algorithm behind it (vLLM V0 and TGI, in Python; tests/test_detokenizer.py has it as the
   reference): decode a small window [prefix_offset, all) and the part [prefix_offset,
   read_offset) already emitted; if the window is longer and does not end in U+FFFD, emit the
   difference and slide both offsets forward. DecodeStream is that algorithm in Rust.

   No prompt context is needed. The ByteLevel decoder maps tokens to bytes independently of
   their neighbours, so decode(prompt + output) == decode(prompt) + decode(output) whenever the
   prompt ends on a character boundary, which a tokenized prompt does. SentencePiece tokenizers,
   which drop a leading space, would need the prompt's last tokens as context; vLLM primes the
   stream for them.

2. Stop strings can span tokens. "</answer>" may arrive as "</", "answer", ">". After every new
   piece we search the text only where a match could END in the new piece: the new characters
   plus the len(stop) - 1 characters before them. That is O(new + stop) per token, not
   O(text). On a match, the text is cut before the stop string (or after it, with
   include_stop_str_in_output) and the request finishes with reason "stop".

   Streaming must never show text that a later token turns out to cut away. The last
   max(len(stop)) - 1 characters could be the start of a stop string, so they are held back
   until more text arrives or the request finishes (vLLM's stop_buffer_length). With
   include_stop_str_in_output nothing is cut before the end of a stop string, so nothing is
   held back.

Two users: the in-process LLMEngine runs it after each step (offline mode), and since phase 5
the API process runs it on the engine core's token stream (qengine/engine/async_llm.py, the
vLLM V1 split), aborting the engine request when a stop string matches.
"""

from __future__ import annotations

from tokenizers.decoders import DecodeStream


class IncrementalDetokenizer:
    def __init__(self, tokenizer, params):
        self._tok = tokenizer._tok if hasattr(tokenizer, "_tok") else tokenizer  # the Rust Tokenizer
        self._stream = DecodeStream(skip_special_tokens=params.skip_special_tokens)
        self.stop = list(params.stop)
        self.include_stop = params.include_stop_str_in_output
        self.min_tokens = params.min_tokens
        self.text = ""             # everything decoded so far (cut at a stop string)
        self.num_tokens = 0        # output tokens fed in
        self._sent = 0             # characters of self.text already handed to the streaming caller
        self._hold = 0 if self.include_stop or not self.stop else max(map(len, self.stop)) - 1

    def update(self, token_id: int, stop_terminated: bool = False) -> str | None:
        """Feed one output token. stop_terminated: the request ends on this token because it is
        EOS or in stop_token_ids; then the token's own text is left out (unless
        include_stop_str_in_output), as in vLLM. Returns the stop string that matched, if any."""
        self.num_tokens += 1
        if stop_terminated and not self.include_stop:
            return None
        chunk = self._stream.step(self._tok, token_id)
        if not chunk:
            return None
        self.text += chunk
        # Stop strings cannot end the request before min_tokens tokens exist (EOS cannot either).
        if not self.stop or self.num_tokens < self.min_tokens:
            return None
        best, best_at = None, len(self.text)
        for s in self.stop:
            # A match that ends inside the new chunk starts at or after this position.
            at = self.text.find(s, max(0, len(self.text) - len(chunk) - len(s) + 1))
            if at != -1 and at < best_at:  # the earliest match wins; ties: the first listed
                best, best_at = s, at
        if best is not None:
            self.text = self.text[:best_at + (len(best) if self.include_stop else 0)]
        return best

    def next_chunk(self, finished: bool) -> str:
        """Streaming: the text not handed out yet, minus the held-back tail while unfinished."""
        end = len(self.text) if finished else max(self._sent, len(self.text) - self._hold)
        out = self.text[self._sent:end]
        self._sent = end
        return out
