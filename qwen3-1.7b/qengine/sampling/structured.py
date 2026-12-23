"""Structured output with XGrammar (phase 4, sub-step 6).

A request can require its output to match a JSON schema, a regex or an EBNF grammar. Before
every token we ask "which tokens can come next without breaking the grammar?" and set the
others' logits to -inf, so the sampler can only pick legal tokens:

    grammar text --compile (once, cached)--> CompiledGrammar
    per request:   GrammarMatcher (a pushdown automaton: where in the grammar are we?)
    per step:      matcher.fill -> bitmask [R, ceil(V / 32)] int32, bit t = "token t allowed"
                   logits[row, t] = -inf where the bit is 0          (on the GPU)
                   sample, then matcher.accept_token(sampled token)

Why XGrammar (vLLM, SGLang and TensorRT-LLM's default): it splits the vocabulary at compile
time into tokens whose legality depends only on the grammar position ("context-independent",
the vast majority, precomputed per position) and the few that need the parser stack checked
at run time. A fill then costs tens of microseconds instead of testing 151,936 tokens.

The fill runs on the CPU while the GPU runs the forward pass: the engine launches the forward
(asynchronous), fills the bitmasks of this step's grammar rows, and only then waits for the
logits. The mask is for the token this forward pass will produce, and it depends only on the
tokens already accepted (all known on the host before the step starts), so the CPU and the GPU
never wait on each other.

    CPU:  schedule | launch forward | fill bitmasks |           wait | apply, sample | accept
    GPU:           |      forward ===================================| mask, sample  |

Vocabulary padding: the model's lm_head has 151,936 rows, the tokenizer 151,669 tokens. The
bitmask is allocated for the model's size, and ids that are not real tokens never get a bit,
so they are masked on every grammar row (tested).
"""

from __future__ import annotations

import json

import torch
import xgrammar as xgr
from transformers import PreTrainedTokenizerFast


class GrammarBackend:
    def __init__(self, tokenizer, vocab_size: int, max_rows: int = 64):
        # TokenizerInfo needs a HF tokenizer object; wrapping our tokenizers.Tokenizer gives the
        # same decoded vocabulary as AutoTokenizer (tested). Stop tokens: ALL of Qwen3's EOS ids
        # (generation_config.json), not just the tokenizer's eos_token: after the grammar is
        # complete, these are the only legal tokens.
        fast = PreTrainedTokenizerFast(tokenizer_object=tokenizer._tok)
        self.info = xgr.TokenizerInfo.from_huggingface(fast, vocab_size=vocab_size,
                                                        stop_token_ids=sorted(tokenizer.eos_token_ids))
        self.vocab_size = vocab_size
        # The compiler caches compiled grammars by their text: a schema sent by many requests is
        # compiled once (8.9 ms the first time for a 2-field schema, 0.01 ms after; measured).
        self.compiler = xgr.GrammarCompiler(self.info, max_threads=8, cache_enabled=True)
        # One thread: at R = 64 the fill takes ~45 µs single-threaded and 120 µs with 4 threads
        # (thread start-up costs more than the work; measured).
        self._batch = xgr.BatchGrammarMatcher(1)
        self._alloc(max_rows)

    def _alloc(self, rows: int):
        # Pinned, so the copy to the GPU is asynchronous. Reused every step: the previous step's
        # copy finished before its tokens reached the host, which is before this fill.
        self.bitmask = torch.empty(rows, xgr.get_bitmask_shape(1, self.vocab_size)[1], dtype=torch.int32,
                                   pin_memory=True)

    def matcher(self, params) -> xgr.GrammarMatcher | None:
        try:
            if params.json_schema is not None:
                kind = "JSON schema"
                schema = params.json_schema if isinstance(params.json_schema, str) else json.dumps(params.json_schema)
                g = self.compiler.compile_json_schema(schema, any_whitespace=False)
            elif params.regex is not None:
                kind = "regex"
                g = self.compiler.compile_regex(params.regex)
            elif params.grammar is not None:
                kind = "grammar"
                g = self.compiler.compile_grammar(params.grammar)
            elif params.structural_tag is not None:
                st = params.structural_tag
                st = json.loads(st) if isinstance(st, str) else st
                # Name the error after what the user sent: a response format wrapped into a
                # reasoning tag by the server is still "a regex" to them.
                inner = _format_kinds(st)
                kind = inner.pop() if len(inner) == 1 else "structural tag"
                g = self.compiler.compile_structural_tag(json.dumps(_compact_json_formats(st)))
            else:
                return None
        except RuntimeError as e:
            # XGrammar reports a bad regex / schema / EBNF as RuntimeError("[time] file.cc:N:
            # message"). It is the caller's mistake, so it becomes a ValueError (HTTP 400) with
            # the message part only. Found in phase 5: before this, one bad regex killed the
            # engine core, i.e. the server for every user.
            msg = str(e).strip().splitlines()[0]
            msg = msg.split(": ", 1)[1] if msg.startswith("[") and ": " in msg else msg
            raise ValueError(f"invalid {kind}: {msg}") from None
        return xgr.GrammarMatcher(g)

    def fill(self, matchers: list, rows: list[int], num_rows: int) -> torch.Tensor:
        """Bitmask rows for the given matchers at the given batch positions. Returns the pinned
        [num_rows, W] buffer; only the listed rows are meaningful (apply with indices=rows)."""
        if num_rows > self.bitmask.shape[0]:
            self._alloc(max(num_rows, 2 * self.bitmask.shape[0]))
        bm = self.bitmask[:num_rows]
        self._batch.batch_fill_next_token_bitmask(matchers, bm, indices=rows)
        return bm


_KIND = {"regex": "regex", "grammar": "grammar", "json_schema": "JSON schema"}


def _format_kinds(node) -> set[str]:
    if isinstance(node, dict):
        out = {_KIND[node["type"]]} if node.get("type") in _KIND else set()
        for v in node.values():
            out |= _format_kinds(v)
        return out
    if isinstance(node, list):
        return set().union(*map(_format_kinds, node)) if node else set()
    return set()


def _compact_json_formats(node):
    """Replace every {"type": "json_schema"} part of a structural tag with the grammar of the
    same schema in compact layout (any_whitespace=False), the rule plain json_schema requests
    use (see matcher). A structural tag's own json_schema format allows any amount of whitespace,
    and a sampled model can fall into a whitespace loop inside the JSON ("\\n  \\t\\t\\t" until
    max_tokens: seen with Qwen3-0.6B at T=0.6 in phase 5). The conversion happens here, in the
    engine core, because the API process does not load XGrammar."""
    if isinstance(node, dict):
        if node.get("type") == "json_schema" and "json_schema" in node and node.get("style", "json") == "json":
            schema = node["json_schema"]
            ebnf = str(xgr.Grammar.from_json_schema(schema if isinstance(schema, str) else json.dumps(schema),
                                                    any_whitespace=False))
            return {"type": "grammar", "grammar": ebnf}
        return {k: _compact_json_formats(v) for k, v in node.items()}
    if isinstance(node, list):
        return [_compact_json_formats(v) for v in node]
    return node


def apply_bitmask(logits: torch.Tensor, bitmask: torch.Tensor, rows: list[int]) -> None:
    """logits[r, t] = -inf where bit t of bitmask[r] is 0, for r in rows (in place, GPU).
    XGrammar's Triton kernel: its CUDA backend is JIT-built through torch's C++ extension
    builder, which fails here; the Triton one runs on sm_120 (tested)."""
    xgr.apply_token_bitmask_inplace(logits, bitmask, indices=rows, backend="triton")
