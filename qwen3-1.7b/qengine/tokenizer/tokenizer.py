"""Tokenizer: text <-> token ids, chat formatting and stop tokens for Qwen3.

The byte-level BPE itself comes from the HF `tokenizers` library (Rust) loaded from the model's
tokenizer.json: the exact merges the model was trained with. Pipeline of tokenizer.json:

    text --NFC normalize--> --split special tokens--> --bytes->BPE merges--> ids
    ids  --BPE pieces--> --bytes--> --UTF-8 decode--> text

Special tokens such as <|im_start|> are "added tokens": matched as whole strings before BPE, so
each one is exactly one id and can never be split into pieces.
"""

from __future__ import annotations

import json
from pathlib import Path

from tokenizers import Tokenizer

from qengine.tokenizer.chat_template import render_chat


class Qwen3Tokenizer:
    def __init__(self, model_dir: str | Path):
        model_dir = Path(model_dir)
        self._tok = Tokenizer.from_file(str(model_dir / "tokenizer.json"))
        with open(model_dir / "tokenizer_config.json") as f:
            cfg = json.load(f)
        self.chat_template: str = cfg["chat_template"]
        # Qwen3 adds no BOS token (add_bos_token=false, bos_token=null). Checked, not assumed:
        if cfg.get("add_bos_token") or cfg.get("bos_token"):
            raise ValueError("this tokenizer expects a checkpoint without a BOS token")
        self._special_tokens = {k: cfg[k] for k in ("eos_token", "pad_token") if cfg.get(k)}

        # Stop tokens come from generation_config.json, which lists ALL of them:
        # <|im_end|> (151645, end of a chat turn) and <|endoftext|> (151643, end of document).
        # config.json and tokenizer_config.json name only one; stopping on that one alone would
        # let the model run past an <|endoftext|>.
        with open(model_dir / "generation_config.json") as f:
            eos = json.load(f)["eos_token_id"]
        self.eos_token_ids: frozenset[int] = frozenset(eos if isinstance(eos, list) else [eos])

    @property
    def vocab_size(self) -> int:
        return self._tok.get_vocab_size(with_added_tokens=True)

    def token_to_id(self, token: str) -> int | None:
        return self._tok.token_to_id(token)

    def encode(self, text: str) -> list[int]:
        # add_special_tokens=True runs the post-processor like HF's tokenizer(text) does; for
        # Qwen3 it is a plain ByteLevel step that adds nothing (tested: no BOS).
        return self._tok.encode(text, add_special_tokens=True).ids

    def decode(self, ids: list[int], skip_special_tokens: bool = False) -> str:
        return self._tok.decode(ids, skip_special_tokens=skip_special_tokens)

    def apply_chat_template(
        self,
        messages: list[dict],
        *,
        add_generation_prompt: bool = True,
        enable_thinking: bool = True,
        tools: list[dict] | None = None,
    ) -> str:
        """Messages -> prompt text. enable_thinking=False makes the template pre-fill an empty
        <think></think> block, so the model answers directly without reasoning."""
        return render_chat(
            self.chat_template,
            messages,
            add_generation_prompt=add_generation_prompt,
            tools=tools,
            special_tokens=self._special_tokens,
            enable_thinking=enable_thinking,
        )

    def encode_chat(self, messages: list[dict], **kwargs) -> list[int]:
        return self.encode(self.apply_chat_template(messages, **kwargs))
