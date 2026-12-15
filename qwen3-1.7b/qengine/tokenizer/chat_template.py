"""Render the model's own Jinja chat template, the same way HF transformers does.

A chat template turns a list of messages into the exact text the model was trained on:

    [{"role": "user", "content": "Hi"}]
        ->  "<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n"

We do not hand-write that format: the template ships with the model (tokenizer_config.json),
so new features (thinking, tools) work exactly as the model authors intended. The Jinja
environment below mirrors transformers' `_cached_compile_jinja_template`; any difference in
these settings (e.g. trim_blocks) changes whitespace and therefore the tokens.
"""

from __future__ import annotations

import json
from datetime import datetime
from functools import lru_cache

import jinja2
import jinja2.ext
from jinja2.sandbox import ImmutableSandboxedEnvironment


def _raise_exception(message: str):
    raise jinja2.exceptions.TemplateError(message)


def _tojson(x, ensure_ascii=False, indent=None, separators=None, sort_keys=False):
    # Jinja's built-in tojson escapes HTML characters (<, >, &, ') and HF overrides it; we must
    # too, or tool schemas would render differently. ensure_ascii=False keeps "ş" as "ş".
    return json.dumps(x, ensure_ascii=ensure_ascii, indent=indent, separators=separators, sort_keys=sort_keys)


def _strftime_now(fmt: str) -> str:
    return datetime.now().strftime(fmt)


@lru_cache(maxsize=8)
def compile_template(source: str) -> jinja2.Template:
    # Sandboxed: a template downloaded with a model is untrusted code; the sandbox blocks access
    # to Python internals. trim_blocks/lstrip_blocks remove the newlines and indentation around
    # {% ... %} tags, exactly as HF configures it.
    env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True, extensions=[jinja2.ext.loopcontrols])
    env.filters["tojson"] = _tojson
    env.globals["raise_exception"] = _raise_exception
    env.globals["strftime_now"] = _strftime_now
    return env.from_string(source)


def render_chat(
    template: str,
    messages: list[dict],
    *,
    add_generation_prompt: bool,
    tools: list[dict] | None = None,
    special_tokens: dict[str, str] | None = None,
    **template_kwargs,
) -> str:
    """template_kwargs carries model options such as enable_thinking=False."""
    # Like HF: special-token strings are visible to the template, explicit kwargs win.
    variables = {**(special_tokens or {}), **template_kwargs}
    return compile_template(template).render(
        messages=messages, tools=tools, add_generation_prompt=add_generation_prompt, **variables
    )
