"""OpenAI-compatible request models and their mapping to SamplingParams (phase 5, sub-step 3).

Requests are validated with pydantic (types, ranges); responses are plain dicts serialized
with msgspec's JSON encoder (no validation needed for what we produce, and it is fast).

Parameters, in three groups:
- OpenAI: model, messages / prompt, max_tokens / max_completion_tokens, temperature, top_p, n,
  stop, seed, presence_penalty, frequency_penalty, logprobs / top_logprobs, response_format,
  stream, stream_options.
- vLLM-style extensions (sent with the client's extra_body): top_k, min_p, repetition_penalty,
  min_tokens, ignore_eos, stop_token_ids, skip_special_tokens, include_stop_str_in_output,
  chat_template_kwargs (enable_thinking), structured_outputs (json / regex / grammar).
- Not supported, refused with 400 instead of being silently ignored: logit_bias, echo,
  best_of > 1 and suffix.

Defaults: a parameter the request leaves out takes the model's generation_config.json value
(Qwen3: temperature 0.6, top_p 0.95, top_k 20), as vLLM does with --generation-config auto. A
request that sets temperature=0 gets greedy decoding.
"""

from __future__ import annotations

import json
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from qengine.sampling.params import SamplingParams
from qengine.server.reasoning import reasoning_structural_tag
from qengine.server.tools import check_tools, tool_format

MAX_TOP_LOGPROBS = 20


class OpenAIBaseModel(BaseModel):
    # Unknown fields are kept (OpenAI clients send things like "user", "store", "metadata");
    # the server logs them so that a misspelled parameter is visible.
    model_config = ConfigDict(extra="allow")


class StreamOptions(OpenAIBaseModel):
    include_usage: bool = False


class JsonSchemaFormat(OpenAIBaseModel):
    name: str = "schema"
    schema_: dict[str, Any] | None = Field(default=None, alias="schema")
    strict: bool | None = None


class ResponseFormat(OpenAIBaseModel):
    type: Literal["text", "json_object", "json_schema"]
    json_schema: JsonSchemaFormat | None = None


class StructuredOutputs(OpenAIBaseModel):
    json_: dict | str | None = Field(default=None, alias="json")
    regex: str | None = None
    grammar: str | None = None


class _SamplingFields(OpenAIBaseModel):
    model: str
    max_tokens: int | None = Field(default=None, ge=1)
    temperature: float | None = Field(default=None, ge=0.0, le=2.0)
    top_p: float | None = Field(default=None, gt=0.0, le=1.0)
    n: int = Field(default=1, ge=1, le=16)
    stop: str | list[str] | None = None
    seed: int | None = Field(default=None, ge=0, lt=2**64)
    presence_penalty: float | None = Field(default=None, ge=-2.0, le=2.0)
    frequency_penalty: float | None = Field(default=None, ge=-2.0, le=2.0)
    response_format: ResponseFormat | None = None
    stream: bool = False
    stream_options: StreamOptions | None = None
    logit_bias: dict[str, float] | None = None
    # vLLM-style extensions
    top_k: int | None = Field(default=None, ge=-1)
    min_p: float | None = Field(default=None, ge=0.0, le=1.0)
    repetition_penalty: float | None = Field(default=None, gt=0.0)
    min_tokens: int = Field(default=0, ge=0)
    ignore_eos: bool = False
    stop_token_ids: list[int] | None = None
    skip_special_tokens: bool = True
    include_stop_str_in_output: bool = False
    structured_outputs: StructuredOutputs | None = None

    @model_validator(mode="after")
    def _refuse_unsupported(self):
        if self.logit_bias:
            raise ValueError("logit_bias is not supported")
        if self.stream_options is not None and not self.stream:
            raise ValueError("stream_options is only allowed with stream=true")
        return self


class ChatMessage(OpenAIBaseModel):
    role: Literal["system", "user", "assistant", "tool", "developer"]
    content: str | list[dict[str, Any]] | None = None


class ChatCompletionRequest(_SamplingFields):
    messages: list[ChatMessage] = Field(min_length=1)
    max_completion_tokens: int | None = Field(default=None, ge=1)
    logprobs: bool = False
    top_logprobs: int | None = Field(default=None, ge=0, le=MAX_TOP_LOGPROBS)
    tools: list[dict[str, Any]] | None = None
    tool_choice: Any = None
    parallel_tool_calls: bool | None = None
    chat_template_kwargs: dict[str, Any] | None = None
    include_reasoning: bool = True  # vLLM extension: False drops the reasoning from the response

    @model_validator(mode="after")
    def _check_chat(self):
        if self.top_logprobs is not None and not self.logprobs:
            raise ValueError("top_logprobs needs logprobs=true")
        _, choice = check_tools(self.tools, self.tool_choice, self.parallel_tool_calls)
        if choice != "none" and (self.response_format is not None or self.structured_outputs is not None):
            # Both are grammars over the same answer; combining them is not supported (yet).
            raise ValueError("response_format / structured_outputs cannot be combined with tools "
                             '(use tool_choice "none" or drop the format)')
        return self

    def active_tools(self) -> tuple[list[dict], str]:
        """(tools to show the model, normalized tool_choice). With "none" the model sees no tools."""
        tools, choice = check_tools(self.tools, self.tool_choice, self.parallel_tool_calls)
        return (tools if choice != "none" else []), choice


class CompletionRequest(_SamplingFields):
    prompt: str | list[int]
    logprobs: int | None = Field(default=None, ge=0, le=MAX_TOP_LOGPROBS)
    echo: bool = False
    best_of: int | None = None
    suffix: str | None = None

    @model_validator(mode="after")
    def _check_completion(self):
        if self.echo:
            raise ValueError("echo is not supported")
        if self.best_of not in (None, 1):
            raise ValueError("best_of is not supported")
        if self.suffix:
            raise ValueError("suffix is not supported")
        if isinstance(self.prompt, list) and not self.prompt:
            raise ValueError("empty prompt")
        return self


def message_dicts(messages: list[ChatMessage]) -> list[dict]:
    """Pydantic messages -> what the chat template expects. Content given as a list of parts is
    joined (text parts only: this is a text model)."""
    out = []
    for m in messages:
        d = m.model_dump(exclude_none=True)
        if isinstance(m.content, list):
            parts = []
            for p in m.content:
                if p.get("type") != "text":
                    raise ValueError(f"unsupported content part type {p.get('type')!r} (text only)")
                parts.append(p.get("text", ""))
            d["content"] = "".join(parts)
        if m.role == "developer":  # OpenAI's newer name for the system role
            d["role"] = "system"
        out.append(d)
    return out


def to_sampling_params(req: ChatCompletionRequest | CompletionRequest, defaults: dict, prompt_len: int,
                       max_model_len: int, num_logprobs: int | None,
                       reasoning_state: str = "closed") -> SamplingParams:
    """Map the request to SamplingParams. Raises ValueError for an invalid combination.

    reasoning_state (chat with a reasoning parser, see qengine/server/reasoning.py): unless it is
    "closed", the model may think first, so a response format must constrain only the answer
    after "</think>": it becomes a structural tag (free reasoning, then the format). Constraining
    the whole output would forbid the model from thinking at all."""
    max_tokens = getattr(req, "max_completion_tokens", None) or req.max_tokens
    room = max_model_len - prompt_len
    if max_tokens is None:
        max_tokens = room  # OpenAI semantics: until the context is full (or a stop condition)
    elif max_tokens > room:
        raise ValueError(f"this model's maximum context length is {max_model_len} tokens; the prompt "
                         f"has {prompt_len} and max_tokens is {max_tokens}")

    def pick(name, fallback):
        v = getattr(req, name)
        return v if v is not None else defaults.get(name, fallback)

    top_k = pick("top_k", 0)
    json_schema = regex = grammar = None
    rf = req.response_format
    if rf is not None and rf.type == "json_object":
        json_schema = {"type": "object"}  # any JSON object
    elif rf is not None and rf.type == "json_schema":
        if rf.json_schema is None or rf.json_schema.schema_ is None:
            raise ValueError("response_format json_schema needs a schema")
        json_schema = rf.json_schema.schema_
    so = req.structured_outputs
    if so is not None:
        if json_schema is not None:
            raise ValueError("use either response_format or structured_outputs, not both")
        json_schema, regex, grammar = so.json_, so.regex, so.grammar
        if isinstance(json_schema, str):
            json_schema = json.loads(json_schema)
    structural_tag = None
    tools, choice = req.active_tools() if isinstance(req, ChatCompletionRequest) else ([], "none")
    if tools:
        # Tool calls are enforced by a grammar (see qengine/server/tools.py); with thinking on,
        # the reasoning part comes first, as for a response format.
        fmt = tool_format(tools, choice, req.parallel_tool_calls)
        structural_tag = (reasoning_structural_tag(fmt, reasoning_state) if reasoning_state != "closed"
                          else {"type": "structural_tag", "format": fmt})
    elif reasoning_state != "closed" and (json_schema is not None or regex is not None or grammar is not None):
        if json_schema is not None:
            fmt = {"type": "json_schema", "json_schema": json_schema}
        elif regex is not None:
            fmt = {"type": "regex", "pattern": regex}
        else:
            fmt = {"type": "grammar", "grammar": grammar}
        structural_tag = reasoning_structural_tag(fmt, reasoning_state)
        json_schema = regex = grammar = None
    return SamplingParams(
        max_new_tokens=max_tokens,
        ignore_eos=req.ignore_eos,
        temperature=pick("temperature", 1.0),
        top_k=0 if top_k == -1 else top_k,
        top_p=pick("top_p", 1.0),
        min_p=pick("min_p", 0.0),
        seed=req.seed,
        repetition_penalty=pick("repetition_penalty", 1.0),
        frequency_penalty=pick("frequency_penalty", 0.0),
        presence_penalty=pick("presence_penalty", 0.0),
        min_tokens=req.min_tokens,
        stop=[req.stop] if isinstance(req.stop, str) else list(req.stop or []),
        include_stop_str_in_output=req.include_stop_str_in_output,
        stop_token_ids=list(req.stop_token_ids or []),
        skip_special_tokens=req.skip_special_tokens,
        json_schema=json_schema, regex=regex, grammar=grammar, structural_tag=structural_tag,
        logprobs=num_logprobs,
    )
