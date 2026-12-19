"""Structured output with XGrammar (phase 4, sub-step 6).

Unit tests (no model): the tokenizer info, the vocabulary padding, the mask kernel, and the
sampler never drawing a masked token on any of its paths.
Engine tests (Qwen3-0.6B, default mode with CUDA graphs): >= 200 generations at temperature 1.0
over 5 JSON schemas and 2 regexes, every one valid (pydantic / re.fullmatch); correct under
preemption; ignore_eos ends at grammar completion.
"""

import gc
import json
import re
from typing import Literal

import pytest
import torch
from pydantic import BaseModel, Field

from qengine.config import EngineConfig
from qengine.engine.llm_engine import LLMEngine
from qengine.model.qwen3 import build_model
from qengine.sampling import Sampler, SamplingParams
from qengine.sampling.structured import GrammarBackend, apply_bitmask
from qengine.tokenizer import Qwen3Tokenizer

M06 = "models/Qwen3-0.6B"
V = 151936
TOK = Qwen3Tokenizer(M06)
REAL_VOCAB = TOK.vocab_size  # 151,669 < V: the rest of lm_head's rows are padding


class Person(BaseModel):
    name: str = Field(max_length=40)
    age: int = Field(ge=0, le=150)
    city: str = Field(max_length=40)


class Product(BaseModel):
    id: int = Field(ge=1, le=99999)
    title: str = Field(max_length=60)
    price: float = Field(ge=0, le=100000)
    tags: list[str] = Field(max_length=4)
    in_stock: bool


class Sentiment(BaseModel):
    sentiment: Literal["positive", "negative", "neutral"]
    confidence: float = Field(ge=0, le=1)


class Item(BaseModel):
    name: str = Field(max_length=30)
    qty: int = Field(ge=1, le=99)


class Order(BaseModel):
    customer: str = Field(max_length=40)
    items: list[Item] = Field(min_length=1, max_length=3)
    total: float = Field(ge=0, le=100000)


class Measurement(BaseModel):
    values: list[int] = Field(max_length=5)
    unit: Literal["cm", "kg", "s"]
    note: str | None = Field(default=None, max_length=40)


SCHEMAS = {
    Person: "Describe a fictional person living in Turkey as JSON.",
    Product: "Invent a product for an online shop and give it as JSON.",
    Sentiment: "Classify the sentiment of: 'Bu film harikaydı, tekrar izlerim!' Answer in JSON.",
    Order: "Create a small coffee shop order as JSON.",
    Measurement: "Give a few length measurements as JSON.",
}
REGEXES = {
    r"\d{4}-(0[1-9]|1[0-2])-(0[1-9]|[12]\d|3[01])": "When was the Republic of Turkey founded? Date only.",
    r"\+90 5\d{2} \d{3} \d{2} \d{2}": "Write an example Turkish mobile phone number.",
}


def _prompt(text):
    return TOK.encode_chat([{"role": "user", "content": text}], enable_thinking=False)


# --- unit tests --------------------------------------------------------------------------


@pytest.fixture(scope="module")
def backend():
    return GrammarBackend(TOK, V)


def test_tokenizer_info_matches_hf_autotokenizer(backend):
    import xgrammar as xgr
    from transformers import AutoTokenizer
    ref = xgr.TokenizerInfo.from_huggingface(AutoTokenizer.from_pretrained(M06), vocab_size=V)
    assert backend.info.decoded_vocab == ref.decoded_vocab
    assert backend.info.vocab_type == ref.vocab_type
    assert sorted(backend.info.stop_token_ids) == sorted(TOK.eos_token_ids)  # both EOS ids


def _bits(bm_row) -> torch.Tensor:
    """Unpack one bitmask row into a bool [V] (bit t of word t // 32)."""
    words = bm_row.to(torch.int64) & 0xFFFFFFFF
    shifts = torch.arange(32)
    return ((words.unsqueeze(1) >> shifts) & 1).bool().flatten()[:V]


def test_padding_ids_are_never_allowed_and_completion_allows_only_eos(backend):
    params = [SamplingParams(json_schema=Person.model_json_schema()), SamplingParams(regex=r"[a-zğüşıöç ]+"),
              SamplingParams(regex=r"ab")]
    ms = [backend.matcher(p) for p in params]
    bm = backend.fill(ms, [0, 1, 2], 3)
    for r in range(3):
        allowed = _bits(bm[r])
        assert allowed.any() and not allowed[REAL_VOCAB:].any()
    assert _bits(bm[1]).sum() > 1000  # guard: a wide mask still excludes the padding
    for t in TOK.encode("ab"):
        assert ms[2].accept_token(t)
    bm = backend.fill(ms[2:], [0], 1)
    assert set(torch.nonzero(_bits(bm[0])).flatten().tolist()) == set(TOK.eos_token_ids)


def test_apply_bitmask_matches_unpacked_reference():
    g = torch.Generator().manual_seed(0)
    R, W = 6, (V + 31) // 32
    bm = torch.randint(-2**31, 2**31 - 1, (R, W), generator=g, dtype=torch.int64).to(torch.int32)
    x = torch.randn(R, V, generator=g).cuda()
    rows = [0, 2, 5]
    got = x.clone()
    apply_bitmask(got, bm.cuda(), rows)
    ref = x.clone()
    for r in rows:
        ref[r, ~_bits(bm[r]).cuda()] = float("-inf")
    assert torch.equal(got, ref)  # including the untouched rows 1, 3, 4


@pytest.mark.parametrize("name,params", [
    ("greedy", SamplingParams()),
    ("temperature_full_path", SamplingParams(temperature=1.5)),
    ("top_k_path", SamplingParams(temperature=1.0, top_k=50, top_p=0.9)),
    ("seeded", SamplingParams(temperature=1.0, seed=3)),
    ("penalties", SamplingParams(temperature=1.0, repetition_penalty=1.3, presence_penalty=1.0)),
])
def test_sampler_never_draws_a_masked_token(name, params):
    """A mask that allows 5 tokens, all of them far from the most likely ones; 64 rows, 200 draws."""
    from types import SimpleNamespace
    R = 64
    torch.manual_seed(1)
    logits = (torch.randn(R, V, device="cuda") * 4).bfloat16()
    allowed = torch.argsort(logits.float(), dim=-1)[:, :5]  # the 5 LEAST likely tokens of each row
    bm = torch.zeros(R, (V + 31) // 32, dtype=torch.int32)
    for r in range(R):
        for t in allowed[r].tolist():
            bm[r, t // 32] |= torch.tensor(1 << (t % 32), dtype=torch.int64).to(torch.int32)
    rows = list(range(0, R, 2))  # half the rows constrained
    s = Sampler(V, "cuda")
    reqs = [SimpleNamespace(request_id=str(i), prompt_len=1, token_ids=[7], eos_token_ids={151645}) for i in range(R)]
    seen = set()
    for step in range(200):
        tok = s(logits, [params] * R, [step] * R, reqs, (bm.cuda(), rows)).cpu()
        for r in rows:
            assert tok[r].item() in set(allowed[r].tolist()), (name, step, r)
        seen.update(tok[rows].tolist())
    if params.temperature > 0:
        assert len(seen) > len(rows)  # guard: more than one allowed token was drawn per row


def test_structured_params_validation():
    with pytest.raises(ValueError):
        SamplingParams(json_schema={"type": "object"}, regex="a")
    with pytest.raises(ValueError):
        SamplingParams(regex="a+", min_tokens=2)
    assert SamplingParams(grammar='root ::= "x"').structured


# --- engine tests ------------------------------------------------------------------------


@pytest.fixture(scope="module")
def engine():
    model, _ = build_model(M06, "cuda", torch.bfloat16, engine=EngineConfig())  # CUDA graphs on
    eng = LLMEngine(model, TOK.eos_token_ids, max_batched_tokens=2048, tokenizer=TOK)
    yield eng, model
    del eng, model
    gc.collect()
    torch.cuda.empty_cache()


def _structured_batch(n_each):
    jobs = []
    for i in range(n_each):
        for m, q in SCHEMAS.items():
            jobs.append(("json", m, q, SamplingParams(max_new_tokens=384, temperature=1.0,
                                                      json_schema=m.model_json_schema())))
        for rx, q in REGEXES.items():
            jobs.append(("regex", rx, q, SamplingParams(max_new_tokens=64, temperature=1.0, regex=rx)))
    return jobs


def _check(jobs, reqs):
    bad = []
    for (kind, spec, _, _), r in zip(jobs, reqs):
        try:
            assert r.finish_reason == "eos", r.finish_reason
            if kind == "json":
                spec.model_validate_json(r.text)
            else:
                assert re.fullmatch(spec, r.text), r.text
        except Exception as e:  # noqa: BLE001 (collect every failure, then report)
            bad.append((kind, getattr(spec, "__name__", spec), r.text, str(e)[:200]))
    return bad


def test_200_generations_at_temperature_1_are_all_valid(engine):
    eng, _ = engine
    jobs = _structured_batch(30)  # 30 x (5 schemas + 2 regexes) = 210
    # Unconstrained requests in the same batch: the mask must not leak into their rows.
    free = [eng.add_request(_prompt("Tell me a joke."), SamplingParams(max_new_tokens=32, temperature=1.0))
            for _ in range(8)]
    reqs = [eng.add_request(_prompt(q), p) for _, _, q, p in jobs]
    while eng.has_unfinished():
        eng.step()
    bad = _check(jobs, reqs)
    assert not bad, f"{len(bad)} of {len(reqs)} invalid: {bad[:3]}"
    assert len(reqs) >= 200
    assert any(not r.text.lstrip().startswith(("{", "+")) for r in free)  # free text stays free
    for kind, spec in (("json", Order), ("regex", list(REGEXES)[1])):
        r = next(r for (k, s, _, _), r in zip(jobs, reqs) if k == kind and s == spec)
        print(f"\n{kind}: {r.text}")
    lens = sorted(len(r.output_ids) for r in reqs)
    print(f"{len(reqs)} valid; output tokens median {lens[len(lens) // 2]}, max {lens[-1]}")


def test_structured_output_survives_preemption(engine):
    """The matcher sees each token once, when it is sampled; recompute after preemption samples
    nothing again, so the grammar state stays right."""
    _, model = engine
    small = LLMEngine(model, TOK.eos_token_ids, num_blocks=1 + 50, max_batched_tokens=512, tokenizer=TOK)
    jobs = _structured_batch(4)
    reqs = small.generate([_prompt(q) for _, _, q, _ in jobs], [p for *_, p in jobs])
    assert small.scheduler.num_preemptions > 0  # guard
    print(f"\n{small.scheduler.num_preemptions} preemptions")
    bad = _check(jobs, reqs)
    del small
    gc.collect()
    assert not bad, bad[:3]


def test_ignore_eos_still_ends_at_grammar_completion(engine):
    eng, _ = engine
    r = eng.generate([_prompt("Pick a sentiment.")], SamplingParams(max_new_tokens=128, ignore_eos=True,
                                                                     json_schema=Sentiment.model_json_schema()))[0]
    Sentiment.model_validate_json(r.text)
    assert r.finish_reason == "eos" and r.output_ids[-1] in TOK.eos_token_ids


def test_ebnf_grammar(engine):
    eng, _ = engine
    g = 'root ::= "Cevap: " ("evet" | "hayır") "."'
    r = eng.generate([_prompt("Ankara Türkiye'nin başkenti mi?")], SamplingParams(grammar=g))[0]
    assert r.text in ("Cevap: evet.", "Cevap: hayır."), r.text
    print(f"\nEBNF: {r.text!r}  JSON check: {json.dumps(r.text, ensure_ascii=False)}")
