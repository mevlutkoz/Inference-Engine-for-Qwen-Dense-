"""The sampler inside the engine loop (phase 4, sub-step 1).

Runs Qwen3-0.6B in batch-invariant mode, where a request's logits are bit-identical whatever
else is in the batch (phase 3). So any difference below comes from the sampler and not from
batch numerics:
  * greedy requests that share every step with sampling requests produce exactly the tokens
    they produce alone (the sampler's greedy rows are untouched by their neighbours);
  * the same torch seed and the same batch give the same sampled outputs;
  * sampling requests really sample (their output differs from greedy) and stay in the vocab;
  * seeded requests (sub-step 2) give bit-identical outputs alone, all together with chunked
    prefill, and under preemption with recompute in a pool too small for all of them.
"""

import gc

import pytest
import torch

from qengine.config import EngineConfig
from qengine.engine.llm_engine import LLMEngine
from qengine.model.qwen3 import build_model
from qengine.sampling import SamplingParams
from qengine.tokenizer import Qwen3Tokenizer
from test_engine import _prompts

M06 = "models/Qwen3-0.6B"
NEW = 32
GREEDY = ["chat_short", "math", "haiku", "one_token"]
SAMPLED = ["rope", "list", "chat_thinking", "long_doc"]
HOT = SamplingParams(max_new_tokens=NEW, ignore_eos=True, temperature=1.0, top_p=0.9)
COLD = SamplingParams(max_new_tokens=NEW, ignore_eos=True)


@pytest.fixture(scope="module")
def setup():
    tok = Qwen3Tokenizer(M06)
    model, _ = build_model(M06, "cuda", torch.bfloat16, engine=EngineConfig(batch_invariant=True))
    # Token budget 256: the long prompt is prefilled in chunks next to decoding requests, so
    # steps mix rows that sample with rows that do not (mid-prompt chunks).
    eng = LLMEngine(model, tok.eos_token_ids, num_blocks=300, max_batched_tokens=256,
                    enable_prefix_caching=False)
    yield tok, eng, _prompts(tok), model
    del eng, model
    gc.collect()
    torch.cuda.empty_cache()


def _mixed_run(eng, prompts, seed):
    torch.manual_seed(seed)
    names = GREEDY + SAMPLED
    reqs = eng.generate([prompts[n] for n in names], [COLD] * len(GREEDY) + [HOT] * len(SAMPLED))
    return {n: r.output_ids for n, r in zip(names, reqs)}


def test_greedy_rows_unaffected_by_sampling_neighbours(setup):
    tok, eng, prompts, _ = setup
    alone = {n: eng.generate([prompts[n]], COLD)[0].output_ids for n in GREEDY}
    mixed = _mixed_run(eng, prompts, seed=0)
    for n in GREEDY:
        assert mixed[n] == alone[n], n


def test_same_seed_same_batch_same_samples(setup):
    tok, eng, prompts, _ = setup
    a, b, c = (_mixed_run(eng, prompts, s) for s in (11, 11, 12))
    assert a == b
    assert any(a[n] != c[n] for n in SAMPLED)  # another seed really changes the samples


def test_sampled_requests_sample(setup):
    tok, eng, prompts, _ = setup
    greedy = {n: eng.generate([prompts[n]], COLD)[0].output_ids for n in SAMPLED}
    mixed = _mixed_run(eng, prompts, seed=3)
    vocab = eng.sampler.vocab_size
    for n in SAMPLED:
        assert len(mixed[n]) == NEW and all(0 <= t < vocab for t in mixed[n])
    assert any(mixed[n] != greedy[n] for n in SAMPLED)
    print("\n" + tok.decode(mixed["rope"]))


def test_seeded_requests_identical_alone_batched_and_preempted(setup):
    tok, eng, prompts, model = setup
    names = GREEDY + SAMPLED
    params = {n: SamplingParams(max_new_tokens=NEW, ignore_eos=True, temperature=0.8, top_k=40, top_p=0.95,
                                seed=1000 + i) for i, n in enumerate(names)}
    torch.manual_seed(0)  # must not matter: seeded rows never touch the shared generator
    alone = {n: eng.generate([prompts[n]], params[n])[0].output_ids for n in names}
    torch.manual_seed(1)
    together = eng.generate([prompts[n] for n in names], [params[n] for n in names])
    # Preemption stress: all 8 at once in 80 blocks (they need ~150), recompute on preemption.
    small = LLMEngine(model, tok.eos_token_ids, num_blocks=1 + 80, max_batched_tokens=512,
                      enable_prefix_caching=False)
    stressed = small.generate([prompts[n] for n in names], [params[n] for n in names])
    preemptions = small.scheduler.num_preemptions
    del small
    for n, a, b in zip(names, together, stressed):
        assert a.output_ids == alone[n], f"batched {n}"
        assert b.output_ids == alone[n], f"preempted {n} ({b.num_preemptions}x)"
    print(f"\n{preemptions} preemptions; sample: {tok.decode(alone['rope'])!r}")
    assert preemptions > 0


def test_penalized_requests_identical_alone_batched_and_preempted(setup):
    """Penalty counts are incremental GPU state; preemption (recompute) must not disturb them,
    and every slot is returned when the requests finish."""
    tok, eng, prompts, model = setup
    names = GREEDY + SAMPLED
    pen = {n: SamplingParams(max_new_tokens=NEW, ignore_eos=True, repetition_penalty=1.3, frequency_penalty=0.4,
                             presence_penalty=0.2, **({"temperature": 0.9, "seed": 7 + i} if i % 2 else {}))
           for i, n in enumerate(names)}
    alone = {n: eng.generate([prompts[n]], pen[n])[0].output_ids for n in names}
    plain = {n: eng.generate([prompts[n]], COLD)[0].output_ids for n in GREEDY}
    together = eng.generate([prompts[n] for n in names], [pen[n] for n in names])
    assert eng.sampler.num_slots_in_use == 0
    small = LLMEngine(model, tok.eos_token_ids, num_blocks=1 + 80, max_batched_tokens=512,
                      enable_prefix_caching=False)
    stressed = small.generate([prompts[n] for n in names], [pen[n] for n in names])
    assert small.scheduler.num_preemptions > 0 and small.sampler.num_slots_in_use == 0
    del small
    for n, a, b in zip(names, together, stressed):
        assert a.output_ids == alone[n], f"batched {n}"
        assert b.output_ids == alone[n], f"preempted {n}"
    assert any(alone[n] != plain[n] for n in GREEDY)  # guard: the penalties change the text
    print(f"\npenalized: {tok.decode(alone['haiku'])!r}\nplain:     {tok.decode(plain['haiku'])!r}")


def test_min_tokens_delays_eos(setup):
    tok, eng, prompts, _ = setup
    short = eng.generate([prompts["math"]], SamplingParams(max_new_tokens=64))[0]
    assert short.finish_reason == "eos" and len(short.output_ids) < 20  # guard: it stops early
    forced = eng.generate([prompts["math"]], SamplingParams(max_new_tokens=64, min_tokens=20))[0]
    assert len(forced.output_ids) >= 20
    assert not set(forced.output_ids[:20]) & set(tok.eos_token_ids)
    print(f"\n{len(short.output_ids)} tokens: {tok.decode(short.output_ids)!r}\n"
          f"min_tokens=20 -> {len(forced.output_ids)} tokens ({forced.finish_reason})")


def test_logprobs_in_engine_match_the_raw_logits(setup):
    """Engine logprobs = log_softmax of the step's raw logits (kept with keep_logits), aligned
    with output_ids, through chunked prefill, mixed batches and preemption."""
    tok, eng, prompts, model = setup
    names = GREEDY + SAMPLED
    ps = {n: SamplingParams(max_new_tokens=NEW, ignore_eos=True, keep_logits=True,
                            logprobs=[None, 0, 5, 20][i % 4],
                            **({"temperature": 0.8, "top_k": 20, "seed": i, "repetition_penalty": 1.2}
                               if i % 2 else {}))
          for i, n in enumerate(names)}
    reqs = eng.generate([prompts[n] for n in names], [ps[n] for n in names])
    for n, r in zip(names, reqs):
        if ps[n].logprobs is None:
            assert r.logprobs is None
            continue
        assert len(r.logprobs) == len(r.output_ids) == len(r.step_logits)
        for t, e, lg in zip(r.output_ids, r.logprobs, r.step_logits):
            ref = torch.log_softmax(lg.double(), dim=-1)
            assert e.token_id == t
            assert abs(e.logprob - ref[t].item()) <= 1e-5
            assert e.rank == int((ref > ref[t]).sum()) + 1
            assert len(e.top) == ps[n].logprobs
            for tt, lp in e.top:
                assert abs(lp - ref[tt].item()) <= 1e-5
            if ps[n].greedy:
                assert e.rank == 1
    # Asking for logprobs changes no token (seeded rows: identical alone and in the mix).
    off = {n: SamplingParams(**{**ps[n].__dict__, "logprobs": None, "keep_logits": False}) for n in names}
    assert [r.output_ids for r in eng.generate([prompts[n] for n in names], [off[n] for n in names])] == \
        [r.output_ids for r in reqs]
    # Preemption: generated tokens keep their entries, recompute adds none.
    small = LLMEngine(model, tok.eos_token_ids, num_blocks=1 + 80, max_batched_tokens=512,
                      enable_prefix_caching=False)
    stressed = small.generate([prompts[n] for n in names], [ps[n] for n in names])
    assert small.scheduler.num_preemptions > 0
    del small
    for n, a, b in zip(names, reqs, stressed):
        if ps[n].logprobs is not None:
            assert b.output_ids == a.output_ids and len(b.logprobs) == len(b.output_ids), n
            assert [e.rank for e in b.logprobs] == [e.rank for e in a.logprobs], n
    r = reqs[names.index("haiku")]
    print("\n" + " ".join(f"{tok.decode([e.token_id])!r}:{e.logprob:.2f}(r{e.rank})" for e in r.logprobs[:6]))


@pytest.fixture(scope="module")
def text_engine(setup):
    """The same model behind an engine with a tokenizer (detokenization and stop strings)."""
    tok, _, prompts, model = setup
    eng = LLMEngine(model, tok.eos_token_ids, num_blocks=300, max_batched_tokens=256,
                    enable_prefix_caching=False, tokenizer=tok)
    yield tok, eng, prompts
    del eng
    gc.collect()


def test_engine_stop_string_cuts_text_and_frees_blocks(text_engine):
    tok, eng, prompts = text_engine
    full = eng.generate([prompts["haiku"]], SamplingParams(max_new_tokens=NEW, ignore_eos=True))[0]
    text = tok.decode(full.output_ids, skip_special_tokens=True)
    assert full.text == text and full.finish_reason == "length"
    stop = text[12:16]  # a piece from the middle of the answer
    at = text.find(stop)
    free_before = eng.cache.pool.num_free
    r = eng.generate([prompts["haiku"]], SamplingParams(max_new_tokens=NEW, ignore_eos=True,
                                                         stop=["@@never@@", stop]))[0]
    first = next(i for i in range(1, NEW + 1) if stop in tok.decode(full.output_ids[:i], skip_special_tokens=True))
    assert r.finish_reason == "stop" and r.stop_reason == stop
    assert r.text == text[:at] and r.output_ids == full.output_ids[:first]
    assert not eng.scheduler.running and eng.cache.pool.num_free == free_before  # blocks returned
    print(f"\nfull: {text!r}\nstop {stop!r} -> {r.text!r} after {first} tokens")


def test_engine_stop_token_ids_and_min_tokens(text_engine):
    tok, eng, prompts = text_engine
    full = eng.generate([prompts["chat_short"]], SamplingParams(max_new_tokens=NEW, ignore_eos=True))[0].output_ids
    idx = 4
    t = full[idx]
    assert t not in full[:idx]  # guard: the first occurrence
    r = eng.generate([prompts["chat_short"]], SamplingParams(max_new_tokens=NEW, ignore_eos=True,
                                                              stop_token_ids=[t]))[0]
    assert r.output_ids == full[:idx + 1] and r.finish_reason == "stop" and r.stop_reason == t
    assert r.text == tok.decode(full[:idx], skip_special_tokens=True)  # the stop token's text is left out
    m = eng.generate([prompts["chat_short"]], SamplingParams(max_new_tokens=NEW, ignore_eos=True,
                                                              stop_token_ids=[t], min_tokens=idx + 3))[0]
    assert t not in m.output_ids[:idx + 3] and len(m.output_ids) >= idx + 3


def test_engine_streaming_turkish_chunks(text_engine):
    """Chunks taken after every engine step (several requests in flight) join to the final
    text, with no U+FFFD, for Turkish output."""
    tok, eng, prompts = text_engine
    msgs = ["Türkçe bir tekerleme yaz: şişe, çiçek, ığdır, öğüt, İzmir kelimeleri geçsin.",
            "Bana 🌸 ve 🇹🇷 emojileriyle kısa bir cümle yaz."]
    reqs = [eng.add_request(tok.encode_chat([{"role": "user", "content": m}], enable_thinking=False),
                            SamplingParams(max_new_tokens=48, stop=["\n\n"]))
            for m in msgs] + [eng.add_request(prompts["math"], SamplingParams(max_new_tokens=48))]
    chunks = {id(r): [] for r in reqs}
    while eng.has_unfinished():
        eng.step()
        for r in reqs:
            chunks[id(r)].append(r.detok.next_chunk(finished=r.finish_reason is not None))
    for r in reqs:
        joined = "".join(chunks[id(r)])
        assert joined == r.text and not any("�" in c for c in chunks[id(r)])
        if r.finish_reason != "stop":
            assert r.text == tok.decode(r.output_ids, skip_special_tokens=True)
    assert any(set("şçğıöüİ") & set(r.text) for r in reqs)  # guard: Turkish letters were streamed
    print("\n" + "\n".join(f"{r.finish_reason}: {r.text!r}" for r in reqs))
