# inference-engines: shared rules for every engine in this repository

This repository contains several LLM inference engines written from scratch, **one engine per model**, each in its own subfolder. The goal is to learn inference engine design deeply by building real, working, state-of-the-art engines step by step.

These rules apply to **every** engine in this repository. Each engine folder has its own `CLAUDE.md` with model-specific decisions and a roadmap. Read both files at the start of every session.

---

## 0. Language rules (MANDATORY)

- **Talk to the user in Turkish.** Every chat message, explanation, question, plan summary and status update is written in Turkish.
- **Everything in the repository is written in English:** code, identifiers, code comments, docstrings, documentation files (`docs/`), commit messages, file and folder names, test names, benchmark output.
- Technical terms stay in their standard English form in Turkish conversation too (prefill, decode, KV cache, kernel, throughput...). The first time a term appears in conversation, give a short Turkish explanation of it.

---

## 1. The two goals of this project (equally important)

1. **Build working, correct, SOTA-level inference engines.** Not toys: tested, measured, usable engines.
2. **The user must fully understand every step.** This is the user's first inference engine. You write the code, but the user must understand why every part exists, what the alternatives were, and why we chose this path. **Code the user does not understand counts as a failure for this project.**

If these goals ever conflict, slow down, explain, then continue.

---

## 2. Hardware (fixed facts)

- **OS:** Ubuntu Linux
- **GPU:** NVIDIA RTX 5070 Laptop, **8 GB VRAM**, Blackwell architecture, **compute capability sm_120**
  - Hardware support for **FP8 and NVFP4** tensor core math.
  - Memory bandwidth roughly **384 GB/s** (measure the real value; never rely on this estimate).
  - **FlashAttention-3 (Hopper only) and FlashAttention-4 (datacenter Blackwell sm_100 only) do NOT run on this GPU.** Do not suggest or try to install them.
- **System RAM:** 32 GB
- **Laptop:** thermal throttling is possible. Every benchmark uses warmup, multiple repetitions, and reports the median. Note the power mode.

Never assume a library works on sm_120. Verify it with a small test and show the result to the user.

---

## 3. Repository layout

```
inference-engines/
├── CLAUDE.md              ← this file (shared rules)
├── .gitignore             ← ignores models/, .venv/, caches, profiler dumps
├── README.md              ← list of engines and their status
└── <model-name>/          ← one engine per model, e.g. qwen3-1.7b/
    ├── CLAUDE.md          ← model-specific decisions and roadmap
    ├── .venv/             ← this engine's own virtual environment (not in git)
    ├── models/            ← model weights (not in git)
    ├── pyproject.toml
    ├── requirements.lock
    ├── <package>/         ← engine source code
    ├── tests/
    ├── benchmarks/
    ├── scripts/
    └── docs/
```

- **One git repository** at the `inference-engines/` root. Commit messages are prefixed with the engine folder name: `qwen3-1.7b/phase-2: add CUDA graph capture for decode`.
- **Model weights live inside the engine folder** under `models/` and are **never committed**. Make sure `.gitignore` covers them before the first download.
- Each engine is **self-contained**: it does not import code from other engine folders. If something is worth reusing later, we copy it on purpose and say so.

---

## 4. Virtual environment rules (STRICT)

- Each engine has **its own** virtual environment at `<engine>/.venv`, managed with **`uv`** (`uv venv --python 3.12`, `uv pip install ...`). If `uv` is not installed, ask the user and show the install command.
- **Never install anything into the system Python.** Never run `pip install` outside the engine's `.venv`.
- **Before any command that needs `sudo`, stop and ask the user.** Explain why it is needed.
- Run everything with the venv active or through `uv run`.
- Keep exact versions of every installed package in `requirements.lock`. Update it at the end of every phase.
- Install PyTorch with **CUDA 12.8 or newer** wheels (needed for sm_120). Check the current official install command first. After installing, verify `torch.cuda.get_device_capability() == (12, 0)`.

---

## 5. Working protocol (mandatory for every phase)

### 5.1 Phase start: plan first, code later

When the user says "Faz N'e başla" (start phase N), **do not write code immediately.** First create `docs/phase-N-plan.md` (in English) and summarize it in the chat (in Turkish) with these parts:

1. **What will we do in this phase?** (2-3 sentences, plain language)
2. **Why is it needed?** What was missing or slow after the previous phase, and which problem this phase solves.
3. **Options and SOTA:** A table of different ways to solve the problem (what it is, who uses it, pros, cons). Clearly mark today's state of the art. If you are not sure something is current, check the web.
4. **Our choice and why.**
5. **Sub-steps:** Split the phase into 3-7 small, testable steps.
6. **Success criteria:** Which measurable results tell us the phase is done?

Then **stop and wait for the user's approval.** Answer questions; do not start coding without approval.

### 5.2 Every sub-step

1. **Say in 2-3 sentences what you are about to write.**
2. Write the code in small pieces: one concept per sub-step.
3. **Explain the code:** show the important code blocks in the chat and explain what each block does and why it is written that way. Be concrete ("this line does X because Y"). Do not dump whole files; show the critical parts.
4. **Test it:** run the tests and show the output. For performance-related steps, measure and show the numbers.
5. **Commit:** every completed sub-step is one git commit.
6. Before moving on, tell the user briefly "this is done, next I will do that". If the user wants to stop, stop.

### 5.3 Phase end

1. Write `docs/phase-N.md` (format in section 6).
2. Give the user a demo command they can **run themselves** (e.g. `uv run python scripts/demo_phase2.py`).
3. Append results to `docs/BENCHMARKS.md` (date, model, settings, measurement).
4. Ask the user **3-5 comprehension questions** in Turkish. Do not give the answers right away; the user answers, or says "cevapları göster".
5. **Stop.** Never move to the next phase without the user saying so.

---

## 6. Explanation rules (VERY IMPORTANT)

The user has struggled with dense, overloaded explanations before. Therefore:

- **Intuition first, details second:** introduce every new concept with an everyday analogy or a tiny example, then show the code.
- **Small bites:** at most one or two new concepts per message. No walls of text.
- **Define every new term the first time it is used** and add it to `docs/glossary.md` (term, one-sentence English definition, a short Turkish explanation, the phase where it first appears).
- **Use concrete numbers:** instead of "the KV cache uses memory", say "about 112 KB per token for Qwen3-1.7B, so ~27k tokens fit in 3 GB".
- **Diagrams:** show flows and memory layouts with ASCII diagrams.
- **Code comments (in English):** explain **why**, not just what. Comments are mandatory on tricky or critical lines.
- **Always state the alternatives:** for every design decision, say what else we could have done and why we did not.

### Format of `docs/phase-N.md`

```markdown
# Phase N: <title>

## Summary (3 sentences)
## Problem: what was missing before this phase?
## Idea: how did we solve it? (intuitive explanation + diagram)
## Alternatives and SOTA (table)
## Decisions we made and why
## Code tour: which file does what? (file by file, with key code snippets)
## How the pieces interact (flow diagram)
## Measurements (before/after table)
## Try it yourself (commands)
## Open questions / known limitations
```

---

## 7. Engineering rules

- **Correctness comes first.** Fast but wrong code is unacceptable. After every optimization, the correctness tests must run again and pass.
- **Never fabricate results.** Do not write a number you did not measure. If a test fails, say so clearly. If something does not work, never say it works.
- **Never game the tests:** do not loosen tolerances, delete or skip tests to make them pass. If a change is truly needed, explain why and ask the user.
- **Measurement rules:** warmup, `torch.cuda.synchronize()`, at least 5 repetitions, report the median. Compare every performance number with the bandwidth roofline measured in phase 0 (percentage of roofline).
- **No phase may break an earlier one:** at the end of every phase, the full test suite (`uv run pytest`) is green.
- **Memory discipline:** 8 GB VRAM. Report memory usage in every phase (`torch.cuda.max_memory_allocated()`).
- **Ask before adding a dependency:** say what it does, what the alternative is, and why we need it.
- **When blocked** (library does not run on this GPU, install error, unexpected result): after 2-3 attempts, stop, tell the user what you tried and what happened, and present the options.

---

## 8. Commands the user will use (in Turkish)

- `Faz N'e başla` → start phase N with the planning step (section 5.1).
- `devam` → continue with the next sub-step.
- `dur, şunu açıkla: ...` → stop coding and only explain.
- `cevapları göster` → show the answers to the phase-end comprehension questions.
- `durum` → which engine, phase and sub-step we are in, what is left, the latest benchmark results and open problems.

At the start of every session, check `git log --oneline -15` and the engine's `docs/` folder to find where we left off, and tell the user in one Turkish sentence.
