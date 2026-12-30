"""Qwen3 dense decoder, plain PyTorch reference implementation (phase 1: no KV cache).

Tensor layout: one sequence, tokens flattened, no batch dimension.
    hidden states: [T, hidden_size]          (T = number of tokens)
    q:             [T, num_heads, head_dim]
    k, v:          [T, num_kv_heads, head_dim]
The flat [T, ...] layout is what paged engines (vLLM, SGLang, FlashInfer) use, because a batch of
sequences of different lengths is then just a longer T. Phase 3 builds on this.

Parameter names equal the checkpoint names (model.layers.N.self_attn.q_proj.weight, ...), so the
strict loader needs no renaming table.

One decoder layer (pre-norm, two residual branches):

    x ──┬─> RMSNorm ─> Attention ─> (+) ──┬─> RMSNorm ─> MLP ─> (+) ──> out
        └──────────── residual ─────┘     └──────── residual ───┘
"""

from __future__ import annotations

from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

from qengine.cache.kv_cache import KVCache
from qengine.cache.paged_kv_cache import to_kv_dtype
from qengine.config import EngineConfig, Qwen3Config
from qengine.model.layers.attention import flashinfer_attention
from qengine.model.layers import LMHead, RMSNorm, RotaryEmbedding, SwiGLUMLP, VocabEmbedding, apply_rope
from qengine.model.loader import LoadReport, load_weights


def causal_attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, scale: float) -> torch.Tensor:
    """softmax(q k^T * scale + causal_mask) v, written out step by step.

    q: [Tq, Hq, D], k, v: [Tk, Hkv, D]  ->  out: [Tq, Hq, D]
    The queries are the LAST Tq of the Tk positions (Tq == Tk: prefill without history;
    Tq == 1: one decode step that sees the whole cache).
    """
    T, num_heads, _ = q.shape
    Tk = k.shape[0]
    num_kv_heads = k.shape[1]
    groups = num_heads // num_kv_heads

    # GQA: query heads 0,1 use KV head 0; heads 2,3 use KV head 1; ...  repeat_interleave gives
    # exactly that order (kv0, kv0, kv1, kv1, ...). `repeat` would give (kv0, kv1, ..., kv0, kv1)
    # and silently pair query heads with the wrong keys. Phase 2 kernels do this without copies.
    k = k.repeat_interleave(groups, dim=1)
    v = v.repeat_interleave(groups, dim=1)

    # Heads first, so each head is an independent [T, D] matrix problem: [H, T, D].
    q, k, v = q.transpose(0, 1), k.transpose(0, 1), v.transpose(0, 1)

    # scores[h, i, j] = how much token i (query) looks at token j (key). Scaled by 1/sqrt(head_dim)
    # (head_dim from config: 128, even on Qwen3-0.6B where hidden/heads = 64) so the softmax
    # does not saturate as head_dim grows.
    scores = torch.matmul(q, k.transpose(1, 2)) * scale  # [H, Tq, Tk]

    # Causal mask: query i sits at absolute position i + (Tk - T) and may only see keys
    # j <= that position. Future positions get -inf, which the softmax turns into exactly 0.
    #   Tq == Tk:  the usual lower-triangular mask.
    #   Tq == 1:   offset Tk - 1, nothing is masked (a new token sees all of the past).
    future = torch.ones(T, Tk, dtype=torch.bool, device=q.device).triu(diagonal=Tk - T + 1)
    scores = scores.masked_fill(future, float("-inf"))

    # Softmax in fp32 (bf16 exp/sum loses precision on long rows), then back to model dtype,
    # matching HF eager.
    probs = F.softmax(scores, dim=-1, dtype=torch.float32).to(q.dtype)
    out = torch.matmul(probs, v)  # [H, T, D]
    # transpose makes the tensor non-contiguous; callers use reshape (copies if needed), never view.
    return out.transpose(0, 1)  # [T, H, D]


def cached_attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, scale: float) -> torch.Tensor:
    """Same math as causal_attention, for the KV-cache path, without copying the cache.

    causal_attention expands K/V to all 16 query heads with repeat_interleave: at 1000 tokens of
    context that copies ~8 MB per layer per step. Instead we group the QUERIES:

        q [Tq, 16, D] -> [8 kv heads, 2 * Tq, D]     (heads 2i and 2i+1 go to KV head i)
        k [Tk,  8, D] -> [8 kv heads, D, Tk]         (a transposed view, no copy)
        scores = q @ k  -> [8, 2 * Tq, Tk]

    Decode (Tq == 1) needs no mask at all: the new token may see every cached position.
    """
    Tq, num_heads, D = q.shape
    Tk, num_kv_heads, _ = k.shape
    groups = num_heads // num_kv_heads
    # [Tq, Hkv, g, D] -> [Hkv, g, Tq, D] -> [Hkv, g*Tq, D]; head h = kv * groups + j (GQA order).
    qg = q.view(Tq, num_kv_heads, groups, D).permute(1, 2, 0, 3).reshape(num_kv_heads, groups * Tq, D)
    scores = torch.matmul(qg, k.permute(1, 2, 0)) * scale  # [Hkv, g*Tq, Tk]
    if Tq > 1:
        future = torch.ones(Tq, Tk, dtype=torch.bool, device=q.device).triu(diagonal=Tk - Tq + 1)
        scores = scores.masked_fill(future.repeat(groups, 1), float("-inf"))  # rows ordered (j, t)
    probs = F.softmax(scores, dim=-1, dtype=torch.float32).to(q.dtype)
    out = torch.matmul(probs, v.permute(1, 0, 2))  # [Hkv, g*Tq, D]
    # back to [Tq, Hq, D]
    return out.view(num_kv_heads, groups, Tq, D).permute(2, 0, 1, 3).reshape(Tq, num_heads, D)


class Qwen3Attention(nn.Module):
    def __init__(self, cfg: Qwen3Config, layer_idx: int = 0, engine: EngineConfig | None = None):
        super().__init__()
        self.layer_idx = layer_idx  # which slab of the KV cache this layer owns
        self.fused = engine is not None and engine.fuse_weights
        # The Triton QK-Norm + RoPE kernel works in place on the fused qkv GEMM output.
        self.triton_qk = self.fused and engine.qk_norm_rope_backend == "triton"
        self.attn_fn = (
            flashinfer_attention if engine is not None and engine.attention_backend == "flashinfer"
            else cached_attention
        )
        self.q_size, self.kv_size = cfg.q_size, cfg.kv_size
        self.num_heads = cfg.num_attention_heads
        self.num_kv_heads = cfg.num_key_value_heads
        self.head_dim = cfg.head_dim
        # Written exactly like HF (head_dim ** -0.5): 1.0 / math.sqrt(128) differs from
        # 128 ** -0.5 in the last bit of the Python float (...843 vs ...845).
        self.scale = cfg.head_dim ** -0.5
        h = cfg.hidden_size
        if self.fused:
            # Rows: [0, q_size) = q_proj, then k_proj, then v_proj (Qwen3-1.7B: 2048+1024+1024).
            self.qkv_proj = nn.Linear(h, cfg.q_size + 2 * cfg.kv_size, bias=False)
        else:
            self.q_proj = nn.Linear(h, cfg.q_size, bias=False)
            self.k_proj = nn.Linear(h, cfg.kv_size, bias=False)
            self.v_proj = nn.Linear(h, cfg.kv_size, bias=False)
        self.o_proj = nn.Linear(cfg.q_size, h, bias=False)
        # QK-Norm (new in Qwen3): an RMSNorm over each head's 128 numbers, with ONE [head_dim]
        # weight shared by all heads. Keeps q.k from growing huge, which stabilizes training.
        self.q_norm = RMSNorm(cfg.head_dim, cfg.rms_norm_eps)
        self.k_norm = RMSNorm(cfg.head_dim, cfg.rms_norm_eps)

    def qkv_proj_norm_rope(
        self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor,
        k_rows: torch.Tensor | None = None, v_rows: torch.Tensor | None = None, rows: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Projections, QK-Norm and RoPE: returns q [T, Hq, D], k, v [T, Hkv, D].
        Triton path with k_rows/v_rows ([N, Hkv, D] cache rows: the contiguous slab of phase 2
        or the paged cache's slot view) and rows (GPU int64 [T], the row of each token): the
        kernel also writes K/V into the cache."""
        T = x.shape[0]
        if self.triton_qk:
            from qengine.kernels.qk_norm_rope import qk_norm_rope_

            qkv = self.qkv_proj(x)
            # One kernel: per head, normalize then rotate, written back into qkv (and, when
            # given cache rows, K and V written to them in the same launch).
            qk_norm_rope_(qkv, self.q_norm.weight, self.k_norm.weight, cos, sin,
                          self.num_heads, self.num_kv_heads, self.q_norm.eps, k_rows, v_rows, rows)
            q, k, v = qkv.split([self.q_size, self.kv_size, self.kv_size], dim=-1)
            return (q.view(T, self.num_heads, self.head_dim), k.view(T, self.num_kv_heads, self.head_dim),
                    v.view(T, self.num_kv_heads, self.head_dim))
        if self.fused:
            q, k, v = self.qkv_proj(x).split([self.q_size, self.kv_size, self.kv_size], dim=-1)
            # split() returns NON-contiguous views (row stride 4096, not 2048). view() is still
            # legal here because it only splits the last dimension, which is contiguous
            # (stride 1); merging or reordering dimensions would need reshape (pitfall 12).
            q = q.view(T, self.num_heads, self.head_dim)
            k = k.view(T, self.num_kv_heads, self.head_dim)
            v = v.view(T, self.num_kv_heads, self.head_dim)
        else:
            # Linear outputs are fresh, contiguous tensors, so view is safe here.
            q = self.q_proj(x).view(T, self.num_heads, self.head_dim)
            k = self.k_proj(x).view(T, self.num_kv_heads, self.head_dim)
            v = self.v_proj(x).view(T, self.num_kv_heads, self.head_dim)

        # Order matters: QK-Norm first, RoPE second (as in HF). Normalizing after RoPE would
        # give different numbers.
        q = apply_rope(self.q_norm(q), cos, sin)
        k = apply_rope(self.k_norm(k), cos, sin)
        return q, k, v

    def forward(
        self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor,
        kv_cache: KVCache | None = None, start_pos: int = 0, decode_positions: torch.Tensor | None = None,
        cache_positions: torch.Tensor | None = None, batch=None,
    ) -> torch.Tensor:
        """batch (phase 3): a batch of requests over the paged cache; everything the step needs
        (slots to write, wrappers to attend with) is in it, kv_cache/start_pos are unused.
        decode_positions: graph-style decode (paged attention, position as a GPU tensor).
        cache_positions: GPU positions of the T tokens, given when the Triton QK kernel writes
        K/V into the cache itself (then no separate store)."""
        T = x.shape[0]
        if batch is not None:
            k_rows, v_rows = batch.cache.slots(self.layer_idx)
            if self.triton_qk:  # K/V written by the QK kernel itself, at the slots
                q, k, v = self.qkv_proj_norm_rope(x, cos, sin, k_rows, v_rows, batch.slot_mapping)
            else:
                q, k, v = self.qkv_proj_norm_rope(x, cos, sin)
                # to_kv_dtype: unchanged for a bf16 cache, saturated E4M3 for FP8 (phase 6)
                k_rows.index_copy_(0, batch.slot_mapping, to_kv_dtype(k, k_rows.dtype))
                v_rows.index_copy_(0, batch.slot_mapping, to_kv_dtype(v, v_rows.dtype))
            out = batch.attend(self.layer_idx, q)
            return self.o_proj(out.view(T, self.num_heads * self.head_dim))
        fused_write = self.triton_qk and cache_positions is not None
        q, k, v = self.qkv_proj_norm_rope(x, cos, sin, kv_cache.k[self.layer_idx] if fused_write else None,
                                          kv_cache.v[self.layer_idx] if fused_write else None,
                                          cache_positions if fused_write else None)

        if decode_positions is not None:
            # Graph-capturable decode: the position is a GPU tensor, the length comes from the
            # last kv_cache.plan_decode(). No Python value here changes between steps.
            if not fused_write:
                kv_cache.store_at(self.layer_idx, decode_positions, k, v)
            out = kv_cache.decode_attention(self.layer_idx, q)
        elif kv_cache is not None:
            # Save this step's K/V (already normalized and rotated: RoPE is applied once, at
            # the token's own position, and never again), then attend over everything so far.
            if not fused_write:
                kv_cache.store(self.layer_idx, start_pos, k, v)
            k, v = kv_cache.get(self.layer_idx, start_pos + T)
            out = self.attn_fn(q, k, v, self.scale)
        else:
            # Phase 1 reference path: mirrors HF eager op by op (bit-identical tests).
            out = causal_attention(q, k, v, self.scale)  # [T, Hq, D], non-contiguous
        return self.o_proj(out.reshape(T, self.num_heads * self.head_dim))


class Qwen3DecoderLayer(nn.Module):
    def __init__(self, cfg: Qwen3Config, layer_idx: int = 0, engine: EngineConfig | None = None):
        super().__init__()
        fused = engine is not None and engine.fuse_weights
        norm_backend = engine.norm_backend if engine is not None else "torch"
        self.input_layernorm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps, norm_backend)
        self.self_attn = Qwen3Attention(cfg, layer_idx, engine)
        self.post_attention_layernorm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps, norm_backend)
        act = engine.act_backend if engine is not None else "torch"
        self.mlp = SwiGLUMLP(cfg.hidden_size, cfg.intermediate_size, fused, act)

    def forward(
        self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor,
        kv_cache: KVCache | None = None, start_pos: int = 0,
    ) -> torch.Tensor:
        # The residual stream stays in the model dtype (bf16), like HF: each branch adds its
        # result to the running sum. (Some engines keep it in fp32; that would not match HF.)
        x = x + self.self_attn(self.input_layernorm(x), cos, sin, kv_cache, start_pos)
        x = x + self.mlp(self.post_attention_layernorm(x))
        return x

    def forward_residual(
        self, x: torch.Tensor, residual: torch.Tensor | None, cos: torch.Tensor, sin: torch.Tensor,
        kv_cache: KVCache | None, start_pos: int, decode_positions: torch.Tensor | None = None,
        cache_positions: torch.Tensor | None = None, batch=None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Engine path: same math as forward(), regrouped so every residual add sits right
        before a norm and the two can run as one fused kernel (the vLLM / SGLang layout).

            forward():           x = x + attn(norm1(x));      x = x + mlp(norm2(x))
            forward_residual():  x, r = add_norm1(x, r);  x = attn(x);  x, r = add_norm2(x, r);  x = mlp(x)

        Here x is a branch OUTPUT that has not been added yet; the add happens at the start of
        the next norm (the next layer's input_layernorm, or the final model norm). Layer 0 has
        nothing to add: the embedding output becomes the residual stream as it is.
        """
        if residual is None:
            residual = x
            x = self.input_layernorm.first_forward(x)
        else:
            x, residual = self.input_layernorm.add_forward(x, residual)
        x = self.self_attn(x, cos, sin, kv_cache, start_pos, decode_positions, cache_positions, batch)
        x, residual = self.post_attention_layernorm.add_forward(x, residual)
        return self.mlp(x), residual


class Qwen3Model(nn.Module):
    def __init__(self, cfg: Qwen3Config, engine: EngineConfig | None = None):
        super().__init__()
        self.embed_tokens = VocabEmbedding(cfg.vocab_size, cfg.hidden_size)
        self.layers = nn.ModuleList(Qwen3DecoderLayer(cfg, i, engine) for i in range(cfg.num_hidden_layers))
        self.norm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps, engine.norm_backend if engine else "torch")
        self.rotary_emb = RotaryEmbedding(cfg.head_dim, cfg.rope_theta)
        # EAGLE-3 taps (phase 7): the residual stream at the INPUT of these layers is copied
        # into aux_buf[:T] (side by side, [T, len(aux_layers) x hidden]) on every batch
        # forward. A fixed buffer, so a captured CUDA graph writes to the same memory.
        self.aux_layers: tuple[int, ...] = ()
        self.aux_buf: torch.Tensor | None = None

    def enable_aux(self, layers: tuple[int, ...], max_tokens: int) -> None:
        if any(i < 1 or i >= len(self.layers) for i in layers):
            raise ValueError(f"aux layers {layers} must be inside 1..{len(self.layers) - 1}")
        w = self.embed_tokens.weight
        self.aux_layers = tuple(layers)
        self.aux_buf = torch.zeros(max_tokens, len(layers) * w.shape[1], dtype=w.dtype, device=w.device)

    def disable_aux(self) -> None:
        """Every engine sets the taps it needs: a model reused by a second engine must not keep
        writing into a buffer sized for the first one."""
        self.aux_layers, self.aux_buf = (), None

    def forward(
        self, input_ids: torch.Tensor, positions: torch.Tensor,
        kv_cache: KVCache | None = None, start_pos: int = 0, decode_positions: torch.Tensor | None = None,
        batch=None,
    ) -> torch.Tensor:
        x = self.embed_tokens(input_ids)
        if batch is not None:
            # Phase 3 batch: tokens of several requests, each at its own position. positions is
            # a GPU tensor [T]; cos/sin rows are gathered from the precomputed table.
            cos = self.rotary_emb.cos_table.index_select(0, positions)
            sin = self.rotary_emb.sin_table.index_select(0, positions)
            residual = None
            H = x.shape[1]
            for i, layer in enumerate(self.layers):
                if i in self.aux_layers:
                    # Input of layer i = branch output + residual, before the fused add_norm
                    # (which works in place) runs. The same bf16 add the kernel does.
                    j = self.aux_layers.index(i)
                    self.aux_buf[:x.shape[0], j * H:(j + 1) * H].copy_(x + residual)
                x, residual = layer.forward_residual(x, residual, cos, sin, None, 0, batch=batch)
            x, _ = self.norm.add_forward(x, residual)
            return x
        # cos/sin shared by all 28 layers. With a cache (engine path) they are views into the
        # precomputed table (graph decode: gathered by a GPU position tensor); without one
        # (reference path) they are computed like HF does.
        if decode_positions is not None:
            cos = self.rotary_emb.cos_table.index_select(0, decode_positions)
            sin = self.rotary_emb.sin_table.index_select(0, decode_positions)
        elif kv_cache is not None and self.rotary_emb.cos_table is not None:
            cos, sin = self.rotary_emb.table_slice(start_pos, input_ids.shape[0])
        else:
            cos, sin = self.rotary_emb(positions, x.dtype)
        if kv_cache is None:
            # Phase 1 reference path, op by op like HF.
            for layer in self.layers:
                x = layer(x, cos, sin, kv_cache, start_pos)
            return self.norm(x)
        # GPU positions of the new tokens, made once and shared by all layers, for kernels that
        # write the cache themselves (Triton QK kernel). Graph decode already has them.
        cache_positions = decode_positions
        if cache_positions is None and self.layers[0].self_attn.triton_qk:
            T = input_ids.shape[0]
            if start_pos + T > kv_cache.max_len:  # the kernel writes without a bounds check
                raise ValueError(f"KV cache full: need {start_pos + T} positions, max_len={kv_cache.max_len}")
            cache_positions = torch.arange(start_pos, start_pos + T, device=input_ids.device)
        residual = None
        for layer in self.layers:
            x, residual = layer.forward_residual(x, residual, cos, sin, kv_cache, start_pos, decode_positions,
                                                 cache_positions)
        # The last MLP output still has to be added to the stream: the final norm does it.
        x, _ = self.norm.add_forward(x, residual)
        return x


class Qwen3ForCausalLM(nn.Module):
    def __init__(self, cfg: Qwen3Config, engine: EngineConfig | None = None):
        super().__init__()
        self.cfg = cfg
        self.engine = engine  # None = phase 1 reference model
        self.model = Qwen3Model(cfg, engine)
        self.lm_head = LMHead(cfg.vocab_size, cfg.hidden_size)
        self.tie_weights()

    def checkpoint_map(self) -> dict[str, tuple[str, int]]:
        """Checkpoint tensor name -> (our parameter name, first row) for the strict loader."""
        cfg = self.cfg
        mapping = {}
        for name, _ in self.named_parameters():
            # FP8 (phase 6): a fused projection also has a fused weight_scale_inv, one row per
            # 128 output rows, so its pieces start at row // 128. (Fp8Linear refuses sizes that
            # are not multiples of 128, so the division is exact.)
            suffix = name.rsplit(".", 1)[1]
            # NVFP4: weight (N x K/2) and weight_scale (N x K/16) have one row per output row
            # (div 1); its scalars (weight_scale_2, input_scale) ignore the row: the loader
            # loads the first piece and requires every other piece to be equal.
            div = 128 if suffix == "weight_scale_inv" else 1
            if ".qkv_proj." in name:
                prefix = name.replace(f"qkv_proj.{suffix}", "")
                mapping[f"{prefix}q_proj.{suffix}"] = (name, 0)
                mapping[f"{prefix}k_proj.{suffix}"] = (name, cfg.q_size // div)
                mapping[f"{prefix}v_proj.{suffix}"] = (name, (cfg.q_size + cfg.kv_size) // div)
            elif ".gate_up_proj." in name:
                prefix = name.replace(f"gate_up_proj.{suffix}", "")
                mapping[f"{prefix}gate_proj.{suffix}"] = (name, 0)
                mapping[f"{prefix}up_proj.{suffix}"] = (name, cfg.intermediate_size // div)
            else:
                mapping[name] = (name, 0)
        return mapping

    def tie_weights(self) -> None:
        if self.cfg.tie_word_embeddings:
            # Same Parameter object: one matrix in memory, used at both ends of the model.
            self.lm_head.weight = self.model.embed_tokens.weight

    @torch.no_grad()
    def forward(
        self, input_ids: torch.Tensor, positions: torch.Tensor | None = None, last_only: bool = False,
        kv_cache: KVCache | None = None, start_pos: int = 0, decode_positions: torch.Tensor | None = None,
        batch=None, logits_indices: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """input_ids: [T] int64. Returns logits [T, vocab_size] in the model dtype.

        batch (phase 3, engine/model_runner.py): input_ids/positions are the flattened new
        tokens of several requests; logits_indices (GPU [R]) picks the rows to score (the last
        token of each request) -> [R, vocab_size].

        last_only=True scores only the last position (all generation needs): [1, vocab_size].
        Saves T x 151936 logits (0.3 GB at T=1000 in bf16) and matches HF generate, which
        uses logits_to_keep=1; the LM head matmul then has the same shape on both sides.

        With a kv_cache, input_ids are the NEW tokens only, at positions start_pos.. ; the
        cache supplies K/V of positions 0..start_pos-1.

        decode_positions (graph decode, one token): the position as a GPU tensor [1] instead
        of start_pos; kv_cache.plan_decode() must have been called for this step.
        """
        if positions is None and kv_cache is None:
            # Positions start at 0 for the first token of the prompt.
            positions = torch.arange(start_pos, start_pos + input_ids.shape[0], device=input_ids.device)
        # (Engine path: positions come from start_pos and the precomputed RoPE table.)
        hidden = self.model(input_ids, positions, kv_cache, start_pos, decode_positions, batch)
        if logits_indices is not None:
            hidden = hidden.index_select(0, logits_indices)
        if last_only:
            hidden = hidden[-1:]
        return self.lm_head(hidden)


def build_model(
    model_dir: str | Path, device: str | torch.device = "cuda", dtype: torch.dtype = torch.bfloat16,
    engine: EngineConfig | None = None,
) -> tuple[Qwen3ForCausalLM, LoadReport]:
    """Create the model with no wasted work, then fill it from the checkpoint.

    1. Build on the "meta" device: shapes only, no memory, no random init (random init of
       1.7B parameters would take seconds and the values are overwritten anyway).
    2. to_empty(): allocate real, uninitialized memory on the GPU, directly in `dtype`.
       to_empty replaces parameters one module at a time, which UNTIES a shared parameter and
       allocates a second copy (measured: +0.58 GiB for 0.6B in fp32). So a tied lm_head is
       detached before to_empty and re-tied after it.
    3. Recompute non-checkpoint buffers (RoPE inv_freq, kept in fp32 like HF).
    4. Strict load.
    FP8 checkpoints (config quant_method "fp8"): the decoder's nn.Linear modules become
    Fp8Linear between the dtype cast and step 2; the LM head and embedding stay bf16.
    NVFP4 (ModelOpt) checkpoints: Nvfp4Linear the same way, plus finalize() after step 4.
    """
    cfg = Qwen3Config.from_model_dir(model_dir)
    with torch.device("meta"):
        model = Qwen3ForCausalLM(cfg, engine)
    if cfg.tie_word_embeddings:
        model.lm_head.weight = None  # no allocation for the shared matrix's second name
    model = model.to(dtype=dtype)
    if cfg.quant_method is not None:
        # After the dtype cast (it would turn float8 into bf16), before any allocation.
        if engine is None or engine.batch_invariant:
            raise ValueError(f"{cfg.quant_method} checkpoints run only in the engine path, without batch_invariant")
        if cfg.quant_method == "fp8":
            from qengine.quant.linear import swap_linears_to_fp8
            swap_linears_to_fp8(model)
        else:
            from qengine.quant.nvfp4_linear import swap_linears_to_nvfp4
            swap_linears_to_nvfp4(model)
    model = model.to_empty(device=device)
    model.tie_weights()
    model.model.rotary_emb = RotaryEmbedding(cfg.head_dim, cfg.rope_theta).to(device)
    report = load_weights(model, model_dir, cfg.tie_word_embeddings)
    if cfg.quant_method == "nvfp4":
        from qengine.quant.nvfp4_linear import finalize_nvfp4
        finalize_nvfp4(model)   # scales -> the GEMM's tiled layout, alpha and g_in, once
    if engine is not None and engine.batch_invariant:
        from qengine.model.layers.bi_linear import use_batch_invariant_gemms
        use_batch_invariant_gemms(model)
    model.eval()
    return model, report
