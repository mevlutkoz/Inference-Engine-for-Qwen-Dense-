"""Plain PyTorch attention used as the ground truth for FlashInfer tests.

Written for readability, not speed: every step of softmax(Q K^T / sqrt(d)) V is explicit
and computed in fp32 so that the reference itself adds (almost) no rounding error.
"""

import math

import torch


def reference_decode_attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """Attention of ONE new token against all cached tokens (the decode case).

    Shapes (NHD layout: tokens first, then heads, then head_dim):
        q: [num_qo_heads, head_dim]           query of the single new token
        k: [kv_len, num_kv_heads, head_dim]   keys of all previous tokens
        v: [kv_len, num_kv_heads, head_dim]   values of all previous tokens
    Returns: [num_qo_heads, head_dim], in q.dtype.

    Grouped-query attention (GQA): there are fewer KV heads than query heads.
    Each KV head is shared by `group = num_qo_heads // num_kv_heads` query heads.
    """
    num_qo_heads, head_dim = q.shape
    num_kv_heads = k.shape[1]
    assert num_qo_heads % num_kv_heads == 0
    group = num_qo_heads // num_kv_heads

    qf, kf, vf = q.float(), k.float(), v.float()
    # Repeat each KV head `group` times so that query head h uses KV head h // group.
    # (Real kernels never materialize this copy; it is fine for a reference.)
    kf = kf.repeat_interleave(group, dim=1)          # [kv_len, num_qo_heads, head_dim]
    vf = vf.repeat_interleave(group, dim=1)

    # scores[h, t] = how much query head h "looks at" token t.
    scores = torch.einsum("hd,thd->ht", qf, kf) / math.sqrt(head_dim)
    probs = torch.softmax(scores, dim=-1)             # each row sums to 1
    out = torch.einsum("ht,thd->hd", probs, vf)       # weighted average of values
    return out.to(q.dtype)
