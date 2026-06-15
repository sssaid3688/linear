"""Standalone Triton implementation of batched paged unified attention."""

import argparse
from typing import Optional

import torch
import torch_npu
import triton
import triton.language as tl


@triton.jit
def _unified_attention_3d_kernel(
    query_ptr, key_ptr, value_ptr, query_lens_ptr, kv_lens_ptr,
    block_table_ptr, alibi_ptr, output_ptr,
    stride_ab: tl.constexpr, stride_ah: tl.constexpr,
    SOFTMAX_SCALE: tl.constexpr, SLIDING_WINDOW: tl.constexpr,
    SOFTCAP: tl.constexpr, BLOCK_SIZE: tl.constexpr, HEAD_SIZE: tl.constexpr,
    HEAD_SIZE_PADDED: tl.constexpr, BLOCK_N: tl.constexpr,
    MAX_QUERY_LEN: tl.constexpr, MAX_BLOCKS: tl.constexpr,
    NUM_QUERY_HEADS: tl.constexpr, NUM_KV_HEADS: tl.constexpr,
    USE_ALIBI: tl.constexpr,
):
    batch = tl.program_id(0)
    q_head = tl.program_id(1)
    q_pos = tl.program_id(2)
    kv_head = q_head // (NUM_QUERY_HEADS // NUM_KV_HEADS)
    q_len = tl.load(query_lens_ptr + batch)
    kv_len = tl.load(kv_lens_ptr + batch)
    valid_q = q_pos < q_len
    context_len = kv_len - q_len
    last_visible = context_len + q_pos

    offs_d = tl.arange(0, HEAD_SIZE_PADDED)
    dim_mask = offs_d < HEAD_SIZE
    # Same flattened contiguous addressing used by Inductor's Q staging
    # kernel: d + D*q_head + D*Hq*q_pos + D*Hq*Q*batch.
    q_offset = (
        offs_d
        + HEAD_SIZE * q_head
        + HEAD_SIZE * NUM_QUERY_HEADS * q_pos
        + HEAD_SIZE * NUM_QUERY_HEADS * MAX_QUERY_LEN * batch
    )
    q = tl.load(
        query_ptr + q_offset,
        mask=valid_q & dim_mask, other=0.0,
    ).to(tl.float32)

    m_i = tl.full([], float("-inf"), tl.float32)
    l_i = tl.full([], 0.0, tl.float32)
    acc = tl.zeros([HEAD_SIZE_PADDED], tl.float32)

    for tile in range(0, tl.cdiv(kv_len, BLOCK_N)):
        pos = tile * BLOCK_N + tl.arange(0, BLOCK_N)
        # These // and % operations are the generalized form of Inductor's
        # generated expressions such as:
        #   block_table[3*batch + pos//4]
        #   cache[d + 64*(q_head//4) + 128*(pos%4) + 512*physical_block]
        block_slot = pos // BLOCK_SIZE
        token_slot = pos % BLOCK_SIZE
        physical_block = tl.load(
            block_table_ptr + batch * MAX_BLOCKS + block_slot,
            mask=pos < kv_len, other=0,
        )
        key_offset = (
            offs_d[:, None]
            + HEAD_SIZE * kv_head
            + HEAD_SIZE * NUM_KV_HEADS * token_slot[None, :]
            + HEAD_SIZE * NUM_KV_HEADS * BLOCK_SIZE * physical_block[None, :]
        )
        k = tl.load(
            key_ptr + key_offset,
            mask=dim_mask[:, None] & (pos[None, :] < kv_len), other=0.0,
        ).to(tl.float32)
        scores = tl.sum(q[:, None] * k, axis=0) * SOFTMAX_SCALE
        if SOFTCAP > 0:
            scaled = scores / SOFTCAP
            positive = tl.exp(scaled)
            negative = tl.exp(-scaled)
            scores = SOFTCAP * (positive - negative) / (positive + negative)

        visible = (pos <= last_visible) & (pos < kv_len) & valid_q
        if SLIDING_WINDOW > 0:
            visible &= pos > last_visible - SLIDING_WINDOW
        scores = tl.where(visible, scores, float("-inf"))
        if USE_ALIBI:
            slope = tl.load(alibi_ptr + batch * stride_ab + q_head * stride_ah)
            scores += slope * (pos - context_len)

        tile_max = tl.max(scores, axis=0)
        m_new = tl.maximum(m_i, tile_max)
        m_new = tl.where(m_new == float("-inf"), 0.0, m_new)
        alpha = tl.exp(m_i - m_new)
        p = tl.exp(scores - m_new)
        value_offset = (
            offs_d[None, :]
            + HEAD_SIZE * kv_head
            + HEAD_SIZE * NUM_KV_HEADS * token_slot[:, None]
            + HEAD_SIZE * NUM_KV_HEADS * BLOCK_SIZE * physical_block[:, None]
        )
        v = tl.load(
            value_ptr + value_offset,
            mask=(pos[:, None] < kv_len) & dim_mask[None, :], other=0.0,
        ).to(tl.float32)
        acc = acc * alpha + tl.sum(p[:, None] * v, axis=0)
        l_i = l_i * alpha + tl.sum(p, axis=0)
        m_i = m_new

    result = acc / l_i
    # Same contiguous flattened output address as Inductor's final staging
    # kernel: d + D*q_head + D*Hq*q_pos + D*Hq*Q*batch.
    output_offset = (
        offs_d
        + HEAD_SIZE * q_head
        + HEAD_SIZE * NUM_QUERY_HEADS * q_pos
        + HEAD_SIZE * NUM_QUERY_HEADS * MAX_QUERY_LEN * batch
    )
    tl.store(
        output_ptr + output_offset,
        result, mask=valid_q & dim_mask,
    )


def unified_attention_3d_triton(
    query: torch.Tensor, key_cache: torch.Tensor, value_cache: torch.Tensor,
    query_lens: torch.Tensor, kv_lens: torch.Tensor, block_table: torch.Tensor,
    softmax_scale: float, sliding_window: int = 0, softcap: float = 0.0,
    alibi_slopes: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Launch a standalone, single-kernel Triton unified-attention forward."""
    if not query.is_npu:
        raise ValueError("Triton attention requires npu tensors")
    if not all(t.is_contiguous() for t in (query, key_cache, value_cache, block_table)):
        raise ValueError("Inductor-style flattened addressing requires contiguous Q/K/V/block_table")
    batch, max_q, num_q_heads, head_size = query.shape
    _, block_size, num_kv_heads, cache_head_size = key_cache.shape
    if cache_head_size != head_size or num_q_heads % num_kv_heads:
        raise ValueError("head sizes must match and query heads must divide by KV heads")

    if alibi_slopes is None:
        alibi_slopes = torch.empty(1, device=query.device, dtype=torch.float32)
        stride_ab = stride_ah = 0
        use_alibi = False
    elif alibi_slopes.ndim == 1:
        stride_ab, stride_ah, use_alibi = 0, alibi_slopes.stride(0), True
    elif alibi_slopes.shape == (batch, num_q_heads):
        stride_ab, stride_ah, use_alibi = alibi_slopes.stride(0), alibi_slopes.stride(1), True
    else:
        raise ValueError("alibi_slopes must be [query_heads] or [batch, query_heads]")

    output = torch.zeros_like(query)
    _unified_attention_3d_kernel[(batch, num_q_heads, max_q)](
        query, key_cache, value_cache, query_lens, kv_lens, block_table,
        alibi_slopes, output,
        stride_ab, stride_ah,
        SOFTMAX_SCALE=softmax_scale, SLIDING_WINDOW=sliding_window,
        SOFTCAP=softcap, BLOCK_SIZE=block_size, HEAD_SIZE=head_size,
        HEAD_SIZE_PADDED=triton.next_power_of_2(head_size),
        BLOCK_N=max(16, triton.next_power_of_2(block_size)),
        MAX_QUERY_LEN=max_q, MAX_BLOCKS=block_table.shape[1],
        NUM_QUERY_HEADS=num_q_heads, NUM_KV_HEADS=num_kv_heads,
        USE_ALIBI=use_alibi, num_warps=4,
    )
    return output


def _reference_attention(
    query: torch.Tensor, key_cache: torch.Tensor, value_cache: torch.Tensor,
    query_lens: torch.Tensor, kv_lens: torch.Tensor, block_table: torch.Tensor,
    softmax_scale: float, sliding_window: int, softcap: float,
    alibi_slopes: Optional[torch.Tensor],
) -> torch.Tensor:
    """Small PyTorch reference used by main for correctness checking."""
    output = torch.zeros_like(query)
    block_size, num_kv_heads, head_size = key_cache.shape[1:]
    repeats = query.shape[2] // num_kv_heads
    for batch in range(query.shape[0]):
        q_len = int(query_lens[batch])
        kv_len = int(kv_lens[batch])
        num_blocks = (kv_len + block_size - 1) // block_size
        physical_blocks = block_table[batch, :num_blocks].long()
        key = key_cache[physical_blocks].reshape(-1, num_kv_heads, head_size)[:kv_len]
        value = value_cache[physical_blocks].reshape(-1, num_kv_heads, head_size)[:kv_len]
        key = key.repeat_interleave(repeats, dim=1)
        value = value.repeat_interleave(repeats, dim=1)

        logits = torch.einsum("qhd,khd->hqk", query[batch, :q_len].float(), key.float())
        logits *= softmax_scale
        if softcap > 0:
            logits = softcap * torch.tanh(logits / softcap)

        q_pos = torch.arange(q_len, device=query.device)
        kv_pos = torch.arange(kv_len, device=query.device)
        last_visible = kv_len - q_len + q_pos
        mask = kv_pos[None, :] > last_visible[:, None]
        if sliding_window > 0:
            mask |= kv_pos[None, :] <= last_visible[:, None] - sliding_window
        logits.masked_fill_(mask[None, :, :], float("-inf"))
        if alibi_slopes is not None:
            slopes = alibi_slopes if alibi_slopes.ndim == 1 else alibi_slopes[batch]
            logits += slopes.float()[:, None, None] * (kv_pos.float() - (kv_len - q_len))

        probabilities = torch.softmax(logits, dim=-1)
        output[batch, :q_len] = torch.einsum(
            "hqk,khd->qhd", probabilities, value.float()
        ).to(output.dtype)
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description="Run standalone Triton unified attention")
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--query-len", type=int, default=1024)
    parser.add_argument("--kv-len", type=int, default=4096)
    parser.add_argument("--query-heads", type=int, default=8)
    parser.add_argument("--kv-heads", type=int, default=2)
    parser.add_argument("--head-size", type=int, default=64)
    parser.add_argument("--block-size", type=int, default=4)
    parser.add_argument(
        "--num-blocks", type=int, default=0,
        help="physical KV cache blocks; 0 automatically uses the required minimum",
    )
    parser.add_argument("--sliding-window", type=int, default=0)
    parser.add_argument("--softcap", type=float, default=0.0)
    parser.add_argument("--alibi", action="store_true")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--benchmark", action="store_true")
    parser.add_argument("--warmup", type=int, default=25)
    parser.add_argument("--repeat", type=int, default=100)
    args = parser.parse_args()

    if not torch.npu.is_available():
        raise RuntimeError("npu is required")
    if args.query_heads % args.kv_heads:
        raise ValueError("--query-heads must be divisible by --kv-heads")
    if args.kv_len < args.query_len:
        raise ValueError("--kv-len must be at least --query-len")
    max_blocks = triton.cdiv(args.kv_len, args.block_size)
    num_blocks = max(args.num_blocks, max_blocks)
    if args.num_blocks > 0 and args.num_blocks < max_blocks:
        print(
            f"--num-blocks={args.num_blocks} is too small; "
            f"using required minimum {num_blocks}"
        )

    torch.manual_seed(args.seed)
    device = torch.device("npu")
    dtype = torch.float16
    query = torch.randn(
        args.batch, args.query_len, args.query_heads, args.head_size,
        device=device, dtype=dtype,
    )
    key_cache = torch.randn(
        num_blocks, args.block_size, args.kv_heads, args.head_size,
        device=device, dtype=dtype,
    )
    value_cache = torch.randn_like(key_cache)
    query_lens = torch.full(
        (args.batch,), args.query_len, device=device, dtype=torch.int32
    )
    kv_lens = torch.full(
        (args.batch,), args.kv_len, device=device, dtype=torch.int32
    )
    block_table = torch.randint(
        0, num_blocks, (args.batch, max_blocks),
        device=device, dtype=torch.int64,
    )
    alibi_slopes = (
        torch.linspace(0.01, 0.08, args.query_heads, device=device)
        if args.alibi else None
    )
    scale = args.head_size ** -0.5

    output = unified_attention_3d_triton(
        query, key_cache, value_cache, query_lens, kv_lens, block_table,
        scale, args.sliding_window, args.softcap, alibi_slopes,
    )
    reference = _reference_attention(
        query, key_cache, value_cache, query_lens, kv_lens, block_table,
        scale, args.sliding_window, args.softcap, alibi_slopes,
    )
    torch.npu.synchronize()
    torch.testing.assert_close(output, reference, atol=2e-2, rtol=1e-2)

    print(f"output shape: {tuple(output.shape)}")
    print(f"output dtype: {output.dtype}")
    print(f"max absolute error: {(output - reference).abs().max().item():.8f}")
    print(f"sample output: {output[0, 0, 0, :8]}")

    if 1:
        ms = triton.testing.do_bench(
            lambda: unified_attention_3d_triton(
                query, key_cache, value_cache, query_lens, kv_lens, block_table,
                scale, args.sliding_window, args.softcap, alibi_slopes,
            ),
            warmup=args.warmup,
            rep=args.repeat,
        )
        print(f"average kernel time: {ms:.6f} ms")


if __name__ == "__main__":
    main()
